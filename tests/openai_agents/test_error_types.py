#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Each openai-agents error of the adapter's table, raised for real by openai-agents in the application's run(): the
spans the SDK fails, and only those, carry the error type of the exception leaving them; the run and its summary, that
of the exception leaving run()."""

import asyncio
import contextlib
from collections.abc import Callable
from typing import NamedTuple, override

import pytest
from agents import (
    Agent,
    AgentsException,
    GuardrailFunctionOutput,
    ModelRetrySettings,
    ModelSettings,
    RunConfig,
    Runner,
    Tool,
    ToolGuardrailFunctionOutput,
    ToolTimeoutError,
    UserError,
    function_tool,
    input_guardrail,
    output_guardrail,
    retry_policies,
    tool_input_guardrail,
    tool_output_guardrail,
    trace,
)
from httpx2 import Request, Response
from openai import InternalServerError

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    EXCEPTION_TYPE,
    GEN_AI_AGENT_NAME,
    RUN_STATUS,
    ErrorType,
    RunStatus,
    SpanName,
)
from ohmnicall.openai_agents import run, with_usage
from tests.application_errors import GridDown
from tests.fake_openai import (
    FailingOpenAI,
    FakeOpenAI,
    SlowOpenAI,
    answer_message,
    refusal_message,
    tool_call,
    tool_call_message,
    tool_calls_message,
)
from tests.openai_agents.served import MODEL, provider
from tests.openai_agents.test_run import UnknownFailure

TIME_LIMIT_S = 0.05
UNAVAILABLE_STATUS = 503
RATE_LIMIT_STATUS = 429
BAD_REQUEST_STATUS = 400
SLOW_S = 5.0  # far over the time limit


async def slow_tool() -> str:
    """A tool slower than its time limit."""
    await asyncio.sleep(SLOW_S)
    return "done"


def weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"


@tool_input_guardrail
def block_input(data) -> ToolGuardrailFunctionOutput:
    return ToolGuardrailFunctionOutput.raise_exception()


@tool_output_guardrail
def block_output(data) -> ToolGuardrailFunctionOutput:
    return ToolGuardrailFunctionOutput.raise_exception()


@input_guardrail
def off_topic(context, agent, question) -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)


@output_guardrail
def unsafe_answer(context, agent, output) -> GuardrailFunctionOutput:
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=True)


class Case(NamedTuple):
    """An error source: the server, the agent's and the run's options, the error type, the spans the SDK fails besides
    the run's (streamed, where they differ), and the model or tool call's type where no table knows the exception."""

    server: Callable[[], FakeOpenAI]
    agent_options: dict
    run_options: dict
    error_type: ErrorType
    failing: tuple[SpanName, ...] = (SpanName.AGENT,)
    failing_streamed: tuple[SpanName, ...] | None = None
    step_error_type: ErrorType | None = None


def broken(city: str) -> str:
    """A tool that raises."""
    raise ValueError("broken")


class UnknownFailureOpenAI(FakeOpenAI):
    """The in-memory server, its transport raising an exception no table knows."""

    @override
    def __call__(self, request: Request) -> Response:
        raise UnknownFailure


LLM, TOOL = (SpanName.LLM_CALL, SpanName.AGENT), (SpanName.TOOL_CALL, SpanName.AGENT)
TURN = (SpanName.AGENT_TURN,)  # the SDK fails the turn, not the agent
CASES = {
    "model unavailable": Case(lambda: FailingOpenAI(UNAVAILABLE_STATUS), {}, {}, ErrorType.UNAVAILABLE, LLM),
    "model rate limit": Case(lambda: FailingOpenAI(RATE_LIMIT_STATUS), {}, {}, ErrorType.RATE_LIMITED, LLM),
    "model request rejected": Case(lambda: FailingOpenAI(BAD_REQUEST_STATUS), {}, {}, ErrorType.REQUEST_REJECTED, LLM),
    "model unknown exception": Case(
        UnknownFailureOpenAI, {}, {}, ErrorType.OTHER, LLM, step_error_type=ErrorType.MODEL
    ),
    "model call time limit": Case(
        SlowOpenAI, {}, {"model_settings": ModelSettings(timeout=TIME_LIMIT_S)}, ErrorType.TIMEOUT, LLM
    ),
    "refusal": Case(
        lambda: FakeOpenAI(refusal_message("I cannot help with that.")), {}, {}, ErrorType.CONTENT_FILTERED
    ),
    "unknown tool": Case(
        lambda: FakeOpenAI(tool_call_message("no_such_tool")),
        {"tools": [function_tool(weather)]},
        {},
        ErrorType.MODEL_BEHAVIOR,
        TURN,
    ),
    "max turns": Case(
        lambda: FakeOpenAI(tool_call_message("weather", city="Lyon"), answer_message("sunny")),
        {"tools": [function_tool(weather)]},
        {"max_turns": 1},
        ErrorType.MAX_TURNS,
    ),
    "tool raising, not reported to the model": Case(
        lambda: FakeOpenAI(tool_call_message("broken", city="Lyon"), answer_message("sorry")),
        {"tools": [function_tool(broken, failure_error_function=None)]},
        {},
        ErrorType.OTHER,
        TOOL,
        step_error_type=ErrorType.TOOL,
    ),
    "tool time limit": Case(
        lambda: FakeOpenAI(tool_call_message("slow_tool"), answer_message("done")),
        {"tools": [function_tool(slow_tool, timeout=TIME_LIMIT_S, timeout_behavior="raise_exception")]},
        {},
        ErrorType.TIMEOUT,
        TOOL,
    ),
    "input guardrail": Case(
        lambda: FakeOpenAI(answer_message("hi")),
        {"input_guardrails": [off_topic]},
        {},
        ErrorType.GUARDRAIL,
        TURN,
        failing_streamed=(SpanName.AGENT,),
    ),
    "output guardrail": Case(
        lambda: FakeOpenAI(answer_message("hi")), {"output_guardrails": [unsafe_answer]}, {}, ErrorType.GUARDRAIL
    ),
    "tool input guardrail": Case(
        lambda: FakeOpenAI(tool_call_message("weather", city="Lyon"), answer_message("sunny")),
        {"tools": [function_tool(weather, tool_input_guardrails=[block_input])]},
        {},
        ErrorType.GUARDRAIL,
        TOOL,
    ),
    "tool output guardrail": Case(
        lambda: FakeOpenAI(tool_call_message("weather", city="Lyon"), answer_message("sunny")),
        {"tools": [function_tool(weather, tool_output_guardrails=[block_output])]},
        {},
        ErrorType.GUARDRAIL,
        TOOL,
    ),
}


async def fail(case: str, sensitive: bool, streamed: bool) -> None:
    """The case's run, which fails."""
    server, agent_options, run_options = CASES[case][:3]
    run_options = dict(run_options)
    settings = run_options.pop("model_settings", None)
    agent = Agent(name="assistant", instructions="Answer briefly.", **agent_options)
    config = RunConfig(
        model=MODEL,
        trace_include_sensitive_data=sensitive,
        model_provider=provider(server()),
        model_settings=with_usage(settings),
    )
    telemetry.user_turn_context("alice", "session-1", 1)
    with run():
        if streamed:
            result = Runner.run_streamed(agent, "What is the weather in Lyon?", run_config=config, **run_options)
            async for _ in result.stream_events():
                pass
        else:
            await Runner.run(agent, "What is the weather in Lyon?", run_config=config, **run_options)


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
@pytest.mark.parametrize("sensitive", [True, False], ids=["sensitive data", "no sensitive data"])
@pytest.mark.parametrize("case", CASES)
async def test_the_error_gives_its_type_to_each_span_the_sdk_fails(ohmnicall_telemetry, case, sensitive, streamed):
    """With or without sensitive data: the type comes from the exception the SDK is raising, never from a text."""
    expected = CASES[case]
    with pytest.raises(Exception):  # noqa: B017, PT011 - each case raises its own SDK or client exception
        await fail(case, sensitive, streamed)
    failing = (expected.failing_streamed if streamed else None) or expected.failing
    error_types = dict.fromkeys([*failing, SpanName.AGENT_RUN], expected.error_type)
    if expected.step_error_type:
        error_types[failing[0]] = expected.step_error_type
    assert failed_spans(ohmnicall_telemetry) == {name: [error_type] for name, error_type in error_types.items()}
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (
        RunStatus.ERROR,
        expected.error_type,
    )


async def test_a_tool_failure_reported_to_the_model_leaves_the_run_ok(ohmnicall_telemetry):
    """openai-agents' default: the tool's error goes to the model as text, which answers."""
    server = FakeOpenAI(tool_call_message("broken", city="Lyon"), answer_message("sorry"))
    agent = Agent(name="assistant", instructions="Answer briefly.", tools=[function_tool(broken)])
    config = RunConfig(model=MODEL, model_provider=provider(server), model_settings=with_usage())
    telemetry.user_turn_context("alice", "session-1", 1)
    with run():
        await Runner.run(agent, "What is the weather in Lyon?", run_config=config)
    assert failed_spans(ohmnicall_telemetry) == {SpanName.TOOL_CALL: [ErrorType.TOOL]}
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK


async def ask(agent: Agent, server: FakeOpenAI) -> None:
    """A question to the agent, in the run() around it."""
    await Runner.run(
        agent,
        "What is the weather in Lyon?",
        run_config=RunConfig(model=MODEL, model_provider=provider(server), model_settings=with_usage()),
    )


@pytest.mark.usefixtures("application_error_classes")
async def test_a_tool_exception_the_sdk_wraps_gives_the_run_its_type(ohmnicall_telemetry):
    """The SDK raises its UserError from the tool's exception, which the application's table knows."""

    def grid_state() -> str:
        """The state of the grid."""
        raise GridDown

    agent = Agent(
        name="assistant",
        instructions="Answer briefly.",
        tools=[function_tool(grid_state, failure_error_function=None)],
    )
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises(UserError), run():
        await ask(agent, FakeOpenAI(tool_call_message("grid_state")))
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes[ERROR_TYPE]) == (
        RunStatus.ERROR,
        ErrorType.UNAVAILABLE,
    )


@pytest.mark.parametrize("decorate", [lambda tool: tool, telemetry.traced_tool], ids=["plain", "traced_tool"])
async def test_a_tool_call_names_the_tools_exception_not_the_sdks_around_it(ohmnicall_telemetry, decorate):
    """The SDK raises its UserError from the tool's exception: the agent and the run end with the SDK's."""

    def grid_state() -> str:
        """The state of the grid."""
        raise GridDown

    tool = function_tool(decorate(grid_state), failure_error_function=None)
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises(UserError), run():
        await ask(Agent(name="assistant", tools=[tool]), FakeOpenAI(tool_call_message("grid_state")))
    exception_types = {
        span.name: span.attributes[EXCEPTION_TYPE] for span in ohmnicall_telemetry.span_list() if not span.status.is_ok
    }
    assert exception_types == {
        SpanName.TOOL_CALL: "tests.application_errors.GridDown",
        SpanName.AGENT: "agents.exceptions.UserError",
        SpanName.AGENT_RUN: "agents.exceptions.UserError",
    }


async def test_a_turn_limit_the_sdk_handles_is_not_the_error_the_application_is_handling(ohmnicall_telemetry):
    """A second agent started in the except block of the first: the SDK answers for its turn limit, raising nothing."""
    with run():
        try:
            await ask(Agent(name="first"), FailingOpenAI(UNAVAILABLE_STATUS))
        except InternalServerError:
            await Runner.run(
                Agent(name="second", tools=[function_tool(weather)]),
                "What is the weather in Lyon?",
                max_turns=1,
                error_handlers={"max_turns": lambda data: "stopped"},
                run_config=RunConfig(
                    model=MODEL,
                    model_provider=provider(FakeOpenAI(tool_call_message("weather", city="Lyon"))),
                    model_settings=with_usage(),
                ),
            )
    agents = {
        span.attributes[GEN_AI_AGENT_NAME]: span.attributes.get(ERROR_TYPE)
        for span in ohmnicall_telemetry.span_list()
        if span.name == SpanName.AGENT
    }
    assert agents["second"] == ErrorType.MAX_TURNS


async def test_the_text_of_a_rejected_tool_call_is_never_exported(ohmnicall_telemetry):
    """With sensitive data on, the SDK puts the application's rejection message on the tool call's span."""

    def pay() -> str:
        """Pay."""
        return "paid"

    agent = Agent(name="assistant", tools=[function_tool(pay, needs_approval=True)])
    server = FakeOpenAI(tool_call_message("pay"), tool_call_message("pay"), answer_message("done"))
    config = RunConfig(
        model=MODEL,
        trace_include_sensitive_data=True,
        model_provider=provider(server),
        model_settings=with_usage(),
    )
    with run(), trace("payment"):
        result = await Runner.run(agent, "Pay", run_config=config)
        state = result.to_state()
        state.reject(result.interruptions[0], always_reject=True, rejection_message="SECRET alice@example.com")
        await Runner.run(agent, state, run_config=config)
    (rejected,) = [span for span in ohmnicall_telemetry.span_list() if not span.status.is_ok]
    assert (rejected.name, rejected.status.description) == (SpanName.TOOL_CALL, ErrorType.TOOL)


async def test_a_tool_the_sdk_cancels_with_another_is_not_a_failure(ohmnicall_telemetry):
    """Two tools at once, one raises: the SDK cancels the other, which did not fail."""
    started = asyncio.Event()

    async def waiting() -> str:
        """A tool at work when the other fails."""
        started.set()
        await asyncio.sleep(SLOW_S)
        return "done"

    async def failing_meanwhile() -> str:
        """A tool that raises while the other works."""
        await started.wait()
        raise ValueError("broken")

    tools: list[Tool] = [function_tool(waiting), function_tool(failing_meanwhile, failure_error_function=None)]
    server = FakeOpenAI(tool_calls_message(tool_call("waiting"), tool_call("failing_meanwhile")))
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises(AgentsException), run():
        await ask(Agent(name="assistant", tools=tools), server)
    assert failed_spans(ohmnicall_telemetry)[SpanName.TOOL_CALL] == [ErrorType.TOOL]


async def test_a_tool_over_its_time_limit_is_a_timeout_whatever_error_it_handled_before(ohmnicall_telemetry):
    """The SDK fails the call with a text, without its exception: the error the tool handled does not stand for it."""

    @telemetry.traced_tool
    def read_cache() -> str:
        raise KeyError("nothing in the cache")

    @telemetry.traced_tool
    async def slow_without_cache() -> str:
        """A tool slower than its time limit, once it has found its cache empty."""
        with contextlib.suppress(KeyError):
            return read_cache()
        return await slow_tool()

    server = FakeOpenAI(tool_call_message("slow_without_cache"), answer_message("done"))
    tool = function_tool(slow_without_cache, timeout=TIME_LIMIT_S, timeout_behavior="raise_exception")
    with pytest.raises(ToolTimeoutError), run():
        await ask(Agent(name="assistant", tools=[tool]), server)
    assert failed_spans(ohmnicall_telemetry)[SpanName.TOOL_CALL] == [ErrorType.TIMEOUT]


async def test_a_tool_that_cancels_itself_is_not_a_timeout(ohmnicall_telemetry):
    async def cancelling() -> str:
        """A tool whose own work is cancelled: the SDK tells the model it failed."""
        raise asyncio.CancelledError

    server = FakeOpenAI(tool_call_message("cancelling"), answer_message("sorry"))
    telemetry.user_turn_context("alice", "session-1", 1)
    with run():
        await ask(Agent(name="assistant", tools=[function_tool(cancelling)]), server)
    assert failed_spans(ohmnicall_telemetry) == {SpanName.TOOL_CALL: [ErrorType.TOOL]}


@pytest.mark.parametrize("sensitive", [True, False], ids=["sensitive data", "no sensitive data"])
async def test_a_model_call_over_its_time_limit_is_a_timeout_everywhere(ohmnicall_telemetry, otlp_logs, sensitive):
    """The SDK cancels the call, and fails its span only when its time limit did."""
    agent = Agent(name="assistant", instructions="Answer briefly.")
    config = RunConfig(
        model=MODEL,
        trace_include_sensitive_data=sensitive,
        model_provider=provider(SlowOpenAI()),
        model_settings=with_usage(ModelSettings(timeout=TIME_LIMIT_S)),
    )
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises(AgentsException), run():
        await Runner.run(agent, "What is the weather in Lyon?", run_config=config)
    failed = {
        s.name: (s.attributes or {}).get(ERROR_TYPE) for s in ohmnicall_telemetry.span_list() if not s.status.is_ok
    }
    assert failed == dict.fromkeys([SpanName.LLM_CALL, SpanName.AGENT, SpanName.AGENT_RUN], ErrorType.TIMEOUT)
    assert not otlp_logs()  # the client is wrapped: no telemetry issue


class FailingOnceOpenAI(FakeOpenAI):
    """The in-memory server, unavailable for its first model call, then answering."""

    @override
    def __call__(self, request: Request) -> Response:
        if not self.requests:
            self.requests.append(request)
            return Response(UNAVAILABLE_STATUS, json={"error": {"message": "down", "type": "server_error"}})
        return super().__call__(request)


def retried_once() -> ModelSettings:
    return ModelSettings(
        retry=ModelRetrySettings(
            max_retries=1, policy=retry_policies.http_status([UNAVAILABLE_STATUS]), backoff={"initial_delay": 0}
        )
    )


async def run_retried(server: FakeOpenAI, agent: Agent, streamed: bool = False) -> None:
    """A run whose model calls the SDK retries once when the server is unavailable."""
    config = RunConfig(
        model=MODEL,
        trace_include_sensitive_data=False,
        model_provider=provider(server),
        model_settings=with_usage(retried_once()),
    )
    telemetry.user_turn_context("alice", "session-1", 1)
    with run():
        if streamed:
            async for _ in Runner.run_streamed(
                agent, "What is the weather in Lyon?", run_config=config
            ).stream_events():
                pass
        else:
            await Runner.run(agent, "What is the weather in Lyon?", run_config=config)


def failed_spans(telemetry_capture) -> dict[str, list]:
    """The error type of each failed span, by name."""
    failed: dict[str, list] = {}
    for span in telemetry_capture.span_list():
        if not span.status.is_ok:
            failed.setdefault(span.name, []).append((span.attributes or {}).get(ERROR_TYPE))
    return failed


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
async def test_a_model_call_the_sdk_retries_with_success_leaves_the_run_ok(ohmnicall_telemetry, streamed):
    """The failed attempt keeps its type on its own span; the agent and the run, which got their answer, are ok."""
    await run_retried(FailingOnceOpenAI(answer_message("sunny")), Agent(name="assistant"), streamed)
    assert failed_spans(ohmnicall_telemetry) == {SpanName.LLM_CALL: [ErrorType.UNAVAILABLE]}
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (RunStatus.OK, None)


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
async def test_a_model_call_failing_after_the_sdk_retries_fails_the_run(ohmnicall_telemetry, streamed):
    with pytest.raises(InternalServerError):
        await run_retried(FailingOpenAI(UNAVAILABLE_STATUS), Agent(name="assistant"), streamed)
    assert failed_spans(ohmnicall_telemetry) == {
        SpanName.LLM_CALL: [ErrorType.UNAVAILABLE] * 2,
        SpanName.AGENT: [ErrorType.UNAVAILABLE],
        SpanName.AGENT_RUN: [ErrorType.UNAVAILABLE],
    }
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (
        RunStatus.ERROR,
        ErrorType.UNAVAILABLE,
    )


async def test_after_a_model_call_the_sdk_retries_the_agent_takes_its_own_error(ohmnicall_telemetry):
    """The failed attempt before the retry gives no type to the agent, which fails later for another reason."""
    agent = Agent(name="assistant", output_guardrails=[unsafe_answer])
    with pytest.raises(AgentsException):
        await run_retried(FailingOnceOpenAI(answer_message("hi")), agent)
    failed = failed_spans(ohmnicall_telemetry)
    assert (failed[SpanName.LLM_CALL], failed[SpanName.AGENT]) == ([ErrorType.UNAVAILABLE], [ErrorType.GUARDRAIL])
