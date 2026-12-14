#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Each openai-agents error of the adapter's table, raised for real by openai-agents in a run of its own (no
run() around it): the run's summary carries its error type, read from the exception the SDK is raising, or from the
error's text."""

import asyncio
import inspect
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
    ToolGuardrailFunctionOutput,
    function_tool,
    input_guardrail,
    output_guardrail,
    retry_policies,
    tool_input_guardrail,
    tool_output_guardrail,
)
from agents.run_internal import model_retry
from agents.tracing.span_data import FunctionSpanData, GenerationSpanData, HandoffSpanData, ResponseSpanData
from httpx2 import Request, Response
from openai import InternalServerError

import ohmnicall as telemetry
from ohmnicall.core.conventions import ERROR_TYPE, RUN_STATUS, ErrorType, RunStatus, SpanName
from ohmnicall.openai_agents import run, spans, with_usage
from tests.cross_sdk.test_run_errors import FailingOpenAI, SlowOpenAI
from tests.fake_openai import FakeOpenAI, answer_message, refusal_message, tool_call_message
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
    """An error source: the server, the agent's and the run's options, the error type, and the spans it fails besides
    the agent's and the run's."""

    server: Callable[[], FakeOpenAI]
    agent_options: dict
    run_options: dict
    error_type: ErrorType
    failing: tuple[SpanName, ...] = ()


def broken(city: str) -> str:
    """A tool that raises."""
    raise ValueError("broken")


class UnknownFailureOpenAI(FakeOpenAI):
    """The in-memory server, its transport raising an exception no table knows."""

    @override
    def __call__(self, request: Request) -> Response:
        raise UnknownFailure


LLM, TOOL = (SpanName.LLM_CALL,), (SpanName.TOOL_CALL,)
CASES = {
    "model unavailable": Case(lambda: FailingOpenAI(UNAVAILABLE_STATUS), {}, {}, ErrorType.UNAVAILABLE, LLM),
    "model rate limit": Case(lambda: FailingOpenAI(RATE_LIMIT_STATUS), {}, {}, ErrorType.RATE_LIMITED, LLM),
    "model request rejected": Case(lambda: FailingOpenAI(BAD_REQUEST_STATUS), {}, {}, ErrorType.REQUEST_REJECTED, LLM),
    "model unknown exception": Case(UnknownFailureOpenAI, {}, {}, ErrorType.MODEL, LLM),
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
        ErrorType.TOOL,
        TOOL,
    ),
    "tool time limit": Case(
        lambda: FakeOpenAI(tool_call_message("slow_tool"), answer_message("done")),
        {"tools": [function_tool(slow_tool, timeout=TIME_LIMIT_S, timeout_behavior="raise_exception")]},
        {},
        ErrorType.TIMEOUT,
        TOOL,
    ),
    "input guardrail": Case(
        lambda: FakeOpenAI(answer_message("hi")), {"input_guardrails": [off_topic]}, {}, ErrorType.GUARDRAIL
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
async def test_the_error_gives_its_type_to_each_span_it_fails(ohmnicall_telemetry, case, sensitive, streamed):
    """Without sensitive data the SDK's spans keep no text: the exception it is raising when it ends them gives the
    type, with no run() around. The span where the error starts, the agent and the run fail with the same type."""
    expected = CASES[case]
    with pytest.raises(Exception):  # noqa: B017, PT011 - each case raises its own SDK or client exception
        await fail(case, sensitive, streamed)
    failed = failed_spans(ohmnicall_telemetry)
    assert {*expected.failing, SpanName.AGENT, SpanName.AGENT_RUN} <= failed.keys()
    assert {error_type for types in failed.values() for error_type in types} == {expected.error_type}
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


@pytest.mark.parametrize(
    ("data", "error_type"),
    [
        (GenerationSpanData(), ErrorType.MODEL),
        (ResponseSpanData(), ErrorType.MODEL),
        (FunctionSpanData(name="weather", input=None, output=None), ErrorType.TOOL),
        (HandoffSpanData(from_agent="triage", to_agent="assistant"), ErrorType.OTHER),
    ],
    ids=["generation", "response", "function", "handoff"],
)
def test_a_span_error_no_rule_names_takes_the_type_of_its_span(data, error_type):
    assert spans.error_type(data, {"message": "failure", "data": None}) == error_type


@pytest.mark.parametrize("sensitive", [True, False], ids=["sensitive data", "no sensitive data"])
async def test_a_model_call_over_its_time_limit_is_a_timeout_everywhere(ohmnicall_telemetry, otlp_logs, sensitive):
    """The SDK cancels the call: the client sees no exception, the package asks the SDK why."""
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


def test_sentinel_agents_still_marks_the_task_of_a_model_call_it_times_out():
    """processor.model_timeout reads the SDK's mark: when this fails, find its new place."""
    source = inspect.getsource(model_retry)
    assert "mark_model_timeout_task(task, timeout_error)" in source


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
