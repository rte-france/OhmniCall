#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Each Pydantic AI error of the adapter's table, raised for real by Pydantic AI in a run of its own (no run()
around it): the run's summary carries its error type; a failed model call carries it too, streamed or not, and
the run its question's language."""

import asyncio

import pytest
from httpx2 import AsyncClient, ConnectError, MockTransport, ReadTimeout, Request, Response, TransportError
from openai import AsyncOpenAI
from pydantic_ai import Agent, ConcurrencyLimit, RunCancelled, RunContext, RunTimedOut, UsageLimits
from pydantic_ai.exceptions import AgentRunError, ConcurrencyLimitExceeded, ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    REQUEST_LANGUAGE,
    RUN_STATUS,
    ErrorType,
    EventName,
    RunStatus,
    SpanName,
)
from ohmnicall._core.errors.classes import is_interruption
from ohmnicall.pydantic_ai import run, telemetry_capability
from tests.fake_openai import FakeOpenAI, tool_call_message

TIME_LIMIT_S = 0.05
SLOW_S = 5.0  # far over the time limit


def failing(status: int, code: str | None = None, error_type: str = "server_error"):
    """A server failing every model call with an HTTP status and OpenAI's error body."""

    def answer(request: Request) -> Response:
        return Response(status, json={"error": {"message": "failure", "type": error_type, "code": code}})

    return answer


def raising(error: type[TransportError]):
    """A transport that fails before any answer: the connection, or its time limit."""

    def answer(request: Request) -> Response:
        raise error("transport failure", request=request)

    return answer


def slow(request: Request):
    async def answer() -> Response:
        await asyncio.sleep(SLOW_S)
        return FakeOpenAI()(request)

    return answer()


def filtered(request: Request) -> Response:
    """An answer the provider's content filter stopped."""
    choice = {"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}
    return Response(
        200,
        json={"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-test", "choices": [choice]},
    )


def agent_with(server, retries: int | None = None, max_concurrency: ConcurrencyLimit | None = None) -> Agent:
    client = AsyncOpenAI(
        api_key="fake",
        base_url="http://fake/v1",
        max_retries=0,
        http_client=AsyncClient(transport=MockTransport(server)),
    )
    agent = Agent(
        OpenAIChatModel("gpt-test", provider=OpenAIProvider(openai_client=client)),
        name="meteo",
        instructions="You are a weather forecaster.",
        capabilities=[telemetry_capability()],
        retries=retries,
        max_concurrency=max_concurrency,
    )

    @agent.tool_plain
    def weather(city: str) -> str:
        """The weather in a city."""
        return "12 °C"

    return agent


CASES = {
    # case: (server, agent's options, run options, error type)
    "run time limit": (slow, {}, {"timeout": TIME_LIMIT_S}, ErrorType.TIMEOUT),
    "request time limit": (slow, {}, {"model_settings": {"request_timeout": TIME_LIMIT_S}}, ErrorType.TIMEOUT),
    "transport time limit": (raising(ReadTimeout), {}, {}, ErrorType.TIMEOUT),
    "usage limit": (
        FakeOpenAI(tool_call_message("weather", city="Lyon")),
        {},
        {"usage_limits": UsageLimits(request_limit=1)},
        ErrorType.MAX_TURNS,
    ),
    "rate limit": (failing(429, error_type="rate_limit_error"), {}, {}, ErrorType.RATE_LIMITED),
    "quota": (failing(429, "insufficient_quota", "insufficient_quota"), {}, {}, ErrorType.RATE_LIMITED),
    "unavailable": (failing(503), {}, {}, ErrorType.UNAVAILABLE),
    "connection": (raising(ConnectError), {}, {}, ErrorType.UNAVAILABLE),
    "server error": (failing(500), {}, {}, ErrorType.UNAVAILABLE),
    "context window": (
        failing(400, "context_length_exceeded", "invalid_request_error"),
        {},
        {},
        ErrorType.CONTEXT_LENGTH_EXCEEDED,
    ),
    "rejected request": (failing(400, None, "invalid_request_error"), {}, {}, ErrorType.REQUEST_REJECTED),
    "content filter": (filtered, {}, {}, ErrorType.CONTENT_FILTERED),
    "unknown tool": (
        FakeOpenAI(*[tool_call_message("no_such_tool")] * 3),
        {"retries": 1},
        {},
        ErrorType.MODEL_BEHAVIOR,
    ),
}


@pytest.mark.parametrize("case", CASES)
async def test_the_error_gives_the_run_its_type(ohmnicall_telemetry, case):
    server, agent_options, run_options, error_type = CASES[case]
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises((AgentRunError, ModelAPIError, UnexpectedModelBehavior, TimeoutError)), run():
        await agent_with(server, **agent_options).run("What is the weather in Lyon?", **run_options)
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (RunStatus.ERROR, error_type)


async def test_a_run_time_limit_the_application_handles_leaves_the_run_ok(ohmnicall_telemetry):
    """Pydantic AI cancels its own run at the time limit: the agent timed out, the application's run goes on."""
    telemetry.user_turn_context("alice", "session-1", 1)
    with run(), pytest.raises(RunTimedOut):
        await agent_with(slow).run("What is the weather in Lyon?", timeout=TIME_LIMIT_S)
    failed = {
        span.name: (span.attributes or {}).get(ERROR_TYPE)
        for span in ohmnicall_telemetry.span_list()
        if not span.status.is_ok
    }
    assert failed == {SpanName.AGENT: ErrorType.TIMEOUT}
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (RunStatus.OK, None)


def agent_that_cancels_its_run() -> Agent:
    """An agent one of whose tools cancels the run, as a user's Stop does."""
    agent = agent_with(FakeOpenAI(tool_call_message("stop")))

    @agent.tool
    def stop(context: RunContext) -> str:
        """Stop the run."""
        context.cancel()
        return "stopped"

    return agent


async def test_a_cancelled_run_the_application_handles_is_interrupted(ohmnicall_telemetry):
    telemetry.user_turn_context("alice", "session-1", 1)
    with run(), pytest.raises(RunCancelled):
        await agent_that_cancels_its_run().run("What is the weather in Lyon?")
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (RunStatus.INTERRUPTED, None)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_a_run_s_own_time_limit_is_not_an_interruption():
    """Pydantic AI's RunTimedOut is a RunCancelled too."""
    assert is_interruption(RunCancelled("The agent run was cancelled."))
    assert not is_interruption(RunTimedOut("The agent run timed out."))


async def test_the_application_table_types_a_cancelled_run(ohmnicall_telemetry, set_application_error_classes):
    """An application for which a cancelled run is a failure says so in its table."""
    set_application_error_classes({ErrorType.MODEL_BEHAVIOR: [RunCancelled]})
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises(RunCancelled), run():
        await agent_that_cancels_its_run().run("What is the weather in Lyon?")
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)) == (
        RunStatus.ERROR,
        ErrorType.MODEL_BEHAVIOR,
    )


async def test_a_run_refused_for_concurrency_is_rate_limited_in_the_applications_run(ohmnicall_telemetry):
    """Pydantic AI refuses the run before it starts: alone, no run is recorded; in run(), the run is rate_limited."""
    agent = agent_with(slow, max_concurrency=ConcurrencyLimit(max_running=1, max_queued=0))
    telemetry.user_turn_context("alice", "session-1", 1)
    first = asyncio.create_task(agent.run("What is the weather in Lyon?"))
    await asyncio.sleep(TIME_LIMIT_S)  # the first run holds the only slot
    with pytest.raises(ConcurrencyLimitExceeded):
        await agent.run("What is the weather in Paris?")
    assert ohmnicall_telemetry.summaries() == []
    with pytest.raises(ConcurrencyLimitExceeded), run():
        await agent.run("What is the weather in Paris?")
    first.cancel()
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes[ERROR_TYPE]) == (RunStatus.ERROR, ErrorType.RATE_LIMITED)


MODEL_CALL_CASES = ("rate limit", "unavailable", "connection", "context window")


async def run_agent(agent: Agent, streamed: bool) -> None:
    """The question asked with run(), or with run_stream() read to its end."""
    if streamed:
        async with agent.run_stream("What is the weather in Lyon?") as result:
            await result.get_output()
    else:
        await agent.run("What is the weather in Lyon?")


@pytest.mark.parametrize("streamed", [False, True], ids=["not streamed", "streamed"])
@pytest.mark.parametrize("case", MODEL_CALL_CASES)
async def test_a_failed_model_call_carries_its_type(ohmnicall_telemetry, case, streamed):
    server, _, _, error_type = CASES[case]
    telemetry.user_turn_context("alice", "session-1", 1)
    with pytest.raises((AgentRunError, ModelAPIError)), run():
        await run_agent(agent_with(server), streamed)
    (llm_call,) = [span for span in ohmnicall_telemetry.span_list() if span.name == SpanName.LLM_CALL]
    (llm_summary,) = ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)
    (summary,) = ohmnicall_telemetry.summaries()
    assert (
        llm_call.attributes.get(ERROR_TYPE),
        llm_summary.attributes.get(ERROR_TYPE),
        summary.attributes.get(ERROR_TYPE),
    ) == (error_type, error_type, error_type)
    assert summary.attributes.get(REQUEST_LANGUAGE) == "en"  # the question was asked, though not answered
