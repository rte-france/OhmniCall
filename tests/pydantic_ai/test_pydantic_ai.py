#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The Pydantic AI adapter (one capability per agent), with Pydantic AI's OpenAI model against an
in-memory OpenAI server: runs, model calls, tool calls, errors, streaming, plan, proxy context."""

import json

import pytest
from httpx2 import AsyncClient, MockTransport
from openai import AsyncOpenAI
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

import ohmnicall as telemetry
from ohmnicall.core.analysis import fingerprint
from ohmnicall.core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_GROWTH,
    LLM_REQUEST_TOOLS_SIZE,
    PLAN_MARKS,
    PLAN_PLANNER,
    PLAN_PLANS,
    PROXY_AGENT_HEADER,
    PROXY_SESSION_HEADER,
    PROXY_TAGS_HEADER,
    PROXY_USER_HEADER,
    REQUEST_LANGUAGE,
    RUN_LLM_CALLS,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    RUN_TOOL_ERRORS,
    SESSION_TOOL_SEQUENCE,
    TOOL_ARGS_HASH,
    USER_ID,
    EventName,
    Role,
    RunStatus,
    SpanName,
)
from ohmnicall.pydantic_ai import run, telemetry_capability
from tests.application_errors import Unavailable
from tests.conftest import package_recorder, run_root
from tests.fake_openai import ANSWER, FakeOpenAI, tool_call_message

USER, SESSION = "alice", "session-1"
QUESTION = "What is the weather in Lyon?"


def build_agent(server: FakeOpenAI) -> Agent:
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
    )

    @agent.tool_plain
    def weather(city: str) -> str:
        """The weather in a city."""
        if city == "Brest":
            raise Unavailable("station down")
        if city == "Nowhere":
            raise ModelRetry("unknown city, ask for another one")
        telemetry.step_done(1)
        return "12 °C"

    @agent.tool_plain
    def make_plan(steps: list[str]) -> str:
        """Plan the answer."""
        telemetry.plan(steps, "meteo")
        return "ok"

    return agent


def by_name(spans, name):
    return [s for s in spans if s.name == name]


async def test_a_run_with_a_tool_call(ohmnicall_telemetry):
    server = FakeOpenAI(tool_call_message("weather", city="Lyon"))
    with telemetry.user_turn_context(USER, SESSION, 1):
        with run():
            result = await build_agent(server).run(QUESTION)
    assert result.output == ANSWER["content"]
    spans = ohmnicall_telemetry.span_list()

    root = run_root(spans)
    (sdk_run,) = [span for span in by_name(spans, SpanName.AGENT_RUN) if span is not root]  # Pydantic AI's run
    (agent,) = by_name(spans, SpanName.AGENT)
    assert root.parent is None and sdk_run.parent.span_id == root.context.span_id
    assert agent.parent.span_id == sdk_run.context.span_id
    assert root.attributes[GEN_AI_AGENT_NAME] == "meteo"
    assert root.attributes[RUN_STATUS] == "ok"
    assert list(root.attributes[SESSION_TOOL_SEQUENCE]) == ["tool.weather"]
    assert root.attributes[REQUEST_LANGUAGE] == "en"  # from the question, content off
    for span in spans:
        assert span.attributes[USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)

    calls = by_name(spans, SpanName.LLM_CALL)
    assert len(calls) == 2
    for llm in calls:
        assert llm.parent.span_id == agent.context.span_id
        assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"
        assert llm.attributes[GEN_AI_USAGE_INPUT_TOKENS] == 120
        assert llm.attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 100
        assert llm.attributes[GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 3
        assert llm.attributes[LLM_REQUEST_INSTRUCTIONS_SIZE] == len("You are a weather forecaster.")
        assert llm.attributes[LLM_REQUEST_TOOLS_SIZE] > 0
    assert calls[1].attributes[LLM_REQUEST_MESSAGES_GROWTH] > 0  # the tool call and its result

    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert tool.parent.span_id == agent.context.span_id
    assert tool.attributes[GEN_AI_AGENT_NAME] == "meteo"
    assert tool.attributes[TOOL_ARGS_HASH] == fingerprint.args_hash("weather", {"city": "Lyon"})

    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_LLM_CALLS] == 2
    assert summary.attributes[RUN_TOOL_CALLS] == 1
    assert summary.attributes[GEN_AI_USAGE_INPUT_TOKENS] == 240
    assert len(ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)) == 2
    assert len(ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)) == 1


async def test_a_streamed_run(ohmnicall_telemetry):
    server = FakeOpenAI(tool_call_message("weather", city="Lyon"))
    with run():
        async with build_agent(server).run_stream(QUESTION) as result:
            assert await result.get_output() == ANSWER["content"]
    calls = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert len(calls) == 2
    assert all(llm.attributes[GEN_AI_USAGE_INPUT_TOKENS] == 120 for llm in calls)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == "ok"


async def test_a_streamed_run_left_before_its_end_is_interrupted(ohmnicall_telemetry):
    """Left without an exception: the run is interrupted."""
    server = FakeOpenAI()
    with run():
        async with build_agent(server).run_stream(QUESTION) as result:
            async for _ in result.stream_text():
                break
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


LAST_EVENT = "complete"


async def read_to_the_last_event(answer) -> None:
    """A reader of an answer stream that stops at its last event, then closes it."""
    async for event in answer:
        if event == LAST_EVENT:
            break
    await answer.aclose()


async def test_a_stream_closed_at_its_last_event_inside_run_is_interrupted(ohmnicall_telemetry):
    async def answer():
        with run():
            async with build_agent(FakeOpenAI()).run_stream(QUESTION) as result:
                async for text in result.stream_text():
                    yield text
            yield LAST_EVENT

    await read_to_the_last_event(answer())
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_a_stream_whose_last_event_comes_after_run_is_ok(ohmnicall_telemetry):
    async def answer():
        with run():
            async with build_agent(FakeOpenAI()).run_stream(QUESTION) as result:
                async for text in result.stream_text():
                    yield text
        yield LAST_EVENT

    await read_to_the_last_event(answer())
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK


@pytest.mark.usefixtures("application_error_classes")
async def test_a_tool_error_fails_the_run(ohmnicall_telemetry):
    server = FakeOpenAI(tool_call_message("weather", city="Brest"))
    with pytest.raises(Unavailable), run():
        await build_agent(server).run(QUESTION)
    spans = ohmnicall_telemetry.span_list()
    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert tool.attributes[ERROR_TYPE] == "unavailable"
    root = run_root(spans)
    assert root.attributes[RUN_STATUS] == "error"
    assert root.attributes[ERROR_TYPE] == "unavailable"  # the exception that ended the run


async def test_a_tool_retry_is_a_tool_error_the_model_recovers_from(ohmnicall_telemetry):
    server = FakeOpenAI(tool_call_message("weather", city="Nowhere"))
    with run():
        result = await build_agent(server).run(QUESTION)
    assert result.output == ANSWER["content"]
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert tool.attributes[ERROR_TYPE] == "tool_error"
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == "ok"
    assert summary.attributes[RUN_TOOL_ERRORS] == 1


async def test_an_output_retry_is_in_the_next_model_call(ohmnicall_telemetry):
    """A retry that answers no tool call (an output validator's ModelRetry) reaches the next model
    call as a user message, as the model sends it."""
    agent = build_agent(FakeOpenAI())
    rejected: list[str] = []

    @agent.output_validator
    def once(output: str) -> str:
        if not rejected:
            rejected.append(output)
            raise ModelRetry("answer in one sentence")
        return output

    recorder = package_recorder()
    recorder.sinks.capture_message_content = True
    try:
        with run():
            await agent.run(QUESTION)
    finally:
        recorder.sinks.capture_message_content = False
    _, retried = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    *_, feedback = json.loads(retried.attributes[GEN_AI_INPUT_MESSAGES])
    assert feedback["role"] == Role.USER
    assert "answer in one sentence" in feedback["parts"][0]["content"]


async def test_the_plan_reported_from_tools(ohmnicall_telemetry):
    server = FakeOpenAI(
        tool_call_message("make_plan", steps=["weather", "answer"]), tool_call_message("weather", city="Lyon")
    )
    with run():
        await build_agent(server).run(QUESTION)
    (summary,) = ohmnicall_telemetry.summaries()
    (plan,) = summary.attributes[PLAN_PLANS]
    assert plan["steps"] == 2 and plan["declared_by"] == "meteo"
    (mark,) = summary.attributes[PLAN_MARKS]
    assert mark["step"] == 1


async def test_a_plan_reported_after_its_planner_s_run_is_the_named_agent_s(ohmnicall_telemetry):
    """A planner whose output is the plan: the application reports it once the planner's run has ended, when no
    agent works, and names the planner."""
    with run():
        output = (await build_agent(FakeOpenAI()).run(QUESTION)).output
        telemetry.plan([output], "meteo")
    (summary,) = ohmnicall_telemetry.summaries()
    (plan,) = summary.attributes[PLAN_PLANS]
    assert plan["declared_by"] == "meteo"
    assert summary.attributes[PLAN_PLANNER] == "meteo"


async def test_the_proxy_context_in_the_headers(ohmnicall_telemetry):
    server = FakeOpenAI()
    with telemetry.background_turn_context(USER, SESSION):
        with run():
            await build_agent(server).run(QUESTION)
    headers = server.requests[0].headers
    assert headers[PROXY_USER_HEADER] == ohmnicall_telemetry.user_pseudonym(USER)
    assert headers[PROXY_SESSION_HEADER] == ohmnicall_telemetry.session_pseudonym(SESSION)
    assert headers[PROXY_AGENT_HEADER] == "meteo"
    assert headers[PROXY_TAGS_HEADER] == "origin:background"
    assert "metadata" not in json.loads(server.requests[0].content)


async def test_content_when_content_is_on(ohmnicall_telemetry):
    recorder = package_recorder()
    recorder.sinks.capture_message_content = True
    try:
        with run():
            await build_agent(FakeOpenAI()).run(QUESTION)
    finally:
        recorder.sinks.capture_message_content = False
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    (question,) = json.loads(llm.attributes[GEN_AI_INPUT_MESSAGES])
    assert question["parts"][0]["content"] == QUESTION
    instructions = json.loads(llm.attributes[GEN_AI_SYSTEM_INSTRUCTIONS])
    assert instructions[0]["content"] == "You are a weather forecaster."
