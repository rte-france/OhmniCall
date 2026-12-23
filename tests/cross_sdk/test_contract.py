#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The convention, the same whatever the SDK: one scenario (tests/scenarios.py) run with each supported
SDK, and the same checks on spans, correlation, summaries, request shape, fingerprints and content."""

import json

import pytest

import ohmnicall as telemetry
from ohmnicall._core.analysis import fingerprint
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_NAME,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
    LLM_REQUEST_INSTRUCTIONS_HASH,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_GROWTH,
    LLM_REQUEST_PREFIX_CHANGED,
    LLM_REQUEST_TOOLS_SIZE,
    PROXY_AGENT_HEADER,
    PROXY_SESSION_HEADER,
    PROXY_TAGS_HEADER,
    PROXY_USER_HEADER,
    REQUEST_LANGUAGE,
    RUN_LLM_CALL_INDEX,
    RUN_LLM_CALLS,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    RUN_TOOL_ERRORS,
    SESSION_ID,
    SESSION_TOOL_SEQUENCE,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_CHAIN,
    TOOL_DURATION_S,
    TOOL_QUALIFIED_NAME,
    TOOL_RESULT_SIZE,
    TRACE_ORIGIN,
    TRACE_PROVENANCE,
    USER_ID,
    EventName,
    Operation,
    Origin,
    PrefixChange,
    Provenance,
    SpanName,
)
from tests.conftest import package_recorder, run_root
from tests.cross_sdk.scenarios import AGENT, APPLICATION_RUNS, INSTRUCTIONS, QUESTION, RUNNERS, weather_now
from tests.fake_openai import FakeOpenAI, tool_call_message

USER, SESSION = "alice", "session-1"


def by_name(spans, name):
    return [s for s in spans if s.name == name]


async def play(sdk: str, agent_name: str = AGENT) -> FakeOpenAI:
    server = FakeOpenAI(tool_call_message("weather", city="Lyon"))
    with telemetry.user_turn_context(USER, SESSION, 1):
        await RUNNERS[sdk](server, agent_name=agent_name)
    return server


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_message_has_one_root_run_whatever_the_sdk_runs_in_it(ohmnicall_telemetry, sdk):
    """Runs are counted from spans as the agent_run spans with trace.provenance=root: one per message, the one that
    carries the run's status, however many SDK runs its run() holds (attempts, steps), which are main."""
    with telemetry.user_turn_context(USER, SESSION, 1), APPLICATION_RUNS[sdk]():
        await RUNNERS[sdk](FakeOpenAI())
        await RUNNERS[sdk](FakeOpenAI())
    runs = by_name(ohmnicall_telemetry.span_list(), SpanName.AGENT_RUN)
    (root,) = [span for span in runs if span.attributes[TRACE_PROVENANCE] == Provenance.ROOT]
    assert RUN_STATUS in root.attributes
    assert all(span.attributes[TRACE_PROVENANCE] == Provenance.MAIN for span in runs if span is not root)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_spans_and_correlation(ohmnicall_telemetry, sdk):
    await play(sdk)
    spans = ohmnicall_telemetry.span_list()
    root = run_root(spans)
    assert root.parent is None
    assert root.attributes[GEN_AI_OPERATION_NAME] == Operation.INVOKE_WORKFLOW
    assert root.attributes[GEN_AI_AGENT_NAME] == AGENT
    assert root.attributes[RUN_STATUS] == "ok"
    assert list(root.attributes[SESSION_TOOL_SEQUENCE]) == ["tool.weather"]
    assert root.attributes[REQUEST_LANGUAGE] == "en"
    for span in spans:
        assert span.attributes[USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
        assert span.attributes[SESSION_ID] == ohmnicall_telemetry.session_pseudonym(SESSION)
        assert span.attributes[TRACE_ORIGIN] == Origin.USER
        assert span.context.trace_id == root.context.trace_id


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_model_calls(ohmnicall_telemetry, sdk):
    await play(sdk)
    first, second = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    for llm in (first, second):
        assert llm.attributes[GEN_AI_OPERATION_NAME] == Operation.CHAT
        assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"  # as requested: the server answers a dated version
        assert llm.attributes[GEN_AI_USAGE_INPUT_TOKENS] == 120
        assert llm.attributes[GEN_AI_USAGE_OUTPUT_TOKENS] == 15
        assert llm.attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 100
        assert llm.attributes[GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 3
        assert llm.attributes[LLM_REQUEST_INSTRUCTIONS_SIZE] == len(INSTRUCTIONS)
        assert llm.attributes[LLM_REQUEST_TOOLS_SIZE] > 0
        assert len(llm.attributes[LLM_REQUEST_INSTRUCTIONS_HASH]) == 16
    assert second.attributes[LLM_REQUEST_MESSAGES_GROWTH] > 0
    assert second.attributes[LLM_REQUEST_PREFIX_CHANGED] == PrefixChange.UNCHANGED
    events = ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)
    assert [e.attributes[GEN_AI_AGENT_NAME] for e in events] == [AGENT, AGENT]
    assert [e.attributes[RUN_LLM_CALL_INDEX] for e in events] == [1, 2]


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_tool_calls(ohmnicall_telemetry, sdk):
    await play(sdk)
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert tool.attributes[GEN_AI_OPERATION_NAME] == Operation.EXECUTE_TOOL
    assert tool.attributes[GEN_AI_TOOL_NAME] == "weather"
    assert tool.attributes[TOOL_QUALIFIED_NAME] == "tool.weather"
    assert tool.attributes[GEN_AI_AGENT_NAME] == AGENT
    assert tool.attributes[TOOL_ARGS_HASH] == fingerprint.args_hash("weather", {"city": "Lyon"})
    (event,) = ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)
    assert list(event.attributes[TOOL_CHAIN]) == ["tool.weather"]
    for recorded in (tool, event):  # measured with the content off
        assert recorded.attributes[TOOL_RESULT_SIZE] == len(weather_now("Lyon"))
    assert event.attributes[TOOL_DURATION_S] == pytest.approx((tool.end_time - tool.start_time) / 1e9, abs=1e-6)
    assert TOOL_DURATION_S not in tool.attributes  # the span has its own
    assert ERROR_TYPE not in event.attributes


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_the_run_summary(ohmnicall_telemetry, sdk):
    await play(sdk)
    (summary,) = ohmnicall_telemetry.summaries()
    attributes = summary.attributes
    assert attributes[GEN_AI_AGENT_NAME] == AGENT
    assert attributes[RUN_STATUS] == "ok"
    assert attributes[RUN_LLM_CALLS] == 2
    assert attributes[RUN_TOOL_CALLS] == 1
    assert attributes[RUN_TOOL_ERRORS] == 0
    assert attributes[GEN_AI_USAGE_INPUT_TOKENS] == 240
    assert attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 200
    assert list(attributes[SESSION_TOOL_SEQUENCE]) == ["tool.weather"]
    assert attributes[SESSION_TURN_INDEX] == 1
    assert attributes[REQUEST_LANGUAGE] == "en"
    assert GEN_AI_INPUT_MESSAGES not in attributes  # never content in a summary


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_the_runs_and_model_calls_events_carry_no_duration(ohmnicall_telemetry, sdk):
    """Theirs come from the spans and the metrics; a tool call's event has its own, to be read per user or session."""
    await play(sdk)
    for name, key in (
        (EventName.AGENT_RUN_SUMMARY, "run.duration_s"),
        (EventName.LLM_CALL_SUMMARY, "llm_call.duration_s"),
    ):
        assert all(key not in event.attributes for event in ohmnicall_telemetry.summaries(name)), name


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_an_accented_agent_name_is_the_same_ascii_name_in_the_telemetry_and_for_the_proxy(
    ohmnicall_telemetry, sdk
):
    """HTTP headers carry ASCII only: an accented name would make every model call fail. The dashboards match the
    agent of a cost to the agent of the telemetry by name: both get the name without its accents."""
    server = await play(sdk, agent_name="Rédacteur")
    assert server.requests
    assert all(request.headers[PROXY_AGENT_HEADER] == "Redacteur" for request in server.requests)
    named = [span for span in ohmnicall_telemetry.span_list() if GEN_AI_AGENT_NAME in span.attributes]
    assert named
    assert {span.attributes[GEN_AI_AGENT_NAME] for span in named} == {"Redacteur"}
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[GEN_AI_AGENT_NAME] == "Redacteur"


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_the_proxy_headers(ohmnicall_telemetry, sdk):
    server = await play(sdk)
    for request in server.requests:  # every model call, the same headers whatever the SDK
        assert request.headers[PROXY_USER_HEADER] == ohmnicall_telemetry.user_pseudonym(USER)
        assert request.headers[PROXY_SESSION_HEADER] == ohmnicall_telemetry.session_pseudonym(SESSION)
        assert request.headers[PROXY_AGENT_HEADER] == AGENT
        assert request.headers[PROXY_TAGS_HEADER] == "origin:user"
        assert "metadata" not in json.loads(request.content)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_content_off_and_on(ohmnicall_telemetry, sdk):
    await play(sdk)
    for span in ohmnicall_telemetry.span_list():
        assert GEN_AI_INPUT_MESSAGES not in span.attributes
        assert GEN_AI_TOOL_CALL_ARGUMENTS not in span.attributes

    ohmnicall_telemetry.spans.clear()
    recorder = package_recorder()
    recorder.sinks.capture_message_content = True
    try:
        await play(sdk)
    finally:
        recorder.sinks.capture_message_content = False
    spans = ohmnicall_telemetry.span_list()
    first = by_name(spans, SpanName.LLM_CALL)[0]
    messages = json.loads(first.attributes[GEN_AI_INPUT_MESSAGES])
    assert messages[-1]["parts"][0]["content"] == QUESTION
    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"city": "Lyon"}
    root = run_root(spans)
    assert QUESTION in root.attributes[GEN_AI_INPUT_MESSAGES]
