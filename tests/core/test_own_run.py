#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Runs the application marks itself (the core of every adapter's run()), without an agent SDK: agent_run, its
tool calls (@traced_tool), its summary; and the message as a `with` block (user_turn_context,
background_turn_context)."""

import asyncio
import contextvars
import json
import logging

import pytest
from pydantic import ValidationError

import ohmnicall as telemetry
from ohmnicall.core.analysis import fingerprint
from ohmnicall.core.api import messages
from ohmnicall.core.api.runs import Run
from ohmnicall.core.conventions import (
    ERROR_TYPE,
    FIRST_TURN_INDEX,
    GEN_AI_AGENT_NAME,
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_CALL_RESULT,
    PLAN_MARKS,
    PLAN_PLANS,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    RUN_TOOL_ERRORS,
    SESSION_ID,
    SESSION_TOOL_SEQUENCE,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_CHAIN,
    TRACE_ORIGIN,
    USER_ID,
    EventName,
    Origin,
    RunStatus,
    SpanName,
)
from ohmnicall.openai import run as openai_run
from tests.application_errors import Unavailable
from tests.conftest import package_recorder, run_root

USER, SESSION = "alice", "session-1"


@telemetry.traced_tool
def get_weather(city: str) -> str:
    return "sunny"


@telemetry.traced_tool
async def get_forecast(city: str, days: int) -> list[str]:
    return ["sunny"] * days


@telemetry.traced_tool
def get_outage(line: str) -> str:
    raise Unavailable("grid service down")


def test_traced_tool_given_something_else_than_a_function_stops_the_start():
    with pytest.raises(ValidationError):
        telemetry.traced_tool("get_weather")  # pyright: ignore[reportArgumentType]


def by_name(spans, name):
    return [s for s in spans if s.name == name]


def test_the_message_as_a_with_block(ohmnicall_telemetry):
    telemetry.background_turn_context("bob")
    with telemetry.user_turn_context(USER, SESSION, 2):
        assert messages.current()[USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
        assert messages.current()[SESSION_TURN_INDEX] == 2
    assert messages.current() == {USER_ID: ohmnicall_telemetry.user_pseudonym("bob"), TRACE_ORIGIN: Origin.BACKGROUND}


def test_a_background_turn_has_no_rank_and_a_session_only_if_given(ohmnicall_telemetry):
    with telemetry.background_turn_context(USER):
        assert messages.current() == {
            USER_ID: ohmnicall_telemetry.user_pseudonym(USER),
            TRACE_ORIGIN: Origin.BACKGROUND,
        }
    with telemetry.background_turn_context(USER, SESSION):
        assert messages.current() == {
            USER_ID: ohmnicall_telemetry.user_pseudonym(USER),
            SESSION_ID: ohmnicall_telemetry.session_pseudonym(SESSION),
            TRACE_ORIGIN: Origin.BACKGROUND,
        }


def test_a_user_turn_carries_its_rank_and_the_user_origin(ohmnicall_telemetry):
    with telemetry.user_turn_context(USER, SESSION, FIRST_TURN_INDEX):
        assert messages.current() == {
            USER_ID: ohmnicall_telemetry.user_pseudonym(USER),
            SESSION_ID: ohmnicall_telemetry.session_pseudonym(SESSION),
            TRACE_ORIGIN: Origin.USER,
            SESSION_TURN_INDEX: FIRST_TURN_INDEX,
        }


MESSAGE_CONTEXTS = {
    Origin.USER: lambda: telemetry.user_turn_context(USER, SESSION, FIRST_TURN_INDEX),
    Origin.BACKGROUND: lambda: telemetry.background_turn_context(USER, SESSION),
}


@pytest.mark.parametrize("origin", list(MESSAGE_CONTEXTS))
def test_the_context_is_read_on_the_run_summary(ohmnicall_telemetry, origin):
    """As the guide shows an application's test, for both contexts: the public interface only."""
    with MESSAGE_CONTEXTS[origin](), openai_run("chat"):
        pass
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes is not None
    conventions = telemetry.conventions
    assert summary.attributes[conventions.TRACE_ORIGIN] == origin
    assert summary.attributes[conventions.USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
    assert summary.attributes[conventions.SESSION_ID] == ohmnicall_telemetry.session_pseudonym(SESSION)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_a_user_turn_ranked_before_the_first_is_kept_and_a_telemetry_issue(caplog):
    before_the_first = FIRST_TURN_INDEX - 1
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, before_the_first):
        assert messages.current()[SESSION_TURN_INDEX] == before_the_first
    assert "a user's turn ranked" in caplog.text


async def test_a_run_with_tools_and_a_plan(ohmnicall_telemetry):
    with telemetry.user_turn_context(USER, SESSION, 3), Run("chat"):
        assert get_weather("Lyon") == "sunny"
        assert telemetry.plan(["forecast", "answer"], "chat") == 1
        assert await get_forecast("Lyon", days=2) == ["sunny", "sunny"]
        telemetry.step_done(1)
    spans = ohmnicall_telemetry.span_list()

    root = run_root(spans)
    assert root.parent is None
    assert root.attributes[GEN_AI_AGENT_NAME] == "chat"
    assert root.attributes[RUN_STATUS] == "ok"
    assert list(root.attributes[SESSION_TOOL_SEQUENCE]) == ["tool.get_weather", "tool.get_forecast"]
    for span in spans:  # correlation on every span, pseudonymized at the source
        assert span.attributes[USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
        assert span.attributes[SESSION_ID] == ohmnicall_telemetry.session_pseudonym(SESSION)

    weather, forecast = by_name(spans, SpanName.TOOL_CALL)
    for tool in (weather, forecast):
        assert tool.parent.span_id == root.context.span_id
        assert tool.attributes[GEN_AI_AGENT_NAME] == "chat"
    assert weather.attributes[TOOL_ARGS_HASH] == fingerprint.args_hash("get_weather", {"city": "Lyon"})
    assert forecast.attributes[TOOL_ARGS_HASH] == fingerprint.args_hash("get_forecast", {"city": "Lyon", "days": 2})
    assert GEN_AI_TOOL_CALL_ARGUMENTS not in weather.attributes  # content off

    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[GEN_AI_AGENT_NAME] == "chat"
    assert summary.attributes[RUN_TOOL_CALLS] == 2
    assert summary.attributes[SESSION_TURN_INDEX] == 3
    (plan,) = summary.attributes[PLAN_PLANS]
    assert plan["steps"] == 2 and plan["declared_by"] == "chat"
    (mark,) = summary.attributes[PLAN_MARKS]
    assert mark["step"] == 1 and list(mark["tools"]) == ["tool.get_forecast"]

    events = ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)
    assert [list(e.attributes[TOOL_CHAIN]) for e in events] == [
        ["tool.get_weather"],
        ["tool.get_weather", "tool.get_forecast"],
    ]


@pytest.mark.usefixtures("application_error_classes")
def test_a_failed_tool_and_a_failed_run(ohmnicall_telemetry):
    with pytest.raises(KeyError), Run("chat"):
        with pytest.raises(Unavailable):
            get_outage("L1")
        raise KeyError("no answer")
    spans = ohmnicall_telemetry.span_list()

    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert tool.attributes[ERROR_TYPE] == "unavailable"
    root = run_root(spans)
    assert root.attributes[RUN_STATUS] == "error"
    assert root.attributes[ERROR_TYPE] == "_OTHER"
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_TOOL_ERRORS] == 1


def test_a_failed_tool_alone_does_not_fail_the_run(ohmnicall_telemetry):
    with Run("chat"):
        with pytest.raises(Unavailable):
            get_outage("L1")
    root = run_root(ohmnicall_telemetry.span_list())
    assert root.attributes[RUN_STATUS] == "ok"


async def test_a_cancelled_run_is_interrupted(ohmnicall_telemetry):
    started = asyncio.Event()

    @Run("chat")
    async def handle() -> None:
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(handle())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    root = run_root(ohmnicall_telemetry.span_list())
    assert root.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_the_decorator_makes_one_run_per_call(ohmnicall_telemetry):
    @Run("chat")
    def answer(city: str) -> str:
        return get_weather(city)

    @Run("chat")
    async def answer_later(city: str) -> list[str]:
        return await get_forecast(city, days=1)

    assert answer("Lyon") == "sunny"
    assert await answer_later("Lyon") == ["sunny"]
    assert answer.__name__ == "answer"
    assert [s.attributes[RUN_TOOL_CALLS] for s in ohmnicall_telemetry.summaries()] == [1, 1]


def test_the_decorator_refuses_generators():
    with pytest.raises(TypeError):

        @Run("chat")
        def stream():
            yield "sunny"


def test_a_run_inside_a_run_is_the_same_run(ohmnicall_telemetry):
    outer = Run("outer")
    with outer, Run("inner"), outer:
        get_weather("Lyon")
    spans = ohmnicall_telemetry.span_list()
    root = run_root(spans)
    assert root.attributes[GEN_AI_AGENT_NAME] == "outer"
    assert len(by_name(spans, SpanName.TOOL_CALL)) == 1
    assert len(ohmnicall_telemetry.summaries()) == 1


def test_a_tool_outside_any_run_records_nothing(ohmnicall_telemetry):
    assert get_weather("Lyon") == "sunny"
    assert ohmnicall_telemetry.span_list() == []


def test_tool_content_when_content_is_on(ohmnicall_telemetry):
    recorder = package_recorder()
    recorder.sinks.capture_message_content = True
    try:
        with Run("chat"):
            get_weather("Lyon")
    finally:
        recorder.sinks.capture_message_content = False
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"city": "Lyon"}
    assert tool.attributes[GEN_AI_TOOL_CALL_RESULT] == "sunny"


@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_a_message_block_in_a_streamed_answer_closed_from_another_context():
    # The message's `with` block ends in the task that closes the generator: nothing to put back there.
    async def stream_answer():
        with telemetry.user_turn_context(USER, SESSION, 1):
            for word in ("It", "is", "sunny"):
                yield word

    answer = stream_answer()
    assert await answer.__anext__() == "It"
    await asyncio.create_task(answer.aclose(), context=contextvars.Context())  # no ValueError


async def test_a_streamed_answer_closed_from_another_context(ohmnicall_telemetry):
    # A web server closes the generator of an answer the client stopped reading: from another task.
    async def stream_answer():
        with Run("chat"):
            for word in ("It", "is", "sunny"):
                yield word

    answer = stream_answer()
    assert await answer.__anext__() == "It"
    await asyncio.create_task(answer.aclose(), context=contextvars.Context())
    root = run_root(ohmnicall_telemetry.span_list())
    assert root.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_nothing_is_left_open_once_the_run_ends(ohmnicall_telemetry):
    with Run("chat"):
        assert not ohmnicall_telemetry.check_all_closed()  # the run and its span are held while it runs
    assert ohmnicall_telemetry.check_all_closed()


def test_the_tests_export_to_memory_only(ohmnicall_telemetry):
    assert ohmnicall_telemetry.exports_to_memory_only()
