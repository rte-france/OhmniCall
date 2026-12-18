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
import copy
import datetime
import json
import logging
import pickle
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

import ohmnicall as telemetry
from ohmnicall._core.analysis import fingerprint
from ohmnicall._core.api import messages
from ohmnicall._core.api.runs import Run
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    FIRST_TURN_INDEX,
    GEN_AI_AGENT_NAME,
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_CALL_RESULT,
    PLAN_MARKS,
    PLAN_NUMBER,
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


@telemetry.traced_tool
def count_items(items: object) -> str:
    return "counted"


def circular_list() -> list:
    items: list = []
    items.append(items)
    return items


@pytest.mark.parametrize("items", [{1: "one", "two": 2}, circular_list()], ids=["mixed keys", "circular"])
def test_arguments_that_cannot_be_fingerprinted_still_run_the_tool_and_are_a_telemetry_issue(
    ohmnicall_telemetry, caplog, items
):
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, 1), Run("chat"):
        assert count_items(items) == "counted"
    assert "tool count_items: arguments that cannot be fingerprinted: no tool.args_hash" in caplog.text
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert TOOL_ARGS_HASH not in tool.attributes


UNWRITABLE_RESULTS = {"circular": circular_list(), "a date as a key": {datetime.date(2026, 12, 16): 12}}


@telemetry.traced_tool
def unwritable_result(case: str) -> list | dict:
    return UNWRITABLE_RESULTS[case]


@pytest.mark.parametrize("case", UNWRITABLE_RESULTS)
def test_a_result_that_cannot_be_written_as_content_ends_the_tool_call_and_is_a_telemetry_issue(
    ohmnicall_telemetry, caplog, monkeypatch, case
):
    monkeypatch.setattr(package_recorder().sinks, "capture_message_content", True)
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, 1), Run("chat"):
        assert unwritable_result(case) is UNWRITABLE_RESULTS[case]
    assert "tool unwritable_result: arguments or result that cannot be written as content" in caplog.text
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert tool.attributes[TOOL_ARGS_HASH]


def test_a_traced_tool_can_still_be_copied_and_pickled():
    """As an application does when it copies an agent with its tools, or sends a tool to another process."""
    assert copy.deepcopy(get_weather) is get_weather
    assert pickle.loads(pickle.dumps(get_weather)) is get_weather


def test_traced_tool_given_something_else_than_a_function_stops_the_start():
    with pytest.raises(ValidationError):
        telemetry.traced_tool("get_weather")  # pyright: ignore[reportArgumentType]


def test_traced_tool_refuses_generator_functions():
    """A generator function returns at once, before any of its work: its call would be a success in no time."""
    with pytest.raises(TypeError, match="not a generator"):

        @telemetry.traced_tool
        def stream_weather():
            yield "sunny"

    with pytest.raises(TypeError, match="not a generator"):

        @telemetry.traced_tool
        async def stream_forecast():
            yield "sunny"


class Station:
    """An application's tools as methods, of each kind."""

    @telemetry.traced_tool
    def method(self, city: str) -> str:
        return "sunny"

    @classmethod
    @telemetry.traced_tool
    def class_method(cls, city: str) -> str:
        return "sunny"

    @staticmethod
    @telemetry.traced_tool
    def static_method(city: str) -> str:
        return "sunny"


@pytest.mark.parametrize("name", ["method", "class_method", "static_method"])
def test_a_tool_that_is_a_method_records_the_arguments_of_the_call_only(ohmnicall_telemetry, monkeypatch, name):
    """The same call on two instances is a repeated call: the object the method belongs to is not an argument."""
    monkeypatch.setattr(package_recorder().sinks, "capture_message_content", True)
    with Run("chat"):
        for station in (Station(), Station()):
            getattr(station, name)("Lyon")
    first, second = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    for tool in (first, second):
        assert tool.attributes[TOOL_ARGS_HASH] == fingerprint.args_hash(name, {"city": "Lyon"})
        assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"city": "Lyon"}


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


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_a_user_turn_ranked_before_the_first_is_kept_and_a_telemetry_issue(caplog):
    before_the_first = FIRST_TURN_INDEX - 1
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, before_the_first):
        assert messages.current()[SESSION_TURN_INDEX] == before_the_first
    assert "a user's turn ranked" in caplog.text


@pytest.mark.parametrize("context", [telemetry.user_turn_context, telemetry.background_turn_context])
def test_an_identifier_utf8_cannot_encode_has_a_pseudonym(ohmnicall_telemetry, context):
    lone_surrogate = json.loads(r'"alice\ud800"')  # as a request's JSON body may hold
    rank = {"turn_index": FIRST_TURN_INDEX} if context is telemetry.user_turn_context else {}
    with context(lone_surrogate, lone_surrogate, **rank):
        assert messages.current()[USER_ID] == ohmnicall_telemetry.user_pseudonym(lone_surrogate)
        assert messages.current()[SESSION_ID] == ohmnicall_telemetry.session_pseudonym(lone_surrogate)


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


@pytest.mark.parametrize("steps", [None, 2])
def test_a_plan_whose_steps_are_not_a_list_is_not_recorded_and_a_telemetry_issue(ohmnicall_telemetry, caplog, steps):
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, 1), Run("chat"):
        assert telemetry.plan(steps, "chat") is None
    assert "plan(): the steps are not a list: nothing recorded" in caplog.text
    (summary,) = ohmnicall_telemetry.summaries()
    assert not summary.attributes.get(PLAN_PLANS)


@pytest.mark.parametrize("step_index", ["2", "step 2", None, True])
def test_a_step_index_that_is_not_an_int_is_not_recorded_and_a_telemetry_issue(ohmnicall_telemetry, caplog, step_index):
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, 1), Run("chat"):
        telemetry.plan(["forecast", "answer"], "chat")
        telemetry.step_done(step_index)
        telemetry.step_cancelled(step_index)
    for caller in ("step_done()", "step_cancelled()"):
        assert f"{caller}: the step index is not an int: nothing recorded" in caplog.text
    (summary,) = ohmnicall_telemetry.summaries()
    assert not summary.attributes.get(PLAN_MARKS)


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


@telemetry.traced_tool
def find_substation(name: str) -> str:
    raise ValueError(f"no substation named {name}")


@pytest.mark.parametrize("captured", [False, True], ids=["content off", "content on"])
def test_a_failed_span_shows_the_exception_class_never_its_text(ohmnicall_telemetry, captured):
    """The text of an exception often holds what the user or the model wrote; content on, it would still reach the
    traces' backend, which the content never goes to."""
    recorder = package_recorder()
    recorder.sinks.capture_message_content = captured
    try:
        with pytest.raises(ValueError), Run("chat"):
            find_substation("Lyon-Est, asked by claire.martin@example.com")
    finally:
        recorder.sinks.capture_message_content = False
    spans = ohmnicall_telemetry.span_list()
    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    for span in (tool, run_root(spans)):
        assert span.status.description == "ValueError"


def test_a_failed_tool_call_keeps_its_arguments_when_content_is_on(ohmnicall_telemetry, monkeypatch):
    monkeypatch.setattr(package_recorder().sinks, "capture_message_content", True)
    with pytest.raises(ValueError), Run("chat"):
        find_substation("Lyon-Est")
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"name": "Lyon-Est"}
    assert GEN_AI_TOOL_CALL_RESULT not in tool.attributes


@telemetry.traced_tool
def load_by_hour(hours: Iterator[int]) -> Iterator[int]:
    """A lazy answer: nothing is computed before the application reads it."""
    return (hour * 100 for hour in hours)


@telemetry.traced_tool
def page_of_lines() -> dict:
    return {"count": 2, "lines": iter(["L1", "L2"])}


@telemetry.traced_tool
def first_line(lines: Iterator[str]) -> str:
    return next(lines)


@telemetry.traced_tool
def lines_until_the_connection_drops() -> Iterator[str]:
    def lines() -> Iterator[str]:
        yield "L1"
        raise Unavailable("connection lost")

    return lines()


@pytest.fixture(params=[False, True], ids=["content off", "content on"])
def content_off_and_on(request, monkeypatch) -> None:
    """Runs the test twice: the content not captured, then captured."""
    monkeypatch.setattr(package_recorder().sinks, "capture_message_content", request.param)


@pytest.mark.usefixtures("ohmnicall_telemetry", "content_off_and_on")
def test_an_iterator_a_tool_returns_reaches_the_application_unread():
    with Run("chat"):
        assert list(load_by_hour(iter([1, 2, 3]))) == [100, 200, 300]
        assert list(page_of_lines()["lines"]) == ["L1", "L2"]


@pytest.mark.usefixtures("ohmnicall_telemetry", "content_off_and_on")
def test_an_iterator_given_to_a_tool_is_read_by_the_tool_only():
    lines = iter(["L1", "L2", "L3"])
    with Run("chat"):
        assert first_line(lines) == "L1"
    assert list(lines) == ["L2", "L3"]


@pytest.mark.usefixtures("ohmnicall_telemetry", "content_off_and_on")
def test_an_error_raised_while_the_application_reads_an_iterator_reaches_it():
    with Run("chat"), pytest.raises(Unavailable, match="connection lost"):
        list(lines_until_the_connection_drops())


def test_an_iterator_is_named_in_the_content(ohmnicall_telemetry, monkeypatch):
    monkeypatch.setattr(package_recorder().sinks, "capture_message_content", True)
    with Run("chat"):
        load_by_hour(iter([1, 2, 3]))
    (tool,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"hours": "list_iterator"}
    assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_RESULT]) == "generator"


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


async def test_a_run_after_a_streamed_answer_closed_from_another_task_is_a_run_of_its_own(ohmnicall_telemetry):
    # The closing task cannot put back the context the answer's run was entered in: the ended run is left there.
    async def stream_answer():
        with Run("stopped"):
            for word in ("It", "is", "sunny"):
                yield word

    answer = stream_answer()
    assert await answer.__anext__() == "It"
    await asyncio.create_task(answer.aclose())
    with Run("next"):
        get_weather("Lyon")
    assert [
        (summary.attributes[GEN_AI_AGENT_NAME], summary.attributes[RUN_TOOL_CALLS])
        for summary in ohmnicall_telemetry.summaries()
    ] == [("stopped", 0), ("next", 1)]


async def test_a_run_in_a_task_that_outlives_the_run_it_was_started_in_is_a_run_of_its_own(ohmnicall_telemetry):
    answered = asyncio.Event()

    async def work_later() -> None:
        await answered.wait()
        with Run("later"):
            get_weather("Lyon")

    with Run("chat"):
        work = asyncio.create_task(work_later())
    answered.set()
    await work
    assert [
        (summary.attributes[GEN_AI_AGENT_NAME], summary.attributes[RUN_TOOL_CALLS])
        for summary in ohmnicall_telemetry.summaries()
    ] == [("chat", 0), ("later", 1)]


async def test_work_that_outlives_its_tool_call_is_recorded_in_the_run_never_on_the_call(ohmnicall_telemetry, caplog):
    returned = asyncio.Event()
    work: list[asyncio.Task[None]] = []

    async def work_later() -> None:
        await returned.wait()
        assert telemetry.plan(["forecast", "answer"], "chat") == 1
        telemetry.step_done(1)
        telemetry.tool_failed()
        get_weather("Lyon")

    @telemetry.traced_tool
    async def start_work() -> str:
        work.append(asyncio.create_task(work_later()))
        return "started"

    with caplog.at_level(logging.WARNING), telemetry.user_turn_context(USER, SESSION, 1), Run("chat"):
        await start_work()
        returned.set()
        await work[0]
    assert [record.getMessage() for record in caplog.records] == [
        "tool_failed() outside a tool call: nothing recorded"
    ]  # OpenTelemetry warns of nothing written on a span already ended
    spans = ohmnicall_telemetry.span_list()
    started, weather = by_name(spans, SpanName.TOOL_CALL)
    assert started.attributes[PLAN_NUMBER] == 0  # it ended before the plan
    assert weather.attributes[PLAN_NUMBER] == 1
    assert weather.parent.span_id == run_root(spans).context.span_id
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_TOOL_CALLS], summary.attributes[RUN_TOOL_ERRORS]) == (2, 0)
    assert len(summary.attributes[PLAN_PLANS]) == len(summary.attributes[PLAN_MARKS]) == 1


async def test_nothing_is_left_open_once_the_run_ends(ohmnicall_telemetry):
    with Run("chat"):
        assert not ohmnicall_telemetry.check_all_closed()  # the run and its span are held while it runs
    assert ohmnicall_telemetry.check_all_closed()


def test_the_tests_export_to_memory_only(ohmnicall_telemetry):
    assert ohmnicall_telemetry.exports_to_memory_only()
