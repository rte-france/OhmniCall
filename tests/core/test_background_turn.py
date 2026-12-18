#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Background work (background_turn_context): a trace of its own, its run's root linked to the span it was started
from, whatever the way it is started, nested, closed or run at the same time as other work; the application's other
context variables and OpenTelemetry's baggage left as they are."""

import asyncio
import contextvars
import logging
from collections.abc import AsyncGenerator

import pytest
from opentelemetry import baggage, trace
from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider

import ohmnicall as telemetry
from ohmnicall._core.api.runs import Run
from ohmnicall._core.conventions import TRACE_ORIGIN, TRACE_PROVENANCE, Origin, Provenance, SpanName

USER, SESSION = "alice", "session-1"
APPLICATION_VARIABLE: contextvars.ContextVar[str | None] = contextvars.ContextVar("application", default=None)
# What OpenTelemetry logs when a context is detached where it was not attached.
DETACH_FAILURE = "Failed to detach context"


def roots(spans: list[ReadableSpan]) -> dict[str, ReadableSpan]:
    """The runs' roots, by the run's agent name."""
    return {
        str((span.attributes or {})[telemetry.conventions.GEN_AI_AGENT_NAME]): span
        for span in spans
        if span.name == SpanName.AGENT_RUN and (span.attributes or {}).get(TRACE_PROVENANCE) == Provenance.ROOT
    }


def named(spans: list[ReadableSpan], name: str) -> ReadableSpan:
    (span,) = [span for span in spans if span.name == name]
    return span


def identity(span: ReadableSpan) -> trace.SpanContext:
    assert span.context is not None
    return span.context


def linked_to(root: ReadableSpan) -> list[trace.SpanContext]:
    return [link.context for link in root.links]


def test_background_work_started_from_a_turn_is_a_trace_of_its_own_linked_to_it(ohmnicall_telemetry):
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("request") as request, telemetry.user_turn_context(USER, SESSION, 1):
        with telemetry.background_turn_context(USER, SESSION), Run("suggestion"):
            pass
    spans = ohmnicall_telemetry.span_list()
    root = roots(spans)["suggestion"]
    assert root.parent is None
    assert identity(root).trace_id != request.get_span_context().trace_id
    assert linked_to(root) == [request.get_span_context()]
    assert (root.attributes or {})[TRACE_ORIGIN] == Origin.BACKGROUND
    assert (named(spans, "request").attributes or {})[TRACE_ORIGIN] == Origin.USER


def test_background_work_started_outside_any_span_is_linked_to_nothing(ohmnicall_telemetry):
    with telemetry.background_turn_context(None), Run("job"):
        pass
    root = roots(ohmnicall_telemetry.span_list())["job"]
    assert root.parent is None and not root.links


@telemetry.traced_tool
def get_weather(city: str) -> str:
    return "sunny"


def test_only_the_root_carries_the_link(ohmnicall_telemetry):
    """The package's own spans under the root (a traced tool's) are in its trace, without a link."""
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")
    with tracer.start_as_current_span("request"), telemetry.background_turn_context(USER), Run("job"):
        get_weather("Lyon")
    spans = ohmnicall_telemetry.span_list()
    tool, root = named(spans, SpanName.TOOL_CALL), roots(spans)["job"]
    assert tool.parent is not None and tool.parent.span_id == identity(root).span_id
    assert not tool.links


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_the_application_context_variables_stay_and_the_trace_comes_back():
    tracer = trace.get_tracer("test")
    observer = APPLICATION_VARIABLE.set("observer")
    try:
        with tracer.start_as_current_span("request") as request:
            with telemetry.background_turn_context(USER):
                assert APPLICATION_VARIABLE.get() == "observer"
                assert not trace.get_current_span().get_span_context().is_valid
            assert trace.get_current_span() is request
    finally:
        APPLICATION_VARIABLE.reset(observer)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_the_baggage_stays():
    tracer = trace.get_tracer("test")
    with_baggage = otel_context.attach(baggage.set_baggage("tenant", "rte"))
    try:
        with tracer.start_as_current_span("request"), telemetry.background_turn_context(USER):
            assert baggage.get_baggage("tenant") == "rte"
    finally:
        otel_context.detach(with_baggage)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_the_trace_comes_back_when_the_work_fails():
    tracer = trace.get_tracer("test")
    with tracer.start_as_current_span("request") as request:
        with pytest.raises(RuntimeError), telemetry.background_turn_context(USER):
            raise RuntimeError
        assert trace.get_current_span() is request


async def test_background_work_started_from_a_run_in_progress_is_a_run_of_its_own(ohmnicall_telemetry):
    """A task created in the user's run, which outlives it: its run is not the user's."""
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")

    async def suggest() -> None:
        await asyncio.sleep(0)
        with telemetry.background_turn_context(USER, SESSION), Run("suggestion"):
            get_weather("Paris")

    with tracer.start_as_current_span("request"), telemetry.user_turn_context(USER, SESSION, 1), Run("answer"):
        task = asyncio.create_task(suggest())
        get_weather("Lyon")
    await task
    spans = ohmnicall_telemetry.span_list()
    found = roots(spans)
    assert found.keys() == {"answer", "suggestion"}
    assert found["suggestion"].parent is None
    assert linked_to(found["suggestion"]) == [identity(found["answer"])]  # the span open when the task was created
    tools = [span for span in spans if span.name == SpanName.TOOL_CALL]
    assert {identity(tool).trace_id for tool in tools} == {identity(root).trace_id for root in found.values()}
    assert len(ohmnicall_telemetry.summaries()) == 2


async def test_concurrent_turns_each_link_their_background_work_to_themselves(ohmnicall_telemetry):
    """Two turns at once, each starting background work as a task while the other runs: no link crosses over."""
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")
    both_started = asyncio.Barrier(2)

    async def suggest(name: str) -> None:
        with telemetry.background_turn_context(USER, SESSION), Run(name):
            await asyncio.sleep(0)

    async def turn(name: str) -> trace.SpanContext:
        with tracer.start_as_current_span(f"request {name}") as request, telemetry.user_turn_context(USER, name, 1):
            await both_started.wait()
            await asyncio.create_task(suggest(f"suggestion {name}"))
            return request.get_span_context()

    first, second = await asyncio.gather(turn("a"), turn("b"))
    found = roots(ohmnicall_telemetry.span_list())
    assert linked_to(found["suggestion a"]) == [first]
    assert linked_to(found["suggestion b"]) == [second]


async def test_a_plain_call_in_a_task_leaves_the_turn_that_started_it_in_its_trace(ohmnicall_telemetry):
    """Called alone (no `with`) at the start of the task: the task's copy of the context changes, not the turn's."""
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")

    async def suggest() -> None:
        telemetry.background_turn_context(USER, SESSION)
        with Run("suggestion"):
            pass

    with tracer.start_as_current_span("request") as request, telemetry.user_turn_context(USER, SESSION, 1):
        await asyncio.create_task(suggest())
        assert trace.get_current_span() is request
        with Run("answer"):
            pass
    found = roots(ohmnicall_telemetry.span_list())
    assert identity(found["answer"]).trace_id == request.get_span_context().trace_id
    assert linked_to(found["suggestion"]) == [request.get_span_context()]


def test_background_work_inside_background_work_links_to_the_outer_work(ohmnicall_telemetry):
    """(A run() inside another is part of it: the outer work is a span of the application's.)"""
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")
    with telemetry.background_turn_context(USER), tracer.start_as_current_span("outer") as outer:
        with telemetry.background_turn_context(USER), Run("inner"):
            pass
    inner = roots(ohmnicall_telemetry.span_list())["inner"]
    assert inner.parent is None and identity(inner).trace_id != outer.get_span_context().trace_id
    assert linked_to(inner) == [outer.get_span_context()]


def test_a_user_turn_inside_background_work_is_linked_to_nothing(ohmnicall_telemetry):
    """A user's turn reported inside background work started from a span stays in the current trace: no link of its
    own, not even the background work's."""
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")
    with (
        tracer.start_as_current_span("request"),
        telemetry.background_turn_context(USER),
        tracer.start_as_current_span("job") as job,
    ):
        with telemetry.user_turn_context(USER, SESSION, 1), Run("answer"):
            pass
    answer = roots(ohmnicall_telemetry.span_list())["answer"]
    assert not answer.links
    assert answer.parent is not None and answer.parent.span_id == job.get_span_context().span_id


async def test_a_stream_closed_by_another_task_gives_no_detach_failure(ohmnicall_telemetry, caplog):
    """Background work streamed by a generator, read in one task and closed in another (the user's Stop): the
    context cannot be put back there, and nothing is logged."""

    async def stream() -> AsyncGenerator[int]:
        with telemetry.background_turn_context(USER, SESSION), Run("stream"):
            yield 1
            yield 2

    answer = stream()

    async def read_first() -> int:
        return await anext(answer)

    with caplog.at_level(logging.ERROR):
        assert await asyncio.create_task(read_first()) == 1
        await asyncio.create_task(answer.aclose())
    assert DETACH_FAILURE not in caplog.text
    assert "stream" in roots(ohmnicall_telemetry.span_list())


async def test_a_stream_read_to_its_end_in_one_task_gives_the_trace_back(ohmnicall_telemetry, caplog):
    tracer = ohmnicall_telemetry.tracer_provider.get_tracer("test")

    async def stream() -> AsyncGenerator[int]:
        with telemetry.background_turn_context(USER, SESSION):
            yield 1

    with caplog.at_level(logging.ERROR), tracer.start_as_current_span("request") as request:
        assert [item async for item in stream()] == [1]
        assert trace.get_current_span() is request
    assert DETACH_FAILURE not in caplog.text


@pytest.mark.usefixtures("ohmnicall_without_setup")
def test_without_setup_the_trace_is_left_as_it_is():
    tracer = TracerProvider().get_tracer("test")
    with tracer.start_as_current_span("request") as request, telemetry.background_turn_context(USER):
        assert trace.get_current_span() is request
