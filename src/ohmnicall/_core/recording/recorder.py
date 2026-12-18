#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The recorder: the runs and spans an adapter reports, written as the convention says.

It keeps the open spans, and hands each one to the handler of its kind (HANDLERS), when it starts and when
it ends, with its summary event (events.py); plans.py keeps the plans. A run is open as long as its root span is.
"""

import queue
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager

from opentelemetry import context as otel_context
from opentelemetry.logs import Logger
from opentelemetry.trace import Link, Tracer, set_span_in_context
from opentelemetry.util.types import AttributeValue

from ..analysis.fingerprint import Fingerprint
from ..api import messages
from ..conventions import (
    CORRELATION_KEYS,
    PLAN_HASH,
    PLAN_NUMBER,
    PLAN_STEP_INDEX,
    PLAN_STEP_MARK_STATUS,
    PLAN_STEPS,
    TOOL_ARGS_HASH,
    ErrorType,
    Provenance,
    SpanName,
    StepMarkStatus,
)
from ..current_span import with_current_span
from ..logger import logger
from ..util.context_variables import context_owner
from ..util.guard import telemetry_guard
from ..util.text import to_ascii
from . import plans
from .agent import Agent, AgentTurn, Handoff
from .agent_run import AgentRun
from .handler import SpanHandler, SpanStart, end_status, set_error
from .llm_call import LlmCall
from .metrics import GenAiMetrics
from .state import OpenSpan, RaisedError, RunState, Sinks, SpanEnd, clean
from .tool_call import ToolCall

# Why the package ends a span its code never ended (error.type abandoned), in OpenTelemetry's words.
TRACE_ENDED = "trace ended before span completion"
RUN_ENDED = "run ended before span completion"
APPLICATION_SHUTDOWN = "application shutdown"

# The handler of each span kind of the convention; the spans an adapter names itself get SpanHandler.
HANDLERS: dict[SpanName, type[SpanHandler]] = {
    SpanName.AGENT_RUN: AgentRun,
    SpanName.AGENT: Agent,
    SpanName.AGENT_TURN: AgentTurn,
    SpanName.LLM_CALL: LlmCall,
    SpanName.TOOL_CALL: ToolCall,
    SpanName.HANDOFF: Handoff,
    SpanName.MCP_LIST_TOOLS: SpanHandler,
    SpanName.GUARDRAIL: SpanHandler,
}


def _detach(span: OpenSpan) -> None:
    """The span is no longer the current one. Detached where it was attached only: elsewhere the context it
    was attached in is not the current one (OTel would refuse it), and that context ends with its task."""
    if span.context_token is not None and span.context_owner == context_owner():
        otel_context.detach(span.context_token)


class Recorder:
    def __init__(
        self,
        tracer: Tracer,
        otel_logger: Logger,
        metrics: GenAiMetrics,
        *,
        capture_message_content: bool,
    ) -> None:
        self._tracer = tracer
        self.sinks = Sinks(otel_logger, metrics, capture_message_content)
        self._lock = threading.Lock()
        self._deferred: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()  # what finalizers left to do
        # The open spans of every run of the application: a set, in the order they started.
        self._open_spans: dict[OpenSpan, None] = {}
        # By span name: a member of SpanName, or the plain string an adapter gives (the same key).
        self._handlers: dict[str, SpanHandler] = {
            kind: handler(self.sinks, self._lock) for kind, handler in HANDLERS.items()
        }
        self._other_handler = SpanHandler(self.sinks, self._lock)

    # --- Runs ----------------------------------------------------------------------------------------

    def defer(self, work: Callable[[], None]) -> None:
        """Work a finalizer or a weakref callback leaves to the recorder's next start of a run or a span, end of a
        run, or shutdown. Garbage collection runs them anywhere, even in a thread holding the recorder's lock or
        OpenTelemetry's: they must take none, and SimpleQueue.put takes none."""
        self._deferred.put(work)

    def start_run(self, agent_name: str | None) -> OpenSpan | None:
        """A run starts for the message being handled (api/messages.py); without one, a telemetry issue. Returns its
        root span, None when the telemetry fails to start it. `agent_name` (ohmnicall.openai.run(name)): its agent."""
        self._run_deferred()
        run = self._new_run()
        if not run.metadata:
            logger.issue("a run outside user_turn_context(...) and background_turn_context(...): no user, no session")
        root = None
        with telemetry_guard("run start"):
            root = self._start(run, SpanName.AGENT_RUN, SpanStart(agent_name=to_ascii(agent_name)))
        return root

    def end_run(self, root: OpenSpan, end: SpanEnd) -> None:
        """The run is over: its root span ends, with its summary event. Its spans still open are ended abandoned, but
        those an adapter ends itself (end_trace)."""
        self._run_deferred()  # a call whose stream was left: ended as such and counted, not abandoned
        if not self._is_open(root):  # the application stopped before it (shutdown)
            return
        self.end_span(root, end)
        run = root.run
        run.ended = True
        with self._lock:
            left_open = [span for span in self._open_spans if span.run is run and not span.ended_by_adapter]
        self._abandon(left_open, RUN_ENDED)

    def end_trace(self, spans: Iterable[OpenSpan]) -> None:
        """An adapter's trace ended (its SDK's): the spans of it the adapter still has open are ended abandoned."""
        self._abandon(spans, TRACE_ENDED)

    def shutdown(self) -> None:
        """The application stops: the spans still open are ended abandoned."""
        self._run_deferred()
        with self._lock:
            open_spans = list(self._open_spans)
        self._abandon(open_spans, APPLICATION_SHUTDOWN)

    # --- Called while a span is open (api/): nothing on a span already ended ----------------------

    def record_args_hash(self, span: OpenSpan | None, args_hash: Fingerprint) -> None:
        """The fingerprint of an open tool call's arguments; nothing if the span is not a tool call."""
        if span is not None and self._is_open_tool_call(span):
            span.args_hash = args_hash
            span.otel.set_attribute(TOOL_ARGS_HASH, args_hash)

    def record_raised_error(self, span: OpenSpan, raised_error: RaisedError | None) -> None:
        """What the function of an open tool call raised, None when it returned: the call's error, if its SDK fails it
        without giving its exception. Nothing if the span is not a tool call."""
        if self._is_open_tool_call(span):
            span.raised_error = raised_error

    def retry_tool_call(self, span: OpenSpan) -> None:
        """A new attempt of an open tool call (the application retries the tool function): the previous
        attempt's error was handled, the last attempt decides."""
        if self._is_open_tool_call(span):
            span.reported_error_type = span.raised_error = None

    def fail_tool_call(self, span: OpenSpan, error_type: ErrorType) -> bool:
        """Mark an open tool call failed (telemetry.tool_failed); False if the span is not a tool call."""
        if not self._is_open_tool_call(span):
            return False
        span.reported_error_type = error_type
        return True

    def record_plan(self, span: OpenSpan, steps: int, fingerprint: Fingerprint, agent_name: str) -> int | None:
        """A plan of `steps` steps created by `agent_name`, handed over in the run (telemetry.plan), on the current
        span. Returns its number in the run (1, 2...), None once the application has stopped."""
        now, run = time.time_ns(), span.run
        with self._lock:
            if run.root not in self._open_spans:
                return None
            open_span = span if span in self._open_spans else None
            number = plans.add_plan(run, open_span, steps, fingerprint, to_ascii(agent_name), now)
        self._annotate(span, {PLAN_NUMBER: number, PLAN_STEPS: steps, PLAN_HASH: fingerprint})
        return number

    def record_step(self, span: OpenSpan, step_index: int, status: StepMarkStatus, plan: int | None) -> None:
        """A step the app marked done or cancelled (telemetry.step_done / step_cancelled), on the current span (the
        tool call)."""
        now, run = time.time_ns(), span.run
        with self._lock:
            if run.root not in self._open_spans:
                return
            open_span = span if span in self._open_spans else None
            plan = plans.add_step(run, open_span, step_index, status, plan, now)
        self._annotate(span, {PLAN_NUMBER: plan, PLAN_STEP_INDEX: step_index, PLAN_STEP_MARK_STATUS: status})

    # --- Spans -------------------------------------------------------------------------------------

    def start_span(
        self,
        parent: OpenSpan,
        kind: SpanName | str,
        *,
        agent_name: str | None = None,
        turn_index: int | None = None,
        tool_name: str | None = None,
        activate: bool = True,
        is_sdk_span: bool = False,
        ended_by_adapter: bool = False,
    ) -> OpenSpan | None:
        """A span starts in its parent's run, under it (under the run's root when the parent has ended); returns it,
        None when it is not recorded. `kind`: a span name of the convention (agent_run, agent, agent_turn, llm_call,
        tool_call, handoff, mcp_list_tools, guardrail), or the adapter's own name.

        The span is the current one until it ends, the package's (current_span.py) and OpenTelemetry's, unless
        `activate` is False (activated()): what runs inside it (a tool's HTTP client, the MCP SDK's client
        spans, a model call's HTTP request) hangs under it, in the run's trace, with or without a web request
        around the run. Adapters start and end a span in the same task, as the agent SDKs make their own spans
        current.
        `is_sdk_span`: an agent SDK's span, whose adapter reports the tool and model calls made in it.
        `ended_by_adapter`: a span of an SDK's trace, which the adapter ends abandoned at the trace's end (end_trace)
        if the SDK has not, rather than at its run's end: the SDK may end it after the run, in its own task.
        A telemetry failure here is a telemetry issue: it never reaches the adapter, nor the application."""
        self._run_deferred()
        started = None
        with telemetry_guard("span start"):
            with self._lock:
                if parent.run.root not in self._open_spans:  # the run is over
                    return None
                open_parent = parent if parent in self._open_spans else None
            start = SpanStart(
                open_parent, to_ascii(agent_name), turn_index, tool_name, activate, is_sdk_span, ended_by_adapter
            )
            started = self._start(parent.run, kind, start)
        return started

    @contextmanager
    def activated(self, span: OpenSpan | None) -> Generator[None]:
        """The span is the current OTel span within the block (a model call whose span outlives the
        HTTP request: a stream read later, elsewhere)."""
        if span is None or not self._is_open(span):
            yield
            return
        token = otel_context.attach(set_span_in_context(span.otel))
        try:
            yield
        finally:
            otel_context.detach(token)

    def end_span(self, span: OpenSpan | None, end: SpanEnd) -> None:
        """A span ends, once: nothing if it has already ended (abandoned), nor for None, a span not recorded. A
        telemetry failure here is a telemetry issue: it never reaches the adapter, nor the application."""
        with telemetry_guard("span end"):
            with self._lock:
                if span is None or span not in self._open_spans:
                    return
                is_run_open = span.run.root in self._open_spans
                del self._open_spans[span]
            now = time.time_ns()
            error_type = end_status(span, end)
            handler = self._handler(span.kind)
            handler.describe(end, span)
            if is_run_open:  # a span ending after its run is not counted: the run is already summed up
                span.run.ended_spans[span.kind] += 1
                handler.end(end, span, span.run, now, error_type)

            span.otel.end(end_time=now)
            _detach(span)

    # --- Internals -------------------------------------------------------------------------------

    def _run_deferred(self) -> None:
        """The work finalizers left (defer), outside any lock."""
        while True:
            try:
                work = self._deferred.get_nowait()
            except queue.Empty:
                return
            with telemetry_guard("deferred work"):
                work()

    def _start(self, run: RunState, kind: SpanName | str, start: SpanStart) -> OpenSpan:
        """The span started, written by the handler of its kind, open until it is ended or abandoned."""
        now = time.time_ns()
        handler = self._handler(kind)
        provenance = handler.provenance(start, run)
        attributes = {**run.correlation, **handler.attributes(start, run, provenance)}
        otel_span = self._tracer.start_span(
            str(kind),  # a plain string, even for a SpanName member: what exporters expect
            context=handler.parent_context(start, run),
            attributes=clean(attributes),
            # The root of background work's run: a trace of its own, linked to the span it was started from.
            links=[Link(run.started_from)] if provenance == Provenance.ROOT and run.started_from else None,
            start_time=now,
        )
        span = OpenSpan(
            run=run,
            otel=otel_span,
            kind=kind,
            start_ns=now,
            provenance=provenance,
            is_sdk_span=start.is_sdk_span,
            ended_by_adapter=start.ended_by_adapter,
            tool_name=start.tool_name,
        )
        run.spans += 1
        if start.parent is not None:
            span.agent_name = start.parent.agent_name  # the agent it works for, unless it is an agent's own
        handler.started(span, start, run)
        if start.activate:
            span.context_token = otel_context.attach(with_current_span(span, set_span_in_context(otel_span)))
            span.context_owner = context_owner()
        with self._lock:
            self._open_spans[span] = None
        return span

    def _abandon(self, spans: Iterable[OpenSpan], reason: str) -> None:
        """End the spans still open among these, which their code never ended, in error: they reach the backend, and
        their run's summary is unchanged."""
        with self._lock:
            never_ended = [span for span in spans if span in self._open_spans]
            for span in never_ended:
                del self._open_spans[span]
        for span in never_ended:
            with telemetry_guard("abandoned span end"):
                set_error(span.otel, ErrorType.ABANDONED, reason)
                self._handler(span.kind).describe(SpanEnd(), span)
                span.otel.end()
                _detach(span)

    def _is_open(self, span: OpenSpan) -> bool:
        with self._lock:
            return span in self._open_spans

    def _is_open_tool_call(self, span: OpenSpan) -> bool:
        return span.kind == SpanName.TOOL_CALL and self._is_open(span)

    def _annotate(self, span: OpenSpan, attributes: Mapping[str, AttributeValue]) -> None:
        """Set attributes on a span that is still open."""
        if self._is_open(span):
            span.otel.set_attributes(clean(attributes))

    def _handler(self, kind: SpanName | str) -> SpanHandler:
        return self._handlers.get(kind, self._other_handler)

    def _new_run(self) -> RunState:
        metadata = messages.current()  # the message the app reported (its context, api/messages.py)
        return RunState(
            correlation=clean({k: metadata.get(k) for k in CORRELATION_KEYS}),
            metadata=metadata,
            started_from=messages.started_from(),
        )
