#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The recorder: the runs and spans an adapter reports, written as the convention says.

It keeps the open runs and spans, and hands each span to the handler of its kind (HANDLERS), when it
starts and when it ends; plans.py keeps the plans, events.py writes the summary events.
"""

import threading
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry.logs import Logger
from opentelemetry.trace import Link, Tracer, set_span_in_context

from ..analysis.fingerprint import Fingerprint
from ..api import messages
from ..conventions import (
    CORRELATION_KEYS,
    ERROR_TYPE,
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
from ..logger import logger
from ..util.context_variables import context_owner
from ..util.guard import telemetry_guard
from . import plans
from .agent import Agent, AgentTurn, Handoff
from .agent_run import AgentRun
from .events import emit_summary
from .guardrail import Guardrail
from .handler import AdapterSpan, SpanHandler, SpanStart, end_status
from .llm_call import LlmCall
from .mcp_list_tools import McpListTools
from .metrics import GenAiMetrics
from .state import OpenSpan, RunKey, RunState, Sinks, SpanEnd, SpanKey, clean
from .tool_call import ToolCall

SECOND_RUN = 2  # a message's second run with a summary: reported once

# Why the package ends a span its code never ended (error.type abandoned), in OpenTelemetry's words.
TRACE_ENDED = "trace ended before span completion"
RUN_ENDED = "run ended before span completion"
APPLICATION_SHUTDOWN = "application shutdown"

# The handler of each span kind of the convention; the spans an adapter names itself get AdapterSpan.
HANDLERS: dict[SpanName, type[SpanHandler]] = {
    SpanName.AGENT_RUN: AgentRun,
    SpanName.AGENT: Agent,
    SpanName.AGENT_TURN: AgentTurn,
    SpanName.LLM_CALL: LlmCall,
    SpanName.TOOL_CALL: ToolCall,
    SpanName.HANDOFF: Handoff,
    SpanName.MCP_LIST_TOOLS: McpListTools,
    SpanName.GUARDRAIL: Guardrail,
}


def _detach(span: OpenSpan) -> None:
    """The span is no longer the current OTel span. Detached where it was attached only: elsewhere the context it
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
        self._runs: dict[RunKey, RunState] = {}
        self._open_spans: dict[SpanKey, OpenSpan] = {}  # the open spans of every run of the application
        # By span name: a member of SpanName, or the plain string an adapter gives (the same key).
        self._handlers: dict[str, SpanHandler] = {
            kind: handler(self.sinks, self._lock) for kind, handler in HANDLERS.items()
        }
        self._other_handler = AdapterSpan(self.sinks, self._lock)

    # --- Runs ----------------------------------------------------------------------------------------

    def start_run(self, run_key: RunKey) -> None:
        """A run starts for the message being handled (api/messages.py); without one, a telemetry issue."""
        state = self._new_run()
        with self._lock:
            self._runs[run_key] = state
        if not state.metadata:
            logger.issue("a run outside user_turn_context(...) and background_turn_context(...): no user, no session")

    def end_run(self, run_key: RunKey) -> None:
        """The run is over: its summary event, once its root span has ended. A second one for the same message
        is a telemetry issue: the code that runs the agent again (retries, relaunches) is outside run().
        Its spans still open are ended abandoned, but those an adapter ends itself (end_trace)."""
        with self._lock:
            state = self._runs.pop(run_key, None)
        if state is not None:
            self._abandon(state.open_span_keys, RUN_ENDED)
        if state is None or state.root is None:
            return
        with telemetry_guard("run summary"):
            emit_summary(self.sinks.logger, state)
        if state.message_runs is not None and next(state.message_runs) == SECOND_RUN:
            logger.issue(
                "a second run for the same message: put the code that runs the agent again "
                "(retries, relaunches) in run(), above it"
            )

    def has_agent(self, run_key: RunKey) -> bool:
        """Whether an agent has worked in the run so far."""
        with self._lock:
            state = self._runs.get(run_key)
        return state is not None and state.entry_agent is not None

    def mark_interrupted(self, run_key: RunKey) -> None:
        """Its latest SDK run was cut short: the application says so (the user stopped the answer), or the package
        saw a cancellation."""
        with self._lock:
            state = self._runs.get(run_key)
        if state is not None:
            state.interrupted = True

    def fail_run(self, run_key: RunKey, error_type: ErrorType) -> None:
        """The application reports that the run failed without raising (telemetry.run_failed): the first report
        gives its type."""
        with self._lock:
            state = self._runs.get(run_key)
        if state is not None and state.reported_error_type is None:
            state.reported_error_type = error_type

    def mark_ended_without_exception(self, run_key: RunKey) -> None:
        """The application's run() ends without an exception: what failed inside it was handled (caught, retried),
        and its status no longer comes from those failures."""
        with self._lock:
            state = self._runs.get(run_key)
        if state is not None:
            state.ended_without_exception = True

    def end_trace(self, span_keys: Iterable[SpanKey]) -> None:
        """An adapter's trace ended (its SDK's): the spans of it the adapter still has open are ended abandoned."""
        self._abandon(span_keys, TRACE_ENDED)

    def shutdown(self) -> None:
        """The application stops: the spans still open are ended abandoned."""
        with self._lock:
            open_span_keys = list(self._open_spans)
            self._runs.clear()
        self._abandon(open_span_keys, APPLICATION_SHUTDOWN)

    # --- Called while a span is open (api/) -----------------------------------------------

    def annotate(self, span_key: SpanKey, attributes: dict[str, Any]) -> None:
        """Set attributes on a span that is still open. An error type already given wins (telemetry.tool_failed
        called before the exception); a new attempt of the tool call clears it (retry_tool_call)."""
        with self._lock:
            span = self._open_spans.get(span_key)
        if span is None:
            return
        attributes = clean(attributes)
        given_error_type = attributes.pop(ERROR_TYPE, None)
        span.error_type = span.error_type or given_error_type
        span.args_hash = attributes.get(TOOL_ARGS_HASH, span.args_hash)
        span.otel.set_attributes(attributes)

    def retry_tool_call(self, span_key: SpanKey) -> None:
        """A new attempt of an open tool call (the application retries the tool function): the previous
        attempt's error was handled, the last attempt decides."""
        with self._lock:
            span = self._open_spans.get(span_key)
        if span is not None and span.kind == SpanName.TOOL_CALL:
            span.error_type = None

    def fail_tool_call(self, span_key: SpanKey, error_type: ErrorType) -> bool:
        """Mark an open tool call failed (telemetry.tool_failed); False if the span is not a tool call."""
        with self._lock:
            span = self._open_spans.get(span_key)
        if span is None or span.kind != SpanName.TOOL_CALL:
            return False
        span.error_type = error_type
        return True

    def record_plan(
        self,
        run_key: RunKey,
        span_key: SpanKey | None,
        steps: int,
        fingerprint: Fingerprint | None,
        agent_name: str,
    ) -> int | None:
        """A plan of `steps` steps created by `agent_name`, handed over in the run (telemetry.plan), on the current
        span.
        Returns its number in the run (1, 2...), None outside a known run."""
        now = time.time_ns()
        with self._lock:
            state = self._runs.get(run_key)
            if state is None:
                return None
            span = self._open_spans.get(span_key) if span_key is not None else None
            number = plans.add_plan(state, span, steps, fingerprint, agent_name, now)
        if span_key is not None:
            self.annotate(span_key, {PLAN_NUMBER: number, PLAN_STEPS: steps, PLAN_HASH: fingerprint})
        return number

    def record_step(
        self, run_key: RunKey, span_key: SpanKey | None, step_index: int, status: StepMarkStatus, plan: int | None
    ) -> None:
        """A step the app marked done or cancelled (telemetry.step_done / step_cancelled), on the current span (the
        tool call)."""
        now = time.time_ns()
        with self._lock:
            state = self._runs.get(run_key)
            if state is None:
                return
            span = self._open_spans.get(span_key) if span_key is not None else None
            plan = plans.add_step(state, span, step_index, status, plan, now)
        if span_key is not None:
            self.annotate(span_key, {PLAN_NUMBER: plan, PLAN_STEP_INDEX: step_index, PLAN_STEP_MARK_STATUS: status})

    # --- Spans -------------------------------------------------------------------------------------

    def start_span(
        self,
        run_key: RunKey,
        span_key: SpanKey,
        parent_key: SpanKey | None,
        kind: SpanName | str,
        *,
        agent_name: str | None = None,
        turn_index: int | None = None,
        tool_name: str | None = None,
        activate: bool = True,
        ended_by_adapter: bool = False,
    ) -> None:
        """A span starts. `kind`: a span name of the convention (agent_run, agent, agent_turn,
        llm_call, tool_call, handoff, mcp_list_tools, guardrail), or the adapter's own name. An
        agent_run with an `agent_name` (ohmnicall.openai.run(name)) is that run's agent.

        The span is the current OTel span until it ends, unless `activate` is False (activated()): what
        runs inside it (a tool's HTTP client, the MCP SDK's client spans, a model call's HTTP request)
        hangs under it, in the run's trace, with or without a web request around the run. Adapters
        start and end a span in the same task, as the agent SDKs make their own spans current.
        `ended_by_adapter`: a span of an SDK's trace, which the adapter ends abandoned at the trace's end (end_trace)
        if the SDK has not, rather than at its run's end: the SDK may end it after the run, in its own task.
        A telemetry failure here is a telemetry issue: it never reaches the adapter, nor the application."""
        with telemetry_guard("span start"):
            now = time.time_ns()
            with self._lock:
                state = self._runs.get(run_key)
                parent = self._open_spans.get(parent_key) if parent_key else None
            if state is None:  # every run starts with the application's run(): a span outside one is not recorded
                return

            handler = self._handler(kind)
            start = SpanStart(parent, agent_name, turn_index, tool_name, activate)
            provenance = handler.provenance(start, state)
            attributes = {**state.correlation, **handler.attributes(start, state, provenance)}
            otel_span = self._tracer.start_span(
                str(kind),  # a plain string, even for a SpanName member: what exporters expect
                context=handler.parent_context(start, state),
                attributes=clean(attributes),
                # The root of background work's run: a trace of its own, linked to the span it was started from.
                links=[Link(state.started_from)] if provenance == Provenance.ROOT and state.started_from else None,
                start_time=now,
            )
            span = OpenSpan(
                key=span_key, otel=otel_span, kind=kind, start_ns=now, provenance=provenance, tool_name=tool_name
            )
            state.spans += 1
            handler.started(span, start, state)
            if activate:
                span.context_token = otel_context.attach(set_span_in_context(otel_span))
                span.context_owner = context_owner()
            if parent is not None and span.agent_name is None:
                span.agent_name = parent.agent_name  # the agent it works for

            with self._lock:
                self._open_spans[span_key] = span
                if not ended_by_adapter:
                    state.open_span_keys.add(span_key)

    @contextmanager
    def activated(self, span_key: SpanKey) -> Generator[None]:
        """The span is the current OTel span within the block (a model call whose span outlives the
        HTTP request: a stream read later, elsewhere)."""
        with self._lock:
            span = self._open_spans.get(span_key)
        if span is None:
            yield
            return
        token = otel_context.attach(set_span_in_context(span.otel))
        try:
            yield
        finally:
            otel_context.detach(token)

    def end_span(self, run_key: RunKey, span_key: SpanKey, end: SpanEnd) -> None:
        """A span ends. A telemetry failure here is a telemetry issue: it never reaches the adapter, nor the
        application."""
        with telemetry_guard("span end"):
            with self._lock:
                span = self._open_spans.pop(span_key, None)
                state = self._runs.get(run_key)
                if state is not None:
                    state.open_span_keys.discard(span_key)
            if span is None:
                return
            now = time.time_ns()
            error_type = end_status(span, end)
            if state is not None:  # a span ending after its run (already summed up) gets its status only
                handler = self._handler(span.kind)
                if error_type and handler.fails_the_run:
                    state.error_types.append(error_type)
                handler.end(end, span, state, now, error_type)

            span.otel.end(end_time=now)
            _detach(span)

    # --- Internals -------------------------------------------------------------------------------

    def _abandon(self, span_keys: Iterable[SpanKey], reason: str) -> None:
        """End the spans still open among these, which their code never ended, in error: they reach the backend, and
        their run's summary is unchanged."""
        with self._lock:
            selected_spans = [self._open_spans.pop(key) for key in list(span_keys) if key in self._open_spans]
        for span in selected_spans:
            with telemetry_guard("abandoned span end"):
                end_status(span, SpanEnd(error=reason, error_type=ErrorType.ABANDONED))
                span.otel.end()
                _detach(span)

    def _handler(self, kind: SpanName | str) -> SpanHandler:
        return self._handlers.get(kind, self._other_handler)

    def _new_run(self) -> RunState:
        metadata = messages.current()  # the message the app reported (its context, api/messages.py)
        return RunState(
            correlation=clean({k: metadata.get(k) for k in CORRELATION_KEYS}),
            metadata=metadata,
            started_from=messages.started_from(),
            message_runs=messages.run_counter(),
        )
