#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""openai-agents TracingProcessor: reports the SDK's traces and spans to the recorder (core/recording/recorder.py).

The SDK has no OTLP exporter and no standard user / session attribute: this processor replaces its
default one (which would export to the OpenAI platform) and tells the recorder what each SDK span is,
in the convention's terms. The content (question, answers, tool arguments) is only there when the
application's RunConfig keeps trace_include_sensitive_data=True (the SDK's default).

SDK hierarchy (openai-agents 0.24): trace -> task -> agent -> turn -> generation | function | ...

A failed step: the SDK ends its span with the error's text only (none without sensitive data), while the exception
is leaving it. The span takes the type of that exception. The agent's span: when its own exception gives no precise
type, the one of its last failed step (a model call, a tool call); when the SDK fails its turn and not the agent, the
turn's error.

A trace that starts inside a run already known (run(), another SDK's run) joins that run: its
task becomes a sub-run of it, and the message keeps a single run. The SDK reports a trace or a span
before making it current, in the caller's context, which still sees the enclosing run.
"""

import sys
from typing import Any, NamedTuple, override

from agents.tracing import Span, Trace, TracingProcessor
from agents.tracing.span_data import (
    AgentSpanData,
    FunctionSpanData,
    GenerationSpanData,
    GuardrailSpanData,
    HandoffSpanData,
    MCPListToolsSpanData,
    ResponseSpanData,
    TaskSpanData,
    TurnSpanData,
)

# The SDK marks the task of a model call it cancels at its time limit; it reads the mark back for its own spans, with
# no public accessor (a sentinel test watches it).
from agents.util._error_tracing import get_current_task_model_timeout_error

from ..core.analysis import content
from ..core.api.current_span import current_span, stamp
from ..core.conventions import GENERIC_ERROR_TYPES, ErrorType
from ..core.errors.classification import classify
from ..core.logger import logger
from ..core.recording import Recorder, RunKey, SpanEnd, SpanKey
from ..core.util.guard import telemetry_guard
from . import spans
from .span_kinds import KINDS


class Joined(NamedTuple):
    """The enclosing run an SDK trace joined."""

    run_key: RunKey
    top_span: SpanKey | None  # the span the trace's top spans hang under


# Traces that joined the application's run(), by trace id: the only ones recorded.
_joined: dict[str, Joined] = {}
# Traces in progress: trace id -> stamp() (py) when they started (became current); their spans in progress, by
# trace id: span id -> the same. A trace's end forgets its spans, those never ended too.
type TraceId = str  # the SDK's trace id
type SpanId = str  # the SDK's span id
type Stamp = int  # stamp() (py)
_stamps: dict[TraceId, Stamp] = {}
_span_stamps: dict[TraceId, dict[SpanId, Stamp]] = {}
# The error type of each trace's last step (model call, tool call), when it failed: for the agent that made it. A new
# model call starts afresh.
_step_errors: dict[str, ErrorType] = {}
# The end of each failed turn, by its agent's span id: for an agent the SDK ends without the turn's error.
_failed_turns: dict[str, SpanEnd] = {}


def model_timeout() -> Exception | None:
    """The SDK's time limit, when it is what cancels the current model call."""
    return get_current_task_model_timeout_error()


def raised_type() -> ErrorType | None:
    """The type of the exception the SDK's code is raising while it ends a failed span, when the error classes know
    it: the span keeps the exception's text only, none without sensitive data."""
    raised = sys.exception()
    if raised is None:
        return None
    error_type = classify(raised, ErrorType.OTHER)
    return None if error_type == ErrorType.OTHER else error_type


def run_key(trace_id: str) -> RunKey | None:
    """The run an SDK trace joined: the application's run() around it (None: a trace outside run(), not recorded)."""
    joined = _joined.get(trace_id)
    return joined.run_key if joined else None


def top_span(trace_id: str) -> SpanKey | None:
    """The span a joined trace's top spans hang under."""
    joined = _joined.get(trace_id)
    return joined.top_span if joined else None


def trace_stamp(trace_id: TraceId) -> Stamp:
    """When the trace became current (0: not in progress)."""
    return _stamps.get(trace_id, 0)


def span_stamp(trace_id: TraceId, span_id: SpanId) -> Stamp:
    """When the trace's span became current (0: not in progress)."""
    return _span_stamps.get(trace_id, {}).get(span_id, 0)


class TelemetryProcessor(TracingProcessor):
    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def on_trace_start(self, trace: Trace) -> None:
        enclosing = current_span()
        if enclosing is None:  # the developer forgot run(): nothing of this trace is recorded
            logger.issue(
                "an openai-agents run outside run(), not recorded: put ohmnicall.openai_agents.run() around the code "
                "that runs it"
            )
            return
        _stamps[trace.trace_id] = stamp()
        _joined[trace.trace_id] = Joined(run_key=enclosing.run_key, top_span=enclosing.span_key)

    @override
    def on_trace_end(self, trace: Trace) -> None:
        if _joined.pop(trace.trace_id, None) is None:
            return
        _stamps.pop(trace.trace_id, None)
        open_span_ids = _span_stamps.pop(trace.trace_id, {})  # the spans of the trace the SDK has not ended
        _step_errors.pop(trace.trace_id, None)
        self._recorder.end_trace(SpanKey(span_id) for span_id in open_span_ids)

    @override
    def on_span_start(self, span: Span[Any]) -> None:
        if span.trace_id not in _joined:
            return
        with telemetry_guard("openai-agents span start"):
            self._start(span)

    @override
    def on_span_end(self, span: Span[Any]) -> None:
        joined = _joined.get(span.trace_id)
        if joined is None:
            return
        # A telemetry bug while describing the span leaves it described as far as it got, never open.
        _span_stamps.get(span.trace_id, {}).pop(span.span_id, None)
        end = SpanEnd(error=span.error["message"] if span.error else None)
        with telemetry_guard("openai-agents span description"):
            self._describe(span, end)
        self._recorder.end_span(joined.run_key, SpanKey(span.span_id), end)

    @override
    def shutdown(self) -> None:
        self._recorder.shutdown()

    @override
    def force_flush(self) -> None:
        pass

    def _start(self, span: Span[Any]) -> None:
        joined = _joined[span.trace_id]
        data = span.span_data
        _span_stamps.setdefault(span.trace_id, {})[span.span_id] = stamp()
        if isinstance(data, GenerationSpanData | ResponseSpanData):  # a new model call: nothing of the previous one
            _step_errors.pop(span.trace_id, None)
        self._recorder.start_span(
            joined.run_key,
            SpanKey(span.span_id),
            SpanKey(span.parent_id) if span.parent_id else joined.top_span,
            KINDS.get(type(data), f"custom.{getattr(data, 'name', data.type)}"),
            agent_name=data.name if isinstance(data, AgentSpanData) else getattr(data, "agent_name", None),
            turn_index=data.turn if isinstance(data, TurnSpanData) else None,
            tool_name=data.name if isinstance(data, FunctionSpanData) else None,
            ended_by_adapter=True,
        )

    def _describe(self, span: Span[Any], end: SpanEnd) -> None:
        """What the SDK's span tells, in the convention's terms."""
        data = span.span_data
        if span.error:
            end.error_type = raised_type() or spans.error_type(data, span.error)
        match data:
            case GenerationSpanData() | ResponseSpanData():
                if end.error_type is not None:  # a failed model call: its type, for the agent that made it
                    if model_timeout() is not None:
                        end.error_type = ErrorType.TIMEOUT  # cancelled: no exception of the model's own
                    _step_errors[span.trace_id] = end.error_type
                end.request_model = getattr(data, "model", None)  # a Responses span names none: the adapter hands it
                end.usage = spans.usage(data.usage)
                end.content = spans.llm_content(data)
            case FunctionSpanData():
                if end.error_type is not None:  # a failed tool call: its type, for the agent that made it
                    _step_errors[span.trace_id] = end.error_type
                end.mcp_server = data.mcp_data.get("server") if data.mcp_data else None
                end.content = content.tool_call(data.input, data.output)
                end.args_hash = spans.args_hash(data.name, end.mcp_server, data.input)
            case HandoffSpanData():
                end.handoff_from, end.handoff_to = data.from_agent, data.to_agent
            case MCPListToolsSpanData():
                end.mcp_server = data.server
                end.tools_count = len(data.result) if data.result is not None else None
            case GuardrailSpanData():
                end.guardrail_name, end.guardrail_triggered = data.name, data.triggered
            case TaskSpanData():
                end.usage = spans.usage(getattr(data, "usage", None))  # the SDK's total for the run
            case TurnSpanData() if span.error and span.parent_id:
                _failed_turns[span.parent_id] = end
            case AgentSpanData():
                failed_turn = _failed_turns.pop(span.span_id, None)
                if not span.error and failed_turn is not None:
                    end.error, end.error_type = failed_turn.error, failed_turn.error_type
                elif span.error and end.error_type in GENERIC_ERROR_TYPES:
                    end.error_type = _step_errors.get(span.trace_id, end.error_type)
            case _:  # the other spans (agent, turn, custom...): their status only
                pass
