#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""openai-agents TracingProcessor: reports the SDK's traces and spans to the recorder (_core/recording/recorder.py).

The SDK has no OTLP exporter and no standard user / session attribute: this processor replaces its
default one (which would export to the OpenAI platform) and tells the recorder what each SDK span is,
in the convention's terms. The content (question, answers, tool arguments) is only there when the
application's RunConfig keeps trace_include_sensitive_data=True (the SDK's default).

SDK hierarchy (openai-agents 0.24): trace -> task -> agent -> turn -> generation | function | ...

A span fails when the SDK fails it, and only then. The SDK gives the error's text only, which may be the application's
(a tool call it rejects) and is never exported: the type is that of the exception leaving the span.

The application's run() decides which run a span belongs to, never the SDK's trace: a trace may hold several runs
(opened around them, or copied by background work a tool starts), and a run several traces, or one resumed after an
approval, which the SDK does not start again. The SDK reports a span before making it current, in the caller's
context, whose current span is the one it starts in.
"""

import asyncio
import sys
from typing import NamedTuple, override

from agents import UserError
from agents.tracing import Span, SpanError, Trace, TracingProcessor
from agents.tracing.span_data import (
    AgentSpanData,
    FunctionSpanData,
    GenerationSpanData,
    GuardrailSpanData,
    HandoffSpanData,
    MCPListToolsSpanData,
    ResponseSpanData,
    SpanData,
    TaskSpanData,
    TurnSpanData,
)

from .._core.analysis import content
from .._core.conventions import (
    AGENT_HANDOFF_FROM,
    AGENT_HANDOFF_TO,
    GUARDRAIL_NAME,
    GUARDRAIL_TRIGGERED,
    MCP_METHOD_NAME,
    MCP_TOOLS_COUNT,
    TOOL_MCP_SERVER,
    ErrorType,
    McpMethod,
)
from .._core.current_span import current_span
from .._core.errors.classification import classify
from .._core.logger import logger
from .._core.names import normalize_name
from .._core.recording import OpenSpan, Recorder, SpanEnd
from .._core.util.guard import telemetry_guard
from .._core.util.text import to_ascii
from . import spans
from .span_kinds import ERROR_TYPES, KINDS

MAX_TURNS_DATA = "max_turns"  # in the data of the error of an agent stopped at its run's turn limit


type TraceId = str  # the SDK's trace id
type SpanId = str  # the SDK's span id


class SpanInProgress(NamedTuple):
    """An SDK span recorded and not ended yet."""

    trace_id: TraceId
    recorded: OpenSpan


_spans_in_progress: dict[SpanId, SpanInProgress] = {}


def describe_failure(data: SpanData, error: SpanError, end: SpanEnd) -> None:
    """Why the SDK failed the span: its turn limit, which it may handle without raising (the exception in progress is
    then another, which the application is handling); else the exception leaving the span."""
    raised = sys.exception()
    end.error_type = ERROR_TYPES.get(type(data), ErrorType.OTHER)
    if MAX_TURNS_DATA in (error["data"] or {}):
        end.error_type = ErrorType.MAX_TURNS
    elif isinstance(raised, Exception):
        end.exception_class, end.error_type = type(raised), classify(raised, end.error_type)
        if isinstance(data, FunctionSpanData) and isinstance(raised, UserError) and raised.__cause__ is not None:
            end.exception_class = type(raised.__cause__)  # the tool's, which the SDK raises its own from
    elif raised is not None and isinstance(data, GenerationSpanData | ResponseSpanData):
        end.error_type = ErrorType.TIMEOUT  # the SDK fails a cancelled model call at its time limit only


def recorded_in_progress(trace_id: TraceId) -> dict[SpanId, OpenSpan]:
    """The spans of an SDK trace recorded and not ended yet."""
    return {span_id: span.recorded for span_id, span in list(_spans_in_progress.items()) if span.trace_id == trace_id}


def _parent(span: Span[SpanData]) -> OpenSpan | None:
    """The span an SDK span hangs under: its parent in the SDK, unless the application's code is in another run
    (background work started in a tool copies the SDK's current span), or the SDK's parent is not recorded: then the
    current span. None outside run()."""
    current = current_span()
    sdk_parent = _spans_in_progress.get(span.parent_id) if span.parent_id else None
    if sdk_parent is None or (current is not None and current.run is not sdk_parent.recorded.run):
        return current
    return sdk_parent.recorded


class TelemetryProcessor(TracingProcessor):
    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def on_trace_start(self, trace: Trace) -> None:
        pass  # each span finds its run itself

    @override
    def on_trace_end(self, trace: Trace) -> None:
        """The spans of the trace the SDK has not ended are ended abandoned, but those it ends later: the tool calls
        of a cancelled run, which it cancels without waiting for them, and the spans of another run still going on in
        the trace (background work started in a tool)."""
        if isinstance(sys.exception(), asyncio.CancelledError):
            return
        current = current_span()
        never_ended = {
            span_id: recorded
            for span_id, recorded in recorded_in_progress(trace.trace_id).items()
            if recorded.run.ended or (current is not None and recorded.run is current.run)
        }
        for span_id in never_ended:
            _spans_in_progress.pop(span_id, None)
        self._recorder.end_trace(never_ended.values())

    @override
    def on_span_start(self, span: Span[SpanData]) -> None:
        with telemetry_guard("openai-agents span start"):
            self._start(span)

    @override
    def on_span_end(self, span: Span[SpanData]) -> None:
        in_progress = _spans_in_progress.pop(span.span_id, None)
        if in_progress is None:
            return
        # A telemetry bug while describing the span leaves it described as far as it got, never open.
        end = SpanEnd()
        with telemetry_guard("openai-agents span description"):
            if span.error:
                describe_failure(span.span_data, span.error, end)
            self._describe(span, end)
        self._recorder.end_span(in_progress.recorded, end)

    @override
    def shutdown(self) -> None:
        self._recorder.shutdown()

    @override
    def force_flush(self) -> None:
        pass

    def _start(self, span: Span[SpanData]) -> None:
        data, parent = span.span_data, _parent(span)
        if parent is None:  # the developer forgot run(): reported once per run of the SDK
            if span.parent_id is None or isinstance(data, TaskSpanData):
                logger.issue(
                    "an openai-agents run outside run(), not recorded: put ohmnicall.openai_agents.run() around the "
                    "code that runs it"
                )
            return
        recorded = self._recorder.start_span(
            parent,
            KINDS.get(type(data), f"custom.{getattr(data, 'name', data.type)}"),
            agent_name=data.name if isinstance(data, AgentSpanData) else getattr(data, "agent_name", None),
            turn_index=data.turn if isinstance(data, TurnSpanData) else None,
            tool_name=data.name if isinstance(data, FunctionSpanData) else None,
            is_sdk_span=True,
            ended_by_adapter=True,
        )
        if recorded is not None:
            _spans_in_progress[span.span_id] = SpanInProgress(span.trace_id, recorded)

    def _describe(self, span: Span[SpanData], end: SpanEnd) -> None:
        """What the SDK's span tells, in the convention's terms."""
        data = span.span_data
        match data:
            case GenerationSpanData() | ResponseSpanData():
                end.request_model = getattr(data, "model", None)  # a Responses span names none: the adapter hands it
                end.usage = spans.usage(data.usage)
                end.content = spans.llm_content(data)
            case FunctionSpanData():
                end.mcp_server = data.mcp_data.get("server") if data.mcp_data else None
                end.content = content.tool_call(data.input, data.output)
                end.args_hash = spans.args_hash(data.name, end.mcp_server, data.input)
            case HandoffSpanData():
                end.attributes = {
                    AGENT_HANDOFF_FROM: to_ascii(data.from_agent),
                    AGENT_HANDOFF_TO: to_ascii(data.to_agent),
                }
            case MCPListToolsSpanData():
                end.attributes = {
                    TOOL_MCP_SERVER: normalize_name(data.server),
                    MCP_METHOD_NAME: McpMethod.TOOLS_LIST,
                    MCP_TOOLS_COUNT: len(data.result) if data.result is not None else None,
                }
            case GuardrailSpanData():
                end.attributes = {GUARDRAIL_NAME: data.name, GUARDRAIL_TRIGGERED: data.triggered}
            case TaskSpanData():
                end.usage = spans.usage(getattr(data, "usage", None))  # the SDK's total for the run
            case _:  # the other spans (agent, turn, custom...): their status only
                pass
