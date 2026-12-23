#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The summary events: one OTLP log record per run, model call and tool call, never sampled, no content."""

from collections.abc import Mapping
from datetime import datetime
from zoneinfo import ZoneInfo

from opentelemetry.logs import Logger, SeverityNumber
from opentelemetry.trace import Span, set_span_in_context
from opentelemetry.util.types import AttributeValue

from ..conventions import (
    ERROR_TYPE,
    EXCEPTION_TYPE,
    GEN_AI_AGENT_NAME,
    PLAN_NUMBER,
    PLAN_STEP_INDEX,
    PLAN_STEP_MARK_STATUS,
    RUN_ENDED_AT_S,
    RUN_FINAL_AGENT,
    RUN_HANDOFFS,
    RUN_HOUR_LOCAL,
    RUN_LLM_CALL_INDEX,
    RUN_LLM_CALLS,
    RUN_MCP_LIST_TOOLS,
    RUN_METADATA_KEYS,
    RUN_SPANS,
    RUN_STARTED_AT_S,
    RUN_TOOL_CALLS,
    RUN_TOOL_ERRORS,
    RUN_TOOL_INDEX,
    RUN_TURNS,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_CHAIN,
    TOOL_CHAIN_MAX,
    TOOL_DURATION_S,
    TOOL_MCP_SERVER,
    TOOL_QUALIFIED_NAME,
    TOOL_RESULT_SIZE,
    ErrorType,
    EventName,
    SpanName,
)
from .state import OpenSpan, RunState, clean

ACTIVITY_TIMEZONE = ZoneInfo("Europe/Paris")


def emit(logger: Logger, name: EventName, timestamp: int, span: Span, attributes: Mapping[str, AttributeValue]) -> None:
    logger.emit(
        timestamp=timestamp,
        context=set_span_in_context(span),
        severity_number=SeverityNumber.INFO,
        severity_text="INFO",
        body=name.value,
        attributes=attributes,
        event_name=name.value,
    )


def emit_llm_call(
    logger: Logger,
    span: OpenSpan,
    state: RunState,
    usage: Mapping[str, AttributeValue],
    error_type: ErrorType | None,
    now: int,
) -> None:
    """One llm_call.summary log record per model call: where the input tokens go, per agent and
    model (the request's shape), and how much the messages grew since the previous call."""
    attributes = clean(
        {
            **state.correlation,
            SESSION_TURN_INDEX: state.metadata.get(SESSION_TURN_INDEX),
            GEN_AI_AGENT_NAME: span.agent_name,
            RUN_LLM_CALL_INDEX: state.ended_spans[SpanName.LLM_CALL],
            **usage,
            ERROR_TYPE: error_type,
            EXCEPTION_TYPE: span.exception_type,
        }
    )
    emit(logger, EventName.LLM_CALL_SUMMARY, now, span.otel, attributes)


def emit_tool_call(
    logger: Logger,
    span: OpenSpan,
    state: RunState,
    error_type: ErrorType | None,
    now: int,
) -> None:
    """One tool_call.summary log record per tool call: the event log of tool paths, within the
    message (run) only."""
    state.tools_done.append(span.qualified_tool_name)
    attributes = clean(
        {
            **state.correlation,
            SESSION_TURN_INDEX: state.metadata.get(SESSION_TURN_INDEX),
            GEN_AI_AGENT_NAME: span.agent_name,
            TOOL_QUALIFIED_NAME: span.qualified_tool_name,
            TOOL_MCP_SERVER: span.mcp_server,
            TOOL_ARGS_HASH: span.args_hash,
            TOOL_RESULT_SIZE: span.result_size,
            TOOL_DURATION_S: round((now - span.start_ns) / 1e9, 6),
            RUN_TOOL_INDEX: state.ended_spans[SpanName.TOOL_CALL],
            PLAN_NUMBER: span.plan_number,
            PLAN_STEP_INDEX: span.step_index,
            PLAN_STEP_MARK_STATUS: span.step_mark_status,
            TOOL_CHAIN: state.tools_done[-TOOL_CHAIN_MAX:],
            ERROR_TYPE: error_type,
            EXCEPTION_TYPE: span.exception_type,
        }
    )
    emit(logger, EventName.TOOL_CALL_SUMMARY, now, span.otel, attributes)


def emit_agent_run(
    logger: Logger, root: OpenSpan, state: RunState, totals: Mapping[str, AttributeValue], now: int
) -> None:
    """One agent_run.summary log record per run: the source of exact counts. `totals`: what its root span gets too."""
    ended = state.ended_spans
    attributes = clean(
        {
            **state.correlation,
            **{k: state.metadata.get(k) for k in RUN_METADATA_KEYS},
            **totals,
            RUN_FINAL_AGENT: state.final_agent,
            # Unix timestamps: session duration = last end - first start, computable in LogQL.
            RUN_STARTED_AT_S: round(root.start_ns / 1e9, 3),
            RUN_ENDED_AT_S: round(now / 1e9, 3),
            # LogQL cannot group by hour of day: precompute it for the "activity hours" panel.
            RUN_HOUR_LOCAL: datetime.fromtimestamp(now / 1e9, ACTIVITY_TIMEZONE).hour,
            RUN_SPANS: state.spans,
            RUN_LLM_CALLS: ended[SpanName.LLM_CALL],
            RUN_TOOL_CALLS: ended[SpanName.TOOL_CALL],
            RUN_TOOL_ERRORS: state.tool_errors,
            RUN_TURNS: ended[SpanName.AGENT_TURN],
            RUN_HANDOFFS: ended[SpanName.HANDOFF],
            RUN_MCP_LIST_TOOLS: ended[SpanName.MCP_LIST_TOOLS],
        }
    )
    emit(logger, EventName.AGENT_RUN_SUMMARY, now, root.otel, attributes)
