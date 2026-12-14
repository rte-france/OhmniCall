#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The summary events: one OTLP log record per run, model call and tool call, never sampled, no content."""

import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from opentelemetry.logs import Logger, SeverityNumber
from opentelemetry.trace import Span, set_span_in_context

from ..analysis.classification import complexity
from ..conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    PLAN_NUMBER,
    PLAN_STEP_INDEX,
    PLAN_STEP_MARK_STATUS,
    REQUEST_COMPLEXITY,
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
    RUN_STATUS,
    RUN_TOOL_CALLS,
    RUN_TOOL_ERRORS,
    RUN_TOOL_INDEX,
    RUN_TURNS,
    SESSION_TOOL_SEQUENCE,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_CHAIN,
    TOOL_CHAIN_MAX,
    TOOL_MCP_SERVER,
    TOOL_QUALIFIED_NAME,
    EventName,
)
from .plans import plan_attributes
from .state import OpenSpan, QualifiedToolName, RunState, clean, run_error_type, run_status

ACTIVITY_TIMEZONE = ZoneInfo("Europe/Paris")


def emit(logger: Logger, name: EventName, timestamp: int, span: Span, attributes: dict[str, Any]) -> None:
    logger.emit(
        timestamp=timestamp,
        context=set_span_in_context(span),
        severity_number=SeverityNumber.INFO,
        severity_text="INFO",
        body=name.value,
        attributes=attributes,
        event_name=name.value,
    )


def emit_llm_call(logger: Logger, span: OpenSpan, state: RunState, usage: dict[str, Any], error_type, now: int) -> None:
    """One llm_call.summary log record per model call: where the input tokens go, per agent and
    model (the request's shape), and how much the messages grew since the previous call."""
    attributes = clean(
        {
            **state.correlation,
            SESSION_TURN_INDEX: state.metadata.get(SESSION_TURN_INDEX),
            GEN_AI_AGENT_NAME: span.agent_name,
            RUN_LLM_CALL_INDEX: state.llm_calls,
            **usage,
            ERROR_TYPE: error_type,
        }
    )
    emit(logger, EventName.LLM_CALL_SUMMARY, now, span.otel, attributes)


def emit_tool_call(
    logger: Logger, span: OpenSpan, state: RunState, qualified: QualifiedToolName, mcp_server, error_type, now: int
) -> None:
    """One tool_call.summary log record per tool call: the event log of tool paths, within the
    message (run) only."""
    previous = state.tools_done
    chain = (previous + [qualified])[-TOOL_CHAIN_MAX:]
    state.tools_done = previous + [qualified]
    attributes = clean(
        {
            **state.correlation,
            SESSION_TURN_INDEX: state.metadata.get(SESSION_TURN_INDEX),
            GEN_AI_AGENT_NAME: span.agent_name,
            TOOL_QUALIFIED_NAME: qualified,
            TOOL_MCP_SERVER: mcp_server,
            TOOL_ARGS_HASH: span.args_hash,
            RUN_TOOL_INDEX: state.tool_calls,
            PLAN_NUMBER: span.plan_number,
            PLAN_STEP_INDEX: span.step_index,
            PLAN_STEP_MARK_STATUS: span.step_mark_status,
            TOOL_CHAIN: chain,
            ERROR_TYPE: error_type,
        }
    )
    emit(logger, EventName.TOOL_CALL_SUMMARY, now, span.otel, attributes)


def emit_summary(logger: Logger, state: RunState) -> None:
    """One agent_run.summary log record per run: the source of exact counts."""
    root = state.root
    assert root is not None
    end_ns = root.end_ns or time.time_ns()
    sequence = [name for name in state.tool_sequence if name]
    attributes = clean(
        {
            **state.correlation,
            **{k: state.metadata.get(k) for k in RUN_METADATA_KEYS},
            GEN_AI_AGENT_NAME: state.entry_agent,
            RUN_FINAL_AGENT: state.final_agent,
            RUN_STATUS: run_status(state),
            # Unix timestamps: session duration = last end - first start, computable in LogQL.
            RUN_STARTED_AT_S: round(root.start_ns / 1e9, 3),
            RUN_ENDED_AT_S: round(end_ns / 1e9, 3),
            # LogQL cannot group by hour of day: precompute it for the "activity hours" panel.
            RUN_HOUR_LOCAL: datetime.fromtimestamp(end_ns / 1e9, ACTIVITY_TIMEZONE).hour,
            RUN_SPANS: state.spans,
            RUN_LLM_CALLS: state.llm_calls,
            RUN_TOOL_CALLS: state.tool_calls,
            RUN_TOOL_ERRORS: state.tool_errors,
            RUN_TURNS: state.turns,
            RUN_HANDOFFS: state.handoffs,
            RUN_MCP_LIST_TOOLS: state.mcp_list_tools,
            GEN_AI_USAGE_INPUT_TOKENS: state.input_tokens,
            GEN_AI_USAGE_OUTPUT_TOKENS: state.output_tokens,
            GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: state.cached_tokens,
            GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS: state.cache_creation_tokens,
            SESSION_TOOL_SEQUENCE: sequence,  # [] without any tool
            REQUEST_COMPLEXITY: complexity(state.tool_calls, state.handoffs),
            ERROR_TYPE: run_error_type(state),
            **plan_attributes(state),
        }
    )
    emit(logger, EventName.AGENT_RUN_SUMMARY, end_ns, root.otel, attributes)
