#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The tool_call span: at its end, its qualified name, fingerprint and plan, the run's tool path, and
its event."""

from typing import Any, override

from ..conventions import (
    GEN_AI_AGENT_NAME,
    GEN_AI_OPERATION_NAME,
    GEN_AI_TOOL_NAME,
    GEN_AI_TOOL_TYPE,
    MCP_METHOD_NAME,
    PLAN_NUMBER,
    TOOL_ARGS_HASH,
    TOOL_MCP_SERVER,
    TOOL_QUALIFIED_NAME,
    ErrorType,
    McpMethod,
    Operation,
    Provenance,
    ToolType,
)
from ..names import normalize_name
from .events import emit_tool_call
from .handler import SpanHandler, SpanStart
from .state import OpenSpan, RunState, SpanEnd, ToolEnd, clean, qualified_tool_name


class ToolCall(SpanHandler):
    # A failed tool call is reported to the model, which may recover: it counts in run.tool_errors
    # but does not make the run itself fail.
    fails_the_run = False

    @override
    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, Any]:
        return {
            GEN_AI_OPERATION_NAME: Operation.EXECUTE_TOOL,
            GEN_AI_TOOL_NAME: start.tool_name,
            GEN_AI_TOOL_TYPE: ToolType.FUNCTION,
            GEN_AI_AGENT_NAME: start.parent.agent_name if start.parent else None,  # the calling agent
        }

    @override
    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        span.sequence_index = len(state.tool_sequence)
        state.tool_sequence.append(None)
        span.plan_number = len(state.plan_sizes)  # the latest plan when the call starts

    @override
    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        mcp_server = normalize_name(end.mcp_server)
        qualified = qualified_tool_name(normalize_name(span.tool_name, keep_case=True), mcp_server)
        if self.sinks.capture_message_content:
            span.otel.set_attributes(end.content)
        span.args_hash = span.args_hash or end.args_hash
        span.otel.set_attributes(
            clean(
                {
                    TOOL_ARGS_HASH: span.args_hash,
                    TOOL_QUALIFIED_NAME: qualified,
                    TOOL_MCP_SERVER: mcp_server,
                    MCP_METHOD_NAME: McpMethod.TOOLS_CALL if mcp_server else None,
                    PLAN_NUMBER: span.plan_number,
                }
            )
        )
        state.tool_calls += 1
        state.tool_errors += bool(error_type)
        with self.lock:
            state.tool_ends.append(ToolEnd(span.key, span.agent_name, qualified, bool(error_type)))
        if span.sequence_index is not None:
            state.tool_sequence[span.sequence_index] = qualified
        emit_tool_call(self.sinks.logger, span, state, qualified, mcp_server, error_type, now)
