#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""openai-agents' span kinds, by their span data class (openai-agents 0.24): the convention's span name, and the error
type of a failed span when nothing classifies the failure."""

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

from .._core.conventions import ErrorType, SpanName

# The SDK's span kinds, by their span data class; any other kind is a custom span.
KINDS: dict[type[SpanData], SpanName] = {
    TaskSpanData: SpanName.AGENT_RUN,
    AgentSpanData: SpanName.AGENT,
    TurnSpanData: SpanName.AGENT_TURN,
    GenerationSpanData: SpanName.LLM_CALL,
    ResponseSpanData: SpanName.LLM_CALL,
    FunctionSpanData: SpanName.TOOL_CALL,
    HandoffSpanData: SpanName.HANDOFF,
    MCPListToolsSpanData: SpanName.MCP_LIST_TOOLS,
    GuardrailSpanData: SpanName.GUARDRAIL,
}
# The error type of a failed span, when nothing classifies the failure (else _OTHER).
ERROR_TYPES: dict[type[SpanData], ErrorType] = {
    GenerationSpanData: ErrorType.MODEL,
    ResponseSpanData: ErrorType.MODEL,
    FunctionSpanData: ErrorType.TOOL,
}
