#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The attributes of each span, as the tables of docs/convention.md give them: one line per attribute, with its values
and when it is required. conformity.py checks a trace against them.

The messages' content is left out: it is there only when captured, and the collector may delete it.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, NamedTuple

from pydantic import Field, StrictBool, StrictInt, TypeAdapter
from typing_extensions import TypeForm

from .conventions import (
    AGENT_HANDOFF_FROM,
    AGENT_HANDOFF_INDEX,
    AGENT_HANDOFF_TO,
    AGENT_TURN_INDEX,
    ERROR_TYPE,
    EXCEPTION_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_CONVERSATION_ID,
    GEN_AI_OPERATION_NAME,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_TOOL_NAME,
    GEN_AI_TOOL_TYPE,
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
    GUARDRAIL_NAME,
    GUARDRAIL_TRIGGERED,
    LLM_REQUEST_INSTRUCTIONS_HASH,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_GROWTH,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_PREFIX_CHANGED,
    LLM_REQUEST_TOOLS_HASH,
    LLM_REQUEST_TOOLS_SIZE,
    MCP_METHOD_NAME,
    MCP_TOOLS_COUNT,
    MESSAGE_CONTENT_CAPTURED,
    PLAN_ANOMALIES,
    PLAN_COUNT,
    PLAN_HASH,
    PLAN_MARKS,
    PLAN_NUMBER,
    PLAN_PLANNER,
    PLAN_PLANS,
    PLAN_STATUS,
    PLAN_STEP_INDEX,
    PLAN_STEP_MARK_STATUS,
    PLAN_STEPS,
    PLAN_TRAILING_TOOLS,
    REQUEST_COMPLEXITY,
    REQUEST_INTENT,
    REQUEST_LANGUAGE,
    RUN_STATUS,
    SESSION_ID,
    SESSION_TOOL_SEQUENCE,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_MCP_SERVER,
    TOOL_QUALIFIED_NAME,
    TOOL_RESULT_SIZE,
    TRACE_ORIGIN,
    TRACE_PROVENANCE,
    USER_ID,
    Complexity,
    ErrorType,
    Intent,
    Language,
    McpMethod,
    Operation,
    Origin,
    PlanAnomaly,
    PlanStatus,
    PrefixChange,
    Provenance,
    RunStatus,
    SpanName,
    StepMarkStatus,
    ToolType,
)


class RecordedSpan(NamedTuple):
    """A span of the package, as a backend or a test gives it back."""

    name: str
    span_id: str
    parent_id: str | None
    end_ns: int
    is_failed: bool  # its OpenTelemetry status is an error
    attributes: Mapping[str, object]


@dataclass(frozen=True)
class Trace:
    """The package's spans of one trace, and what they tell together."""

    spans: Sequence[RecordedSpan]

    @cached_property
    def run_end(self) -> float:
        """When the trace's run ended, the last one if it has several; infinity when its root is not there."""
        return max((span.end_ns for span in self.spans if on_root(span, self)), default=math.inf)

    @cached_property
    def agent_callers(self) -> set[str | None]:
        """The spans that run a sub-agent."""
        return {span.parent_id for span in self.spans if span.attributes.get(TRACE_PROVENANCE) == Provenance.SUBAGENT}


# --- When an attribute is required -------------------------------------------------------------

type Condition = Callable[[RecordedSpan, Trace], bool]


def always(span: RecordedSpan, trace: Trace) -> bool:
    return True


def optional(span: RecordedSpan, trace: Trace) -> bool:
    """Never: it is there in a case the trace does not tell, which docs/convention.md gives."""
    return False


def unless_background(span: RecordedSpan, trace: Trace) -> bool:
    return span.attributes.get(TRACE_ORIGIN) != Origin.BACKGROUND


def with_session(span: RecordedSpan, trace: Trace) -> bool:
    return SESSION_ID in span.attributes


def if_failed(span: RecordedSpan, trace: Trace) -> bool:
    return span.is_failed


def on_root(span: RecordedSpan, trace: Trace) -> bool:
    return span.attributes.get(TRACE_PROVENANCE) == Provenance.ROOT


def unless_cut_short(span: RecordedSpan, trace: Trace) -> bool:
    """A call cut short ends after its run."""
    return span.end_ns < trace.run_end


def unless_it_runs_an_agent(span: RecordedSpan, trace: Trace) -> bool:
    return span.span_id not in trace.agent_callers


# --- The values an attribute may take ----------------------------------------------------------

UserPseudonym = Annotated[str, Field(pattern="^u_[0-9a-f]{16}$")]
SessionPseudonym = Annotated[str, Field(pattern="^s_[0-9a-f]{16}$")]
FingerprintValue = Annotated[str, Field(pattern="^[0-9a-f]{16}$")]
QualifiedName = Annotated[str, Field(pattern="^tool[.]")]


@dataclass(frozen=True)
class Attribute:
    """An attribute of a span: a line of the convention's tables."""

    name: str
    values: TypeForm[object]  # their type: a StrEnum or a Literal gives the only ones allowed
    required: Condition

    @cached_property
    def validator(self) -> TypeAdapter[object]:
        return TypeAdapter(self.values)


# --- The tables --------------------------------------------------------------------------------

EVERY_SPAN = [
    Attribute(USER_ID, UserPseudonym, unless_background),
    Attribute(SESSION_ID, SessionPseudonym, unless_background),
    Attribute(TRACE_ORIGIN, Origin, always),
    Attribute(MESSAGE_CONTENT_CAPTURED, StrictBool, always),
    Attribute(ERROR_TYPE, ErrorType, if_failed),
    Attribute(EXCEPTION_TYPE, str, optional),
]

# Besides those of every span. An adapter's own spans (custom.*) have no others.
SPAN_ATTRIBUTES: dict[str, list[Attribute]] = {
    SpanName.AGENT_RUN: [
        Attribute(TRACE_PROVENANCE, Provenance, always),
        Attribute(GEN_AI_OPERATION_NAME, Literal[Operation.INVOKE_WORKFLOW], always),
        Attribute(GEN_AI_CONVERSATION_ID, SessionPseudonym, with_session),
        Attribute(SESSION_TURN_INDEX, StrictInt, unless_background),
        Attribute(RUN_STATUS, RunStatus, on_root),
        Attribute(GEN_AI_AGENT_NAME, str, on_root),
        Attribute(GEN_AI_USAGE_INPUT_TOKENS, StrictInt, on_root),
        Attribute(GEN_AI_USAGE_OUTPUT_TOKENS, StrictInt, on_root),
        Attribute(GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, StrictInt, on_root),
        Attribute(GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS, StrictInt, on_root),
        Attribute(REQUEST_COMPLEXITY, Complexity, on_root),
        Attribute(REQUEST_LANGUAGE, Language, optional),
        Attribute(REQUEST_INTENT, Intent, optional),
        Attribute(SESSION_TOOL_SEQUENCE, list[QualifiedName], optional),
        Attribute(PLAN_COUNT, StrictInt, optional),
        Attribute(PLAN_PLANNER, str, optional),
        Attribute(PLAN_STATUS, PlanStatus, optional),
        Attribute(PLAN_ANOMALIES, list[PlanAnomaly], optional),
        Attribute(PLAN_TRAILING_TOOLS, StrictInt, optional),
        Attribute(PLAN_PLANS, list, optional),
        Attribute(PLAN_MARKS, list, optional),
    ],
    SpanName.AGENT: [
        Attribute(GEN_AI_OPERATION_NAME, Literal[Operation.INVOKE_AGENT], always),
        Attribute(GEN_AI_AGENT_NAME, str, always),
        Attribute(TRACE_PROVENANCE, Literal[Provenance.MAIN, Provenance.SUBAGENT], always),
    ],
    SpanName.AGENT_TURN: [
        Attribute(GEN_AI_AGENT_NAME, str, always),
        Attribute(AGENT_TURN_INDEX, StrictInt, always),
    ],
    SpanName.LLM_CALL: [
        Attribute(GEN_AI_OPERATION_NAME, Literal[Operation.CHAT], always),
        Attribute(GEN_AI_REQUEST_MODEL, str, optional),
        Attribute(GEN_AI_USAGE_INPUT_TOKENS, StrictInt, unless_cut_short),
        Attribute(GEN_AI_USAGE_OUTPUT_TOKENS, StrictInt, unless_cut_short),
        Attribute(GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, StrictInt, unless_cut_short),
        Attribute(GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS, StrictInt, optional),
        Attribute(GEN_AI_USAGE_REASONING_OUTPUT_TOKENS, StrictInt, optional),
        Attribute(LLM_REQUEST_INSTRUCTIONS_SIZE, StrictInt, always),
        Attribute(LLM_REQUEST_TOOLS_SIZE, StrictInt, always),
        Attribute(LLM_REQUEST_MESSAGES_SIZE, StrictInt, always),
        Attribute(LLM_REQUEST_INSTRUCTIONS_HASH, FingerprintValue, optional),
        Attribute(LLM_REQUEST_TOOLS_HASH, FingerprintValue, optional),
        Attribute(LLM_REQUEST_MESSAGES_GROWTH, StrictInt, optional),
        Attribute(LLM_REQUEST_PREFIX_CHANGED, PrefixChange, optional),
    ],
    SpanName.TOOL_CALL: [
        Attribute(GEN_AI_OPERATION_NAME, Literal[Operation.EXECUTE_TOOL], always),
        Attribute(GEN_AI_TOOL_TYPE, ToolType, always),
        Attribute(GEN_AI_TOOL_NAME, str, always),
        Attribute(TOOL_QUALIFIED_NAME, QualifiedName, always),
        Attribute(GEN_AI_AGENT_NAME, str, always),
        Attribute(TOOL_ARGS_HASH, FingerprintValue, unless_it_runs_an_agent),
        Attribute(TOOL_RESULT_SIZE, StrictInt, optional),
        Attribute(TOOL_MCP_SERVER, str, optional),
        Attribute(MCP_METHOD_NAME, Literal[McpMethod.TOOLS_CALL], optional),
        Attribute(PLAN_NUMBER, StrictInt, always),
        Attribute(PLAN_STEP_INDEX, StrictInt, optional),
        Attribute(PLAN_STEP_MARK_STATUS, StepMarkStatus, optional),
        Attribute(PLAN_STEPS, StrictInt, optional),
        Attribute(PLAN_HASH, FingerprintValue, optional),
    ],
    SpanName.HANDOFF: [
        Attribute(AGENT_HANDOFF_FROM, str, always),
        Attribute(AGENT_HANDOFF_TO, str, always),
        Attribute(AGENT_HANDOFF_INDEX, StrictInt, always),
        Attribute(PLAN_NUMBER, StrictInt, optional),
        Attribute(PLAN_STEPS, StrictInt, optional),
        Attribute(PLAN_HASH, FingerprintValue, optional),
    ],
    SpanName.MCP_LIST_TOOLS: [
        Attribute(TOOL_MCP_SERVER, str, always),
        Attribute(MCP_METHOD_NAME, Literal[McpMethod.TOOLS_LIST], always),
        Attribute(MCP_TOOLS_COUNT, StrictInt, optional),
    ],
    SpanName.GUARDRAIL: [
        Attribute(GUARDRAIL_NAME, str, always),
        Attribute(GUARDRAIL_TRIGGERED, StrictBool, always),
    ],
}
