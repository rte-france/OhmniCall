#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What the recorder keeps while runs and spans are open, and what adapters tell it when a span ends."""

from collections import Counter
from collections.abc import Mapping
from contextvars import Token
from dataclasses import dataclass, field
from typing import NamedTuple, NewType

from opentelemetry.context import Context
from opentelemetry.logs import Logger
from opentelemetry.trace import Span, SpanContext
from opentelemetry.util.types import AttributeValue

from ..analysis.fingerprint import Fingerprint
from ..conventions import ErrorType, Provenance, SpanName, StepMarkStatus
from ..names import normalize_name
from .metrics import GenAiMetrics

# A tool's name as the convention writes it: tool.<name>, or tool.<mcp-server>.<name>.
QualifiedToolName = NewType("QualifiedToolName", str)


@dataclass
class Sinks:
    """Where the recorder writes besides the spans: the summary events, the metrics, and its settings."""

    logger: Logger
    metrics: GenAiMetrics
    capture_message_content: bool  # the conversation content in the spans, GenAI names


@dataclass
class Usage:
    """Tokens of one model call, or of a whole run, as the provider reports them."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int | None = None  # None: not reported
    reasoning_tokens: int | None = None


@dataclass
class SpanEnd:
    """What an adapter knows when a span ends; only the fields of the span's kind are read."""

    error_type: ErrorType | None = None  # the span failed, with this type unless the application reports another
    exception_class: type[BaseException] | None = None  # the class of the exception that failed it, when known
    error: str | None = None  # otherwise, the package's own words for the failure, never an SDK's
    request_model: str | None = None  # llm_call: the model requested, when the SDK names it at the call's end
    usage: Usage | None = None  # llm_call; agent_run: the SDK's own total, when it has one
    content: dict[str, str] = field(default_factory=dict)  # llm_call, tool_call: GenAI content attributes
    mcp_server: str | None = None  # tool_call (MCP)
    args_hash: Fingerprint | None = None  # tool_call: the fingerprint, unless the application already set one
    # handoff, mcp_list_tools, guardrail: the convention's attributes, written as they are.
    attributes: dict[str, AttributeValue] = field(default_factory=dict)


class RaisedError(NamedTuple):
    """What the function of a tool call raised: its error type and its class."""

    error_type: ErrorType
    exception_class: type[BaseException]


@dataclass(eq=False)
class OpenSpan:
    """A span the package has started: its OTel span, and what the package gathers on it until its end. Whoever starts
    it keeps it, and hands it back to the recorder to end it."""

    run: "RunState"
    otel: Span
    kind: SpanName | str  # the convention's span name, or the adapter's own name for other spans
    start_ns: int
    provenance: Provenance
    is_sdk_span: bool = False  # an agent SDK's: its adapter reports the tool and model calls in it
    ended_by_adapter: bool = False  # left open, ended with its SDK's trace rather than with its run
    agent_name: str | None = None
    tool_name: str | None = None
    sequence_index: int | None = None
    reported_error_type: ErrorType | None = None  # a tool call the application reports failed (tool_failed)
    raised_error: RaisedError | None = None  # a tool call, for an SDK that fails it without giving its exception
    exception_type: str | None = None  # a failed span, once ended: its exception's class, copied to its event
    mcp_server: str | None = None  # a tool call, once ended: its MCP server's normalized name, copied to its event
    args_hash: Fingerprint | None = None  # a tool call: its fingerprint, copied to its event
    result_size: int | None = None  # a tool call, once ended: its result's characters, copied to its event
    plan_number: int | None = None  # a tool call: its plan (0: none), copied to the tool call event
    step_index: int | None = None  # a tool call that marks a step: the step, idem
    step_mark_status: StepMarkStatus | None = None  # a tool call that marks a step: done or cancelled, idem
    is_plan_report: bool = False  # a plan was reported or a step marked on it: not the work of a step
    context_token: Token[Context] | None = None  # the span as the current OTel span, while it is open
    context_owner: tuple[int, int | None] | None = None  # where it became current: (thread, asyncio task)
    # A model call: the model requested and the request's shape, written at its start, copied to its event.
    request_attributes: dict[str, AttributeValue] = field(default_factory=dict)

    @property
    def qualified_tool_name(self) -> QualifiedToolName:
        """A tool call's name as the convention writes it, its MCP server's included once known."""
        tool = normalize_name(self.tool_name, keep_case=True)
        return QualifiedToolName(f"tool.{self.mcp_server}.{tool}" if self.mcp_server else f"tool.{tool}")


class Prefix(NamedTuple):
    """The fingerprints of a model call's prefix: what an agent's next call may change."""

    instructions: Fingerprint | None
    tools: Fingerprint | None


@dataclass
class ToolEnd:
    agent: str | None
    name: QualifiedToolName  # as in session.tool_sequence
    error: bool


class Plan(NamedTuple):
    """A plan the application reported."""

    steps: int
    agent_name: str  # the agent that created it
    fingerprint: Fingerprint
    reported_ns: int


class WorkStart(NamedTuple):
    """Where the work of a plan's next step starts: after the plan, or after its previous step."""

    tool_rank: int  # in RunState.tool_ends
    time_ns: int


@dataclass
class Mark:
    plan: int
    step: int
    status: StepMarkStatus
    tools: list[QualifiedToolName]  # the step's tool calls, in order
    errors: list[QualifiedToolName]  # those that failed
    duration_s: float


@dataclass
class RunState:
    correlation: dict[str, AttributeValue]
    metadata: dict[str, AttributeValue]
    started_from: SpanContext | None = None  # background work: the span its root links to
    ended: bool = False
    root: OpenSpan | None = None
    entry_agent: str | None = None
    final_agent: str | None = None
    spans: int = 0  # OTel spans created for the run
    ended_spans: Counter[str] = field(default_factory=Counter)  # its spans ended so far, by kind
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    messages_size: int | None = None  # of the previous model call, for the growth (None: unmeasured)
    prefixes: dict[str | None, Prefix] = field(default_factory=dict)  # per agent, its previous model call's
    tool_sequence: list[QualifiedToolName | None] = field(default_factory=list)
    tools_done: list[QualifiedToolName] = field(default_factory=list)  # tool calls ended so far, in order: the path
    # Its latest SDK run was cut short (the application said so, or the package saw a cancellation): a cancelled run
    # may end like a finished one. Cleared when another SDK run starts in the application's run(): the last decides.
    interrupted: bool = False
    reported_error_type: ErrorType | None = None  # the application reported its failure without raising (run_failed)
    # The plans and steps reported by the app (record_plan / record_step), in order, kept as reported.
    plans: list[Plan] = field(default_factory=list)
    marks: list[Mark] = field(default_factory=list)
    # The tool calls ended so far, for the work of each step: without those that reported a plan or
    # marked a step.
    tool_ends: list[ToolEnd] = field(default_factory=list)
    work_starts: dict[int, WorkStart] = field(default_factory=dict)  # by plan number, reported or not (0: no plan)
    # The run's question (its language and intent) and last answer; content: on agent_run when on.
    question: str | None = None
    answer: str | None = None


def clean(attributes: Mapping[str, AttributeValue]) -> dict[str, AttributeValue]:
    """OTel attributes cannot be None."""
    return {key: value for key, value in attributes.items() if value is not None}
