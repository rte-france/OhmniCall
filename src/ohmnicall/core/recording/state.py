#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What the recorder keeps while runs and spans are open, and what adapters tell it when a span ends."""

import uuid
from collections.abc import Iterator
from contextvars import Token
from dataclasses import dataclass, field
from typing import Any, NamedTuple, NewType

from opentelemetry.context import Context
from opentelemetry.logs import Logger
from opentelemetry.trace import Span, SpanContext

from ..analysis.fingerprint import Fingerprint
from ..analysis.request_shape import RequestShape
from ..conventions import GENERIC_ERROR_TYPES, ErrorType, Provenance, RunStatus, SpanName, StepMarkStatus
from .metrics import GenAiMetrics

# A run's key: an SDK trace's id, or the package's own for a run the application marks.
RunKey = NewType("RunKey", str)
# A span's key: the SDK's span id, or the package's own.
SpanKey = NewType("SpanKey", str)


def new_run_key() -> RunKey:
    """The key of a run the package starts itself."""
    return RunKey(uuid.uuid4().hex)


def new_span_key() -> SpanKey:
    """The key of a span the package starts itself."""
    return SpanKey(uuid.uuid4().hex)


# A tool's name as the convention writes it: tool.<name>, or tool.<mcp-server>.<name>.
QualifiedToolName = NewType("QualifiedToolName", str)


def qualified_tool_name(tool: str | None, mcp_server: str | None) -> QualifiedToolName:
    return QualifiedToolName(f"tool.{mcp_server}.{tool}" if mcp_server else f"tool.{tool}")


class CurrentSpan(NamedTuple):
    """Where the application's code is running: its run, the span in progress (the tool call, else the agent's
    span), the tool's name, and the stamp of the moment it became current (the latest one wins)."""

    run_key: RunKey
    span_key: SpanKey | None
    tool_name: str | None
    since: int = 0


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

    error: str | None = None  # the SDK reports the span failed: its message
    error_type: ErrorType | None = None  # the error type for that failure, unless the application set one
    request_model: str | None = None  # llm_call: the model requested
    usage: Usage | None = None  # llm_call; agent_run: the SDK's own total, when it has one
    content: dict[str, str] = field(default_factory=dict)  # llm_call, tool_call: GenAI content attributes
    mcp_server: str | None = None  # tool_call (MCP), mcp_list_tools
    args_hash: Fingerprint | None = None  # tool_call: the fingerprint, unless the application already set one
    handoff_from: str | None = None
    handoff_to: str | None = None
    tools_count: int | None = None  # mcp_list_tools
    guardrail_name: str | None = None
    guardrail_triggered: bool | None = None


@dataclass
class OpenSpan:
    """A span the package has started and not yet ended: its OTel span, and what the package gathers on it until
    its end."""

    key: SpanKey
    otel: Span
    kind: SpanName | str  # the convention's span name, or the adapter's own name for other spans
    start_ns: int
    provenance: Provenance
    end_ns: int | None = None
    agent_name: str | None = None
    tool_name: str | None = None
    sequence_index: int | None = None
    error_type: ErrorType | None = None  # set by tools through annotate()
    args_hash: Fingerprint | None = None  # set by tools through annotate(), copied to the tool call event
    plan_number: int | None = None  # a tool call: its plan (0: none), copied to the tool call event
    step_index: int | None = None  # a tool call that marks a step: the step, idem
    step_mark_status: StepMarkStatus | None = None  # a tool call that marks a step: done or cancelled, idem
    context_token: Token[Context] | None = None  # the span as the current OTel span, while it is open
    context_owner: tuple[int, int | None] | None = None  # where it became current: (thread, asyncio task)
    request_shape: RequestShape | None = None  # llm_call: the request's shape, from the adapter
    requested_model: str | None = None  # llm_call: the model requested, from the adapter


class Prefix(NamedTuple):
    """The fingerprints of a model call's prefix: what an agent's next call may change."""

    instructions: Fingerprint | None
    tools: Fingerprint | None


@dataclass
class ToolEnd:
    span_key: SpanKey
    agent: str | None
    name: QualifiedToolName  # as in session.tool_sequence
    error: bool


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
    correlation: dict[str, Any]
    metadata: dict[str, Any]
    started_from: SpanContext | None = None  # background work: the span its root links to
    root: OpenSpan | None = None
    entry_agent: str | None = None
    final_agent: str | None = None
    spans: int = 0  # OTel spans created for the run
    open_span_keys: set[SpanKey] = field(
        default_factory=set
    )  # the keys of its spans not ended yet: abandoned when it ends
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    turns: int = 0
    handoffs: int = 0
    mcp_list_tools: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    messages_size: int | None = None  # of the previous model call, for the growth (None: unmeasured)
    prefixes: dict[str | None, Prefix] = field(default_factory=dict)  # per agent, its previous model call's
    tool_sequence: list[QualifiedToolName | None] = field(default_factory=list)
    tools_done: list[QualifiedToolName] = field(default_factory=list)  # tool calls ended so far, in order: the path
    error_types: list[ErrorType] = field(default_factory=list)  # the failures of steps that fail a run
    # Its model calls' failures, which do not fail a run (the SDK may retry them): a failed run's precise type where
    # no agent span carries it (the OpenAI SDK alone).
    model_error_types: list[ErrorType] = field(default_factory=list)
    # Its latest SDK run was cut short (the application said so, or the package saw a cancellation): a cancelled run
    # may end like a finished one. Cleared when another SDK run starts in the application's run(): the last decides.
    interrupted: bool = False
    reported_error_type: ErrorType | None = None  # the application reported its failure without raising (run_failed)
    ended_without_exception: bool = False  # its run() ended without an exception: what failed inside was handled
    # Plan reported by the app (record_plan / record_step), kept as reported.
    plan_sizes: list[int] = field(default_factory=list)
    plan_agents: list[str] = field(default_factory=list)  # the agent that created each plan
    plan_hashes: list[Fingerprint | None] = field(default_factory=list)  # each plan's fingerprint, if given
    plan_ns: list[int] = field(default_factory=list)  # when each plan was reported
    marks: list[Mark] = field(default_factory=list)  # in order
    # The tool calls ended so far, for the work of each step; the calls that reported a plan or
    # marked a step are not work. Per plan: where its next step's work starts (tool_ends, time).
    tool_ends: list[ToolEnd] = field(default_factory=list)
    plan_tool_spans: set[SpanKey] = field(default_factory=set)
    step_starts: dict[int, tuple[int, int]] = field(default_factory=dict)
    # The run's question (its language and intent) and last answer; content: on agent_run when on.
    question: str | None = None
    answer: str | None = None
    message_runs: Iterator[int] | None = None  # the runs of its message (its context, api/messages.py), counted


def clean(attributes: dict[str, Any]) -> dict[str, Any]:
    """OTel attributes cannot be None."""
    return {key: value for key, value in attributes.items() if value is not None}


def run_status(state: RunState) -> RunStatus:
    """Failed when the application reports it, or when a failure leaves its run(); else interrupted when its latest SDK
    run was cut short; else ok."""
    if state.reported_error_type is not None or (state.error_types and not state.ended_without_exception):
        return RunStatus.ERROR
    return RunStatus.INTERRUPTED if state.interrupted else RunStatus.OK


def run_error_type(state: RunState) -> ErrorType | None:
    """A failed run's type: the application's (run_failed), else the first precise one of its failures, then of its
    model calls, else its first failure's (a fallback: model_error, tool_error, _OTHER)."""
    if run_status(state) != RunStatus.ERROR:
        return None
    if state.reported_error_type is not None:
        return state.reported_error_type
    noted = [*state.error_types, *state.model_error_types]
    precise = (error_type for error_type in noted if error_type not in GENERIC_ERROR_TYPES)
    return next(precise, state.error_types[0] if state.error_types else None)
