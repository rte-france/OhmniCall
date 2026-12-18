#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The agent_run span, the run's root: at its end, the run's totals, status, classification, plan and
content, and its summary event. A run inside the run (an agent used as a tool) is a sub-agent's work under the same
root."""

from typing import override

from opentelemetry import context as otel_context
from opentelemetry.trace import Status, StatusCode, set_span_in_context
from opentelemetry.util.types import AttributeValue

from ..analysis.classification import complexity
from ..conventions import (
    ERROR_TYPE,
    EXCEPTION_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_CONVERSATION_ID,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    REQUEST_COMPLEXITY,
    REQUEST_INTENT,
    REQUEST_LANGUAGE,
    RUN_METADATA_KEYS,
    RUN_STATUS,
    SESSION_ID,
    SESSION_TOOL_SEQUENCE,
    TRACE_PROVENANCE,
    ErrorType,
    Operation,
    Provenance,
    RunStatus,
    SpanName,
)
from ..util.guard import telemetry_guard
from .agent import enter_agent
from .events import emit_agent_run
from .handler import SpanHandler, SpanStart
from .plans import plan_attributes
from .state import OpenSpan, RunState, SpanEnd, clean


def run_status(state: RunState, error_type: ErrorType | None) -> RunStatus:
    """An ended run's status: failed when it has an error type; else interrupted when a cancellation left its run(), or
    its latest SDK run was cut short; else ok."""
    if error_type is not None:
        return RunStatus.ERROR
    return RunStatus.INTERRUPTED if state.interrupted else RunStatus.OK


class AgentRun(SpanHandler):
    @override
    def provenance(self, start: SpanStart, state: RunState) -> Provenance:
        if state.root is not None:
            if start.parent is state.root and state.root.agent_name is None:
                return Provenance.MAIN  # a library's run in the application's run() around it: an attempt, a step
            return Provenance.SUBAGENT  # an agent used as a tool runs its own run inside ours
        return Provenance.ROOT

    @override
    def parent_context(self, start: SpanStart, state: RunState) -> otel_context.Context:
        if start.parent is not None:
            return set_span_in_context(start.parent.otel)
        # The run root hangs under whatever OTel span is current for the caller,
        # typically the FastAPI server span of the request.
        return otel_context.get_current()

    @override
    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, AttributeValue]:
        return {
            GEN_AI_OPERATION_NAME: Operation.INVOKE_WORKFLOW,
            GEN_AI_CONVERSATION_ID: state.correlation.get(SESSION_ID),
            TRACE_PROVENANCE: provenance,
            **{key: state.metadata.get(key) for key in RUN_METADATA_KEYS},
        }

    @override
    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        if state.root is not None:  # a run inside the run
            if span.provenance == Provenance.MAIN:  # another attempt or step of the application's run: the last decides
                state.interrupted = False
            return
        state.root = span
        if start.agent_name:  # ohmnicall.openai.run(name): its name is its agent
            enter_agent(span, state, start.agent_name)

    @override
    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        if span is not state.root:  # a run inside the run: the root sums it up
            return
        error_type = state.reported_error_type or error_type
        # The SDK's own total for the run, when it has one, is authoritative.
        if end.usage is not None:
            state.input_tokens = end.usage.input_tokens
            state.output_tokens = end.usage.output_tokens
            state.cached_tokens = end.usage.cached_tokens
        sequence = [name for name in state.tool_sequence if name]
        ended = state.ended_spans
        totals = {
            GEN_AI_AGENT_NAME: state.entry_agent,
            GEN_AI_USAGE_INPUT_TOKENS: state.input_tokens,
            GEN_AI_USAGE_OUTPUT_TOKENS: state.output_tokens,
            GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: state.cached_tokens,
            GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS: state.cache_creation_tokens,
            SESSION_TOOL_SEQUENCE: sequence,
            REQUEST_COMPLEXITY: complexity(ended[SpanName.TOOL_CALL], ended[SpanName.HANDOFF]),
            REQUEST_LANGUAGE: state.metadata.get(REQUEST_LANGUAGE),
            REQUEST_INTENT: state.metadata.get(REQUEST_INTENT),
            RUN_STATUS: run_status(state, error_type),
            ERROR_TYPE: error_type,
            EXCEPTION_TYPE: span.exception_type,
            **plan_attributes(state, span.start_ns),
        }
        span.otel.set_attributes(clean({**totals, SESSION_TOOL_SEQUENCE: sequence or None}))
        if self.sinks.capture_message_content:
            span.otel.set_attributes(
                clean({GEN_AI_INPUT_MESSAGES: state.question, GEN_AI_OUTPUT_MESSAGES: state.answer})
            )
        if error_type is not None:
            span.otel.set_status(Status(StatusCode.ERROR, error_type))
        with telemetry_guard("run summary"):  # the span ends whatever happens to its event
            emit_agent_run(self.sinks.logger, span, state, totals, now)
