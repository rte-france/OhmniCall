#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The llm_call span: at its start, the model requested and the request's shape; at its end, the tokens, the
content, its event and the GenAI metrics."""

from typing import override

from opentelemetry.trace import set_span_in_context
from opentelemetry.util.types import AttributeValue

from ..analysis import content, request_shape
from ..analysis.classification import classify_intent, detect_language
from ..analysis.request_shape import Request, RequestShape
from ..conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_TOKEN_TYPE,
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
    LLM_REQUEST_MESSAGES_GROWTH,
    LLM_REQUEST_PREFIX_CHANGED,
    REQUEST_INTENT,
    REQUEST_LANGUAGE,
    TRACE_ORIGIN,
    ErrorType,
    Operation,
    PrefixChange,
    Provenance,
    TokenType,
)
from ..logger import logger
from .events import emit_llm_call
from .handler import SpanHandler, SpanStart
from .state import OpenSpan, Prefix, RunState, Sinks, SpanEnd, Usage, clean


def shape(request: RequestShape | None, state: RunState, agent: str | None) -> dict[str, AttributeValue]:
    """The request's shape; the growth of its messages since the previous model call of the run (one
    message): none on its first call, nor after an unmeasured one; and which part of the prefix changed
    since the same agent's previous call in the run: none on its first one (another agent's prefix
    differs anyway)."""
    previous, state.messages_size = state.messages_size, request.messages_size if request else None
    if request is None:
        return {}
    growth = request.messages_size - previous if previous is not None else None
    before = state.prefixes.get(agent)
    state.prefixes[agent] = Prefix(instructions=request.instructions_hash, tools=request.tools_hash)
    return {
        **request.attributes(),
        LLM_REQUEST_MESSAGES_GROWTH: growth,
        LLM_REQUEST_PREFIX_CHANGED: changed(before, state.prefixes[agent]) if before else None,
    }


def changed(before: Prefix, now: Prefix) -> PrefixChange:
    instructions, tools = before.instructions != now.instructions, before.tools != now.tools
    if instructions and tools:
        return PrefixChange.BOTH
    if instructions:
        return PrefixChange.INSTRUCTIONS
    return PrefixChange.TOOLS if tools else PrefixChange.UNCHANGED


class LlmCall(SpanHandler):
    @override
    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, AttributeValue]:
        return {GEN_AI_OPERATION_NAME: Operation.CHAT}

    @override
    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        """The request is written now: a call cut short may end after its run, with its status only (end_span)."""
        request = request_shape.take() or Request(shape=None, model=None)
        if request.shape is None:
            logger.issue(
                "a model call not measured: its model or client is not wrapped by the package, no cost context"
            )
        span.request_attributes = clean(
            {GEN_AI_REQUEST_MODEL: request.model, **shape(request.shape, state, span.agent_name)}
        )
        span.otel.set_attributes(span.request_attributes)

    @override
    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        # The model requested, as OpenTelemetry's instrumentations read it from the request: the name the SDK gives its
        # call, else the adapter's; omitted when not known, as the GenAI convention requires.
        model = end.request_model or span.request_attributes.get(GEN_AI_REQUEST_MODEL)
        usage = end.usage or Usage()
        # No cost here: the LiteLLM proxy prices every call, in its database.
        attributes = {
            **span.request_attributes,
            GEN_AI_REQUEST_MODEL: model,
            GEN_AI_USAGE_INPUT_TOKENS: usage.input_tokens,
            GEN_AI_USAGE_OUTPUT_TOKENS: usage.output_tokens,
            GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: usage.cached_tokens,
            GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS: usage.cache_write_tokens,
            GEN_AI_USAGE_REASONING_OUTPUT_TOKENS: usage.reasoning_tokens,
        }
        span.otel.set_attributes(clean(attributes))
        record_llm_content(self.sinks, end.content, span, state)
        state.input_tokens += usage.input_tokens
        state.output_tokens += usage.output_tokens
        state.cached_tokens += usage.cached_tokens
        state.cache_creation_tokens += usage.cache_write_tokens or 0
        emit_llm_call(self.sinks.logger, span, state, attributes, error_type, now)

        # Recording inside the llm_call context attaches exemplars pointing to this trace.
        ctx = set_span_in_context(span.otel)
        labels = clean(
            {
                GEN_AI_OPERATION_NAME: Operation.CHAT,
                GEN_AI_REQUEST_MODEL: model,
                GEN_AI_AGENT_NAME: span.agent_name,
                TRACE_ORIGIN: state.correlation.get(TRACE_ORIGIN),
                ERROR_TYPE: error_type,
            }
        )
        metrics = self.sinks.metrics
        metrics.operation_duration.record((now - span.start_ns) / 1e9, labels, context=ctx)
        for tokens, token_type in (
            (usage.input_tokens, TokenType.INPUT),
            (usage.output_tokens, TokenType.OUTPUT),
        ):
            metrics.token_usage.record(tokens, {**labels, GEN_AI_TOKEN_TYPE: token_type}, context=ctx)


def record_llm_content(sinks: Sinks, attributes: dict[str, str], span: OpenSpan, state: RunState) -> None:
    """Content of a model call (empty unless the SDK hands it over): on the span when content is
    on; the run's question (first call: its language and intent) and answer (last call)."""
    if not attributes:
        return
    if sinks.capture_message_content:
        span.otel.set_attributes(attributes)
    if state.question is None and GEN_AI_INPUT_MESSAGES in attributes:
        state.question = content.last_user_message(attributes[GEN_AI_INPUT_MESSAGES])
        text = content.message_text(state.question)
        if text:  # labels only, the text never leaves
            state.metadata[REQUEST_LANGUAGE] = detect_language(text)
            state.metadata[REQUEST_INTENT] = classify_intent(text)
    state.answer = attributes.get(GEN_AI_OUTPUT_MESSAGES, state.answer)
