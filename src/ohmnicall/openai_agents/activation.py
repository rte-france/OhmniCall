#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What setup() calls to turn the adapter on: the package's trace processor in place of the SDK's, where a run is
in progress, and openai-agents' exception classes."""

from collections.abc import Callable
from typing import Any

from agents import RunContextWrapper
from agents.exceptions import (
    InputGuardrailTripwireTriggered,
    MaxTurnsExceeded,
    ModelBehaviorError,
    ModelRefusalError,
    ModelTimeoutError,
    OutputGuardrailTripwireTriggered,
    ToolInputGuardrailTripwireTriggered,
    ToolOutputGuardrailTripwireTriggered,
    ToolTimeoutError,
)
from agents.tracing import get_current_span, get_current_trace, get_trace_provider, set_trace_processors

from ..core.api.current_span import register_adapter
from ..core.conventions import ErrorType
from ..core.errors.classes import register
from ..core.recording import CurrentSpan, Recorder, SpanKey
from . import processor
from .processor import TelemetryProcessor

# openai-agents' exceptions; its models' clients raise the OpenAI client's (LiteLLM's derive from them).
ERROR_CLASSES = {
    ModelTimeoutError: ErrorType.TIMEOUT,
    ToolTimeoutError: ErrorType.TIMEOUT,
    ModelBehaviorError: ErrorType.MODEL_BEHAVIOR,
    ModelRefusalError: ErrorType.CONTENT_FILTERED,
    MaxTurnsExceeded: ErrorType.MAX_TURNS,
    InputGuardrailTripwireTriggered: ErrorType.GUARDRAIL,
    OutputGuardrailTripwireTriggered: ErrorType.GUARDRAIL,
    ToolInputGuardrailTripwireTriggered: ErrorType.GUARDRAIL,
    ToolOutputGuardrailTripwireTriggered: ErrorType.GUARDRAIL,
}


def _current_run_span() -> CurrentSpan | None:
    """The SDK's current trace and span (context variables): the run and, in a tool, its tool call."""
    trace = get_current_trace()
    if trace is None:
        return None
    run_key, since = processor.run_key(trace.trace_id), processor.trace_stamp(trace.trace_id)
    if run_key is None:  # a trace outside run(), not recorded
        return None
    span = get_current_span()
    if span is None:
        return CurrentSpan(run_key, processor.top_span(trace.trace_id), None, since)
    return CurrentSpan(
        run_key,
        SpanKey(span.span_id),
        getattr(span.span_data, "name", None),
        processor.span_stamp(trace.trace_id, span.span_id) or since,
    )


def processor_problems() -> list[str]:
    """Only the package's trace processor: never the SDK's default exporter to the OpenAI platform."""
    try:
        # No public accessor: the provider's interface does not declare it.
        provider: Any = get_trace_provider()
        processors = list(provider._multi_processor._processors)  # noqa: SLF001
    except AttributeError:
        return ["cannot list the openai-agents trace processors"]
    return [
        f"unexpected openai-agents trace processor {type(p).__name__}"
        for p in processors
        if not isinstance(p, TelemetryProcessor)
    ]


def activate(recorder: Recorder) -> Callable[[], list[str]]:
    """Replace the SDK's trace processors with the package's; returns the adapter's destination check."""
    set_trace_processors([TelemetryProcessor(recorder)])
    register_adapter(_current_run_span, (RunContextWrapper,))
    register(ERROR_CLASSES)
    return processor_problems
