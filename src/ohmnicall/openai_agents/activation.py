#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What setup() calls to turn the adapter on: the package's trace processor in place of the SDK's, openai-agents'
run context and its exception classes."""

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
from agents.tracing import get_trace_provider, set_trace_processors
from agents.tracing.provider import DefaultTraceProvider

from .._core.api.tools import register_run_context_types
from .._core.conventions import ErrorType
from .._core.errors.classes import register
from .._core.recording import Recorder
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


def foreign_trace_processors() -> list[str]:
    """The openai-agents trace processors other than the package's, by class name: the SDK's default exporter to
    OpenAI's platform among them. The tests read them here: the SDK has no public accessor."""
    provider = get_trace_provider()
    assert isinstance(provider, DefaultTraceProvider)  # the provider's interface does not declare its processors
    return [
        type(trace_processor).__name__
        for trace_processor in provider._multi_processor._processors  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        if not isinstance(trace_processor, TelemetryProcessor)
    ]


def activate(recorder: Recorder) -> None:
    """Replace the SDK's trace processors with the package's: the SDK's default exporter to OpenAI's platform is
    removed."""
    set_trace_processors([TelemetryProcessor(recorder)])
    register_run_context_types((RunContextWrapper,))
    register(ERROR_CLASSES)
