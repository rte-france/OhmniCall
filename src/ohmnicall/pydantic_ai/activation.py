#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What setup() calls to turn the adapter on: where a Pydantic AI run is in progress, and its exception classes."""

from collections.abc import Callable

from pydantic_ai import RunContext
from pydantic_ai.exceptions import (
    ConcurrencyLimitExceeded,
    ContentFilterError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelRequestTimeout,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
    RunTimedOut,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)

from ..core.api.current_span import register_adapter
from ..core.conventions import ErrorType
from ..core.errors.classes import register
from .capability import current_run_span

# Pydantic AI's exceptions (it turns the model client's errors into its own).
ERROR_CLASSES = {
    UsageLimitExceeded: ErrorType.MAX_TURNS,
    RunTimedOut: ErrorType.TIMEOUT,
    ModelRequestTimeout: ErrorType.TIMEOUT,
    ModelTimeoutError: ErrorType.TIMEOUT,
    ModelRateLimitError: ErrorType.RATE_LIMITED,
    ModelQuotaExceededError: ErrorType.RATE_LIMITED,
    ConcurrencyLimitExceeded: ErrorType.RATE_LIMITED,
    ModelUnavailableError: ErrorType.UNAVAILABLE,
    ModelConnectionError: ErrorType.UNAVAILABLE,
    ModelServerError: ErrorType.UNAVAILABLE,
    ModelContextWindowExceededError: ErrorType.CONTEXT_LENGTH_EXCEEDED,
    ModelRequestRejectedError: ErrorType.REQUEST_REJECTED,
    ContentFilterError: ErrorType.CONTENT_FILTERED,
    UnexpectedModelBehavior: ErrorType.MODEL_BEHAVIOR,
}


def activate() -> Callable[[], list[str]]:
    """Tell the package where a Pydantic AI run is in progress; nothing to check for destinations:
    the capability writes through the package's own providers."""
    register_adapter(current_run_span, (RunContext,))
    register(ERROR_CLASSES)
    return lambda: []
