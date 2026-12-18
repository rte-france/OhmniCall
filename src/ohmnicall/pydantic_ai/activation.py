#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What setup() calls to turn the adapter on: Pydantic AI's run context and its exception classes."""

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
    RunCancelled,
    RunTimedOut,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)

from .._core.api.tools import register_run_context_types
from .._core.conventions import ErrorType
from .._core.errors.classes import register, register_interruption_classes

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

# What it raises for a run the application cancels (cancel()); RunTimedOut, its subclass, is an error above.
INTERRUPTION_CLASSES = (RunCancelled,)


def activate() -> None:
    """Tell the package which tool arguments are Pydantic AI's run context, and its exception classes. The
    capability writes through the package's own providers: it has no exporter of its own."""
    register_run_context_types((RunContext,))
    register(ERROR_CLASSES)
    register_interruption_classes(INTERRUPTION_CLASSES)
