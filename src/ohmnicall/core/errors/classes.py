#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The exception classes and their error types: the application's table (setup(error_classes=...)) and the package's
(Python's, the HTTP clients', the OpenAI client's, each SDK's, registered by its adapter). The most specific class
listed wins."""

import importlib
from collections.abc import Mapping, Sequence

from ..conventions import ErrorType
from ..state import get_global_state

# The HTTP clients whose transport errors the package knows, with the same classes: httpx2, the OpenAI client's;
# httpx, the MCP SDK's and many tools'.
HTTP_CLIENTS = ("httpx", "httpx2")


def configure(error_classes: Mapping[ErrorType, Sequence[type[Exception]]]) -> None:
    """The application's table, validated by setup(): each ErrorType with the exception classes of that type."""
    table = get_global_state().application_error_classes
    table.clear()
    for error_type, exception_classes in error_classes.items():
        table.update(dict.fromkeys(exception_classes, error_type))


def register(error_classes: Mapping[type[BaseException], ErrorType]) -> None:
    """Exception classes the package knows: an SDK's, registered by its adapter."""
    get_global_state().package_error_classes.update(error_classes)


def http_client_error_classes(client: str) -> dict[type[BaseException], ErrorType]:
    """An HTTP client's transport errors (a module of HTTP_CLIENTS): a time limit, connection included, as the OpenAI
    client types it; the network, or the server dropping the connection. Its other transport errors (a proxy, the
    client's own protocol errors) are configuration or bugs."""
    module = importlib.import_module(client)
    return {
        module.TimeoutException: ErrorType.TIMEOUT,
        module.NetworkError: ErrorType.UNAVAILABLE,
        module.RemoteProtocolError: ErrorType.UNAVAILABLE,
    }


def openai_error_classes() -> dict[type[BaseException], ErrorType]:
    """The OpenAI client's exceptions, shared by every SDK that calls models through it (most of LiteLLM's derive
    from them; the response rules type the others by their HTTP status)."""
    import openai

    return {
        openai.APITimeoutError: ErrorType.TIMEOUT,
        openai.RateLimitError: ErrorType.RATE_LIMITED,
        openai.APIConnectionError: ErrorType.UNAVAILABLE,
        openai.InternalServerError: ErrorType.UNAVAILABLE,
        openai.BadRequestError: ErrorType.REQUEST_REJECTED,
        openai.AuthenticationError: ErrorType.REQUEST_REJECTED,
        openai.PermissionDeniedError: ErrorType.REQUEST_REJECTED,
        openai.NotFoundError: ErrorType.REQUEST_REJECTED,
        openai.UnprocessableEntityError: ErrorType.REQUEST_REJECTED,
        openai.ContentFilterFinishReasonError: ErrorType.CONTENT_FILTERED,
        openai.LengthFinishReasonError: ErrorType.MODEL_BEHAVIOR,
    }


def _match_classes(table: Mapping[type[BaseException], ErrorType], exception: BaseException) -> ErrorType | None:
    """The type of the exception's most specific class in the table, if any."""
    return next((table[cls] for cls in type(exception).__mro__ if cls in table), None)


def match_application_classes(exception: BaseException) -> ErrorType | None:
    return _match_classes(get_global_state().application_error_classes, exception)


def match_package_classes(exception: BaseException) -> ErrorType | None:
    return _match_classes(get_global_state().package_error_classes, exception)
