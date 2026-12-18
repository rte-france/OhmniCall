#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The exception classes and their error types: the application's table (setup(error_classes=...)) and the package's
(each active adapter's, registered by it, then the libraries' it knows from what is installed). The most specific
class listed wins. Beside them, the exceptions that say a run was cut short, not that it failed."""

import functools
import importlib
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from ..conventions import ErrorType
from ..dependencies import HTTP_CLIENTS, OPENAI, Dependency, dependency_status
from ..state import get_global_state


def configure(error_classes: Mapping[ErrorType, Sequence[type[Exception]]]) -> None:
    """The application's table, validated by setup(): each ErrorType with the exception classes of that type."""
    table = get_global_state().application_error_classes
    table.clear()
    for error_type, exception_classes in error_classes.items():
        table.update(dict.fromkeys(exception_classes, error_type))


def register(error_classes: Mapping[type[BaseException], ErrorType]) -> None:
    """An adapter's exception classes, registered when it is activated: its SDK's."""
    get_global_state().adapter_error_classes.update(error_classes)


def register_interruption_classes(exception_classes: tuple[type[Exception], ...]) -> None:
    """An adapter's exceptions, registered when it is activated, that its SDK raises for a run the application cut
    short."""
    state = get_global_state()
    state.adapter_interruption_classes = tuple(dict.fromkeys(state.adapter_interruption_classes + exception_classes))


def _http_client_error_classes(client: Dependency) -> dict[type[BaseException], ErrorType]:
    """An HTTP client's transport errors: a time limit, connection included, as the OpenAI client types it; the
    network, or the server dropping the connection. Its other transport errors (a proxy, the client's own protocol
    errors) are configuration or bugs."""
    module = importlib.import_module(client.module)
    return {
        module.TimeoutException: ErrorType.TIMEOUT,
        module.NetworkError: ErrorType.UNAVAILABLE,
        module.RemoteProtocolError: ErrorType.UNAVAILABLE,
    }


def _openai_error_classes() -> dict[type[BaseException], ErrorType]:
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
        openai.APIStatusError: ErrorType.REQUEST_REJECTED,  # another 4xx (409, 413): a 5xx is an InternalServerError
        openai.ContentFilterFinishReasonError: ErrorType.CONTENT_FILTERED,
        openai.LengthFinishReasonError: ErrorType.MODEL_BEHAVIOR,
        openai.APIResponseValidationError: ErrorType.MODEL_BEHAVIOR,
        openai.APIError: ErrorType.MODEL,  # an error inside the answer's stream, without a status
    }


@functools.cache
def library_error_classes() -> Mapping[type[BaseException], ErrorType]:
    """The libraries' exception classes the package knows from what is installed: Python's, and those of each usable
    HTTP client and of the OpenAI client. Read-only: every caller shares it."""
    table: dict[type[BaseException], ErrorType] = {
        TimeoutError: ErrorType.TIMEOUT,
        ConnectionError: ErrorType.UNAVAILABLE,
    }
    for client in HTTP_CLIENTS:
        if dependency_status(client).is_usable:
            table.update(_http_client_error_classes(client))
    if dependency_status(OPENAI).is_usable:
        table.update(_openai_error_classes())
    return MappingProxyType(table)


def _match_classes(exception: BaseException, *tables: Mapping[type[BaseException], ErrorType]) -> ErrorType | None:
    """The type of the exception's most specific class in the tables, if any; a class in several, the first's."""
    return next((table[cls] for cls in type(exception).__mro__ for table in tables if cls in table), None)


def match_application_classes(exception: BaseException) -> ErrorType | None:
    return _match_classes(exception, get_global_state().application_error_classes)


def match_package_classes(exception: BaseException) -> ErrorType | None:
    return _match_classes(exception, get_global_state().adapter_error_classes, library_error_classes())


def is_interruption(exception: BaseException) -> bool:
    """Whether the exception says the run was cut short, not that it failed: a cancellation (CancelledError,
    GeneratorExit...), or an SDK's own exception for it, unless a table makes it an error (the application's, or the
    SDK's for a time limit)."""
    if not isinstance(exception, Exception):
        return True
    is_error = match_application_classes(exception) or match_package_classes(exception)
    return isinstance(exception, get_global_state().adapter_interruption_classes) and not is_error
