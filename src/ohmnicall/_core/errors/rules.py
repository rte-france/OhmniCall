#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The rules that type an error from what a service or library says about it, before its exception class: an error
response's type, code or HTTP status, or words of its message.

They depend on the versions they were checked against (above each list): a rule that no longer matches leaves the
error to its class (request_rejected, model_error, _OTHER...), it does not misclassify it. Add, change or remove a
rule in these lists; a test triggers each one. In a list, the first rule that matches wins."""

import functools
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from ..conventions import ErrorType
from ..dependencies import MCP_SDK, MCP_TYPES, dependency_status


class Field(StrEnum):
    """Where a rule looks: an attribute of the exception (the OpenAI client's errors have them), a dotted path for an
    attribute of an attribute, or its message."""

    TYPE = "type"
    CODE = "code"
    STATUS = "status_code"
    RESPONSE_STATUS = "response.status_code"  # an HTTP client's response, kept on the exception
    MESSAGE = "message"  # the words, case ignored


def _attribute(exception: BaseException, path: str) -> object:
    """The value at the dotted path, None when an attribute is missing or cannot be read (a property that raises, like
    Pydantic AI's `response` when the run stopped before any)."""
    value: object = exception
    for name in path.split("."):
        try:
            value = getattr(value, name, None)
        except Exception:  # noqa: BLE001 - a property's own error, whatever it is, means no value to compare
            return None
    return value


@dataclass(frozen=True)
class ErrorRule:
    field: Field
    value: str | int
    error_type: ErrorType
    exception_class: type[BaseException] | None = None  # the rule's only class, when the value means nothing elsewhere

    def match_by_exception(self, exception: BaseException) -> bool:
        if self.exception_class is not None and not isinstance(exception, self.exception_class):
            return False
        if self.field is Field.MESSAGE:
            return str(self.value).lower() in str(exception).lower()
        return _attribute(exception, self.field.value) == self.value


_RESPONSE_ERROR_RULES = [
    # An error response from LiteLLM's proxy, whatever the provider behind it (checked on LiteLLM 1.106.6). The proxy
    # turns each provider's errors into its own exceptions, and sends the HTTP status as the error's code: the message
    # names the exception.
    ErrorRule(Field.MESSAGE, "ContextWindowExceededError", ErrorType.CONTEXT_LENGTH_EXCEEDED),
    ErrorRule(Field.MESSAGE, "ContentPolicyViolationError", ErrorType.CONTENT_FILTERED),
    # A virtual key's, user's or team's budget spent.
    ErrorRule(Field.TYPE, "budget_exceeded", ErrorType.RATE_LIMITED),
    # The provider did not answer within LiteLLM's time limit: a status the OpenAI client has no class for.
    ErrorRule(Field.STATUS, HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT),
    # LiteLLM's SDK raises ServiceUnavailableError (and MidStreamFallbackError) and BadGatewayError as subclasses of
    # the OpenAI client's APIStatusError, a refused request in its table (checked on LiteLLM 1.110.2).
    ErrorRule(Field.STATUS, HTTPStatus.SERVICE_UNAVAILABLE, ErrorType.UNAVAILABLE),
    ErrorRule(Field.STATUS, HTTPStatus.BAD_GATEWAY, ErrorType.UNAVAILABLE),
    # A provider called without a proxy: its code, under an HTTP 400 (OpenAI's, Azure's).
    ErrorRule(Field.CODE, "context_length_exceeded", ErrorType.CONTEXT_LENGTH_EXCEEDED),
    ErrorRule(Field.CODE, "content_filter", ErrorType.CONTENT_FILTERED),
    # An HTTP error response an exception keeps (httpx's and httpx2's HTTPStatusError, from raise_for_status()):
    # typed as the OpenAI client types its own; another 4xx depends on the API called. The OpenAI client has no class
    # for 402, the credits spent, which Pydantic AI counts as a quota.
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.PAYMENT_REQUIRED, ErrorType.RATE_LIMITED),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.TOO_MANY_REQUESTS, ErrorType.RATE_LIMITED),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.INTERNAL_SERVER_ERROR, ErrorType.UNAVAILABLE),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.BAD_GATEWAY, ErrorType.UNAVAILABLE),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.SERVICE_UNAVAILABLE, ErrorType.UNAVAILABLE),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.GATEWAY_TIMEOUT, ErrorType.UNAVAILABLE),
]


def _mcp_error_rules() -> tuple[ErrorRule, ...]:
    """An MCP error's code, which the MCP SDK sets (checked on the MCP SDK 2.3.0, whose codes are in mcp_types): the
    connection closed, its time limit, arguments the server refuses. Its other codes (INTERNAL_ERROR, a tool's own)
    are left to the fallback."""
    from mcp.shared.exceptions import MCPError
    from mcp_types import CONNECTION_CLOSED, INVALID_PARAMS, REQUEST_TIMEOUT

    return (
        ErrorRule(Field.CODE, CONNECTION_CLOSED, ErrorType.UNAVAILABLE, MCPError),
        ErrorRule(Field.CODE, REQUEST_TIMEOUT, ErrorType.TIMEOUT, MCPError),
        ErrorRule(Field.CODE, INVALID_PARAMS, ErrorType.INVALID_PARAMETERS, MCPError),
    )


@functools.cache
def library_error_rules() -> tuple[ErrorRule, ...]:
    """The rules of each usable library the package knows (the MCP SDK's, which read both its modules), after the
    response rules."""
    is_mcp_usable = all(dependency_status(dependency).is_usable for dependency in (MCP_SDK, MCP_TYPES))
    return _mcp_error_rules() if is_mcp_usable else ()


def match_response_error_rules(exception: BaseException) -> ErrorType | None:
    """The error type the first response rule matching the exception gives, if any."""
    rules = (*_RESPONSE_ERROR_RULES, *library_error_rules())
    return next((rule.error_type for rule in rules if rule.match_by_exception(exception)), None)
