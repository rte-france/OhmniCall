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

from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from ..conventions import ErrorType
from ..state import get_global_state


class Field(StrEnum):
    """Where a rule looks: an attribute of the exception (the OpenAI client's errors have them), a dotted path for an
    attribute of an attribute, or its message."""

    TYPE = "type"
    CODE = "code"
    STATUS = "status_code"
    RESPONSE_STATUS = "response.status_code"  # an HTTP client's response, kept on the exception
    MESSAGE = "message"  # the words, case ignored


def _attribute(exception: BaseException, path: str) -> object:
    """The value at the dotted path, None when an attribute is missing."""
    value: object = exception
    for name in path.split("."):
        value = getattr(value, name, None)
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
            return self.match_by_error_message(str(exception))
        return _attribute(exception, self.field.value) == self.value

    def match_by_error_message(self, error_message: str) -> bool:
        return self.field is Field.MESSAGE and str(self.value).lower() in error_message.lower()


# An error response from LiteLLM's proxy, whatever the provider behind it (checked on LiteLLM 1.106.6). The proxy
# turns each provider's errors into its own exceptions, and sends the HTTP status as the error's code: the message
# names the exception.
_RESPONSE_ERROR_RULES = [
    ErrorRule(Field.MESSAGE, "ContextWindowExceededError", ErrorType.CONTEXT_LENGTH_EXCEEDED),
    ErrorRule(Field.MESSAGE, "ContentPolicyViolationError", ErrorType.CONTENT_FILTERED),
    # A virtual key's, user's or team's budget spent.
    ErrorRule(Field.TYPE, "budget_exceeded", ErrorType.RATE_LIMITED),
    # The provider did not answer within LiteLLM's time limit: a status the OpenAI client has no class for.
    ErrorRule(Field.STATUS, HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT),
    # LiteLLM's SDK raises ServiceUnavailableError (and MidStreamFallbackError) and BadGatewayError as subclasses of
    # the OpenAI client's APIStatusError, which its table does not classify (checked on LiteLLM 1.110.2).
    ErrorRule(Field.STATUS, HTTPStatus.SERVICE_UNAVAILABLE, ErrorType.UNAVAILABLE),
    ErrorRule(Field.STATUS, HTTPStatus.BAD_GATEWAY, ErrorType.UNAVAILABLE),
    # An HTTP error response an exception keeps (httpx's and httpx2's HTTPStatusError, from raise_for_status()):
    # typed as the OpenAI client types its own; another 4xx depends on the API called.
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.TOO_MANY_REQUESTS, ErrorType.RATE_LIMITED),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.INTERNAL_SERVER_ERROR, ErrorType.UNAVAILABLE),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.BAD_GATEWAY, ErrorType.UNAVAILABLE),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.SERVICE_UNAVAILABLE, ErrorType.UNAVAILABLE),
    ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.GATEWAY_TIMEOUT, ErrorType.UNAVAILABLE),
]


def mcp_error_rules() -> list[ErrorRule]:
    """An MCP error's code, which the MCP SDK sets (checked on the MCP SDK 2.3.0, whose codes are in mcp_types): the
    connection closed, its time limit, arguments the server refuses. Its other codes (INTERNAL_ERROR, a tool's own)
    are left to the fallback."""
    from mcp.shared.exceptions import MCPError
    from mcp_types import CONNECTION_CLOSED, INVALID_PARAMS, REQUEST_TIMEOUT

    return [
        ErrorRule(Field.CODE, CONNECTION_CLOSED, ErrorType.UNAVAILABLE, MCPError),
        ErrorRule(Field.CODE, REQUEST_TIMEOUT, ErrorType.TIMEOUT, MCPError),
        ErrorRule(Field.CODE, INVALID_PARAMS, ErrorType.INVALID_PARAMETERS, MCPError),
    ]


def register(rules: list[ErrorRule]) -> None:
    """Rules of a library installed, after the package's own."""
    library_rules = get_global_state().library_error_rules
    library_rules.extend(rule for rule in rules if rule not in library_rules)


# The error of an openai-agents span: its message, and the exception's text when sensitive data is on (checked on
# openai-agents 0.24, which gives its errors as text only).
_OPENAI_AGENTS_ERROR_RULES = [
    ErrorRule(Field.MESSAGE, "max turns", ErrorType.MAX_TURNS),
    ErrorRule(Field.MESSAGE, "triggered tripwire", ErrorType.GUARDRAIL),  # the tool guardrails'
    ErrorRule(Field.MESSAGE, "guardrail tripwire", ErrorType.GUARDRAIL),
    ErrorRule(Field.MESSAGE, "timed out after", ErrorType.TIMEOUT),  # ModelTimeoutError, ToolTimeoutError
    ErrorRule(Field.MESSAGE, "refused to produce output", ErrorType.CONTENT_FILTERED),  # ModelRefusalError
    ErrorRule(Field.MESSAGE, "tool not found", ErrorType.MODEL_BEHAVIOR),  # a tool the agent does not have
]


def match_response_error_rules(exception: BaseException) -> ErrorType | None:
    """The error type the first response rule matching the exception gives, if any."""
    rules = (*_RESPONSE_ERROR_RULES, *get_global_state().library_error_rules)
    return next((rule.error_type for rule in rules if rule.match_by_exception(exception)), None)


def match_openai_agents_error_rules(error_message: str) -> ErrorType | None:
    """The error type the first openai-agents rule found in the span's error message gives, if any."""
    return next(
        (rule.error_type for rule in _OPENAI_AGENTS_ERROR_RULES if rule.match_by_error_message(error_message)), None
    )
