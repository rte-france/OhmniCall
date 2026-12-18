#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The error rules: each looks at one field of the error, the first that matches wins (each rule is also triggered for
real in the cross-SDK and openai-agents error tests)."""

from http import HTTPStatus

from ohmnicall._core.conventions import ErrorType
from ohmnicall._core.errors.rules import ErrorRule, Field, match_response_error_rules


class ResponseError(Exception):
    def __init__(self, message: str, type: str | None = None, status_code: int | None = None) -> None:
        super().__init__(message)
        self.type, self.status_code = type, status_code


def test_a_rule_reads_one_attribute_of_the_exception():
    assert ErrorRule(Field.TYPE, "too_long", ErrorType.CONTEXT_LENGTH_EXCEEDED).match_by_exception(
        ResponseError("x", "too_long")
    )
    assert ErrorRule(Field.STATUS, HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT).match_by_exception(
        ResponseError("x", status_code=408)
    )
    assert not ErrorRule(Field.TYPE, "too_long", ErrorType.CONTEXT_LENGTH_EXCEEDED).match_by_exception(
        ResponseError("too_long")
    )


def test_a_message_rule_ignores_case():
    rule = ErrorRule(Field.MESSAGE, "Blocked", ErrorType.CONTENT_FILTERED)
    assert rule.match_by_exception(ResponseError("the prompt was BLOCKED"))


def test_the_response_error_rules():
    assert match_response_error_rules(ResponseError("x", "budget_exceeded")) == ErrorType.RATE_LIMITED
    # The first rule that matches wins: the context window, before the time limit's status.
    error = ResponseError("litellm.ContextWindowExceededError: too long", status_code=408)
    assert match_response_error_rules(error) == ErrorType.CONTEXT_LENGTH_EXCEEDED
    assert match_response_error_rules(ResponseError("failure", "invalid_request_error", 400)) is None


class Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class StatusError(Exception):
    """An HTTP client's error, keeping its response."""

    def __init__(self, status_code: int) -> None:
        super().__init__("failure")
        self.response = Response(status_code)


class CodeError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__("failure")
        self.code = code


def test_a_rule_follows_a_dotted_path_and_a_missing_attribute_does_not_match():
    rule = ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.TOO_MANY_REQUESTS, ErrorType.RATE_LIMITED)
    assert rule.match_by_exception(StatusError(429))
    assert not rule.match_by_exception(StatusError(400))
    assert not rule.match_by_exception(ResponseError("x", status_code=429))  # no response


class NoResponseError(ResponseError):
    """An error whose response property raises when there is none (Pydantic AI's run errors)."""

    @property
    def response(self) -> Response:
        raise ValueError("No response found in the message history")


def test_an_attribute_that_raises_is_a_missing_attribute():
    error = NoResponseError("x", status_code=HTTPStatus.REQUEST_TIMEOUT)
    assert not ErrorRule(Field.RESPONSE_STATUS, HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT).match_by_exception(error)
    assert match_response_error_rules(error) == ErrorType.TIMEOUT  # the rules after it still apply


def test_a_rule_for_one_class_ignores_the_others():
    rule = ErrorRule(Field.CODE, -32000, ErrorType.UNAVAILABLE, CodeError)
    assert rule.match_by_exception(CodeError(-32000))
    error = ResponseError("x")
    error.code = -32000  # pyright: ignore[reportAttributeAccessIssue]
    assert not rule.match_by_exception(error)


def test_an_http_error_response_is_typed_by_its_status():
    for status, error_type in [
        (HTTPStatus.REQUEST_TIMEOUT, ErrorType.TIMEOUT),
        (HTTPStatus.TOO_MANY_REQUESTS, ErrorType.RATE_LIMITED),
        (HTTPStatus.INTERNAL_SERVER_ERROR, ErrorType.UNAVAILABLE),
        (HTTPStatus.BAD_GATEWAY, ErrorType.UNAVAILABLE),
        (HTTPStatus.SERVICE_UNAVAILABLE, ErrorType.UNAVAILABLE),
        (HTTPStatus.GATEWAY_TIMEOUT, ErrorType.UNAVAILABLE),
    ]:
        assert match_response_error_rules(StatusError(status)) == error_type, status
    assert match_response_error_rules(StatusError(HTTPStatus.NOT_FOUND)) is None  # depends on the API called


def test_a_502_or_503_is_unavailable_whatever_its_class():
    # LiteLLM's ServiceUnavailableError and BadGatewayError derive from the OpenAI client's APIStatusError only.
    for status in (HTTPStatus.BAD_GATEWAY, HTTPStatus.SERVICE_UNAVAILABLE):
        assert match_response_error_rules(ResponseError("x", status_code=status)) == ErrorType.UNAVAILABLE
