#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The classification of an error: the application's table, then the response rules and the package's table,
then the fallback."""

import logging

import openai
import pytest
from httpx2 import Request, Response

from ohmnicall.core.conventions import ErrorType
from ohmnicall.core.errors import classes, classification
from tests.application_errors import GridDown, InvalidParameters, Unavailable

REQUEST = Request("POST", "http://fake/v1/chat/completions")


class AppTimeout(Exception):
    """An application's error, raised from a time limit."""


def rate_limit() -> openai.RateLimitError:
    return openai.RateLimitError("slow down", response=Response(429, request=REQUEST), body=None)


def test_the_application_table_comes_first(set_application_error_classes):
    set_application_error_classes({ErrorType.UNAVAILABLE: [openai.RateLimitError]})  # the application disagrees
    assert classification.classify(rate_limit(), ErrorType.MODEL) == ErrorType.UNAVAILABLE


def test_the_application_table_comes_before_the_response_rules(set_application_error_classes):
    set_application_error_classes({ErrorType.MODEL_BEHAVIOR: [openai.BadRequestError]})
    body = {"message": "litellm.ContextWindowExceededError: too long", "type": None, "code": "400"}
    error = openai.BadRequestError(body["message"], response=Response(400, request=REQUEST), body=body)
    assert classification.classify(error, ErrorType.MODEL) == ErrorType.MODEL_BEHAVIOR


def test_the_package_classifies_what_it_knows():
    assert classification.classify(rate_limit(), ErrorType.MODEL) == ErrorType.RATE_LIMITED
    assert classification.classify(TimeoutError(), ErrorType.OTHER) == ErrorType.TIMEOUT


@pytest.mark.parametrize("client", classes.HTTP_CLIENTS)
def test_the_package_classifies_the_http_clients_transport_errors(ohmnicall_telemetry, client):
    module = pytest.importorskip(client)
    known = {
        module.ConnectError("refused"): ErrorType.UNAVAILABLE,
        module.ReadError("reset"): ErrorType.UNAVAILABLE,
        module.RemoteProtocolError("the server closed the connection"): ErrorType.UNAVAILABLE,
        module.ReadTimeout("slow"): ErrorType.TIMEOUT,
        module.ConnectTimeout("slow"): ErrorType.TIMEOUT,  # as the OpenAI client types it
        module.LocalProtocolError("a bug"): ErrorType.TOOL,  # not a service's failure: left to the fallback
    }
    for error, error_type in known.items():
        assert classification.classify(error, ErrorType.TOOL) == error_type, error


@pytest.mark.parametrize("client", classes.HTTP_CLIENTS)
def test_an_http_status_error_is_typed_by_its_status(client):
    module = pytest.importorskip(client)
    request = module.Request("GET", "http://grid/load")

    def status_error(status: int) -> Exception:
        return module.HTTPStatusError("failure", request=request, response=module.Response(status, request=request))

    assert classification.classify(status_error(503), ErrorType.TOOL) == ErrorType.UNAVAILABLE
    assert classification.classify(status_error(429), ErrorType.TOOL) == ErrorType.RATE_LIMITED
    assert classification.classify(status_error(404), ErrorType.TOOL) == ErrorType.TOOL


def test_an_mcp_error_is_typed_by_its_code(ohmnicall_telemetry):
    from mcp.shared.exceptions import MCPError
    from mcp_types import CONNECTION_CLOSED, INTERNAL_ERROR, INVALID_PARAMS, REQUEST_TIMEOUT

    assert classification.classify(MCPError(CONNECTION_CLOSED, "closed"), ErrorType.TOOL) == ErrorType.UNAVAILABLE
    assert classification.classify(MCPError(REQUEST_TIMEOUT, "slow"), ErrorType.TOOL) == ErrorType.TIMEOUT
    invalid = MCPError(INVALID_PARAMS, "unknown substation")
    assert classification.classify(invalid, ErrorType.TOOL) == ErrorType.INVALID_PARAMETERS
    assert classification.classify(MCPError(INTERNAL_ERROR, "the tool failed"), ErrorType.TOOL) == ErrorType.TOOL


def test_the_most_specific_class_wins(set_application_error_classes):
    set_application_error_classes({ErrorType.UNAVAILABLE: [Unavailable], ErrorType.TIMEOUT: [GridDown]})
    assert classification.classify(GridDown(), ErrorType.OTHER) == ErrorType.TIMEOUT
    assert classification.classify(Unavailable(), ErrorType.OTHER) == ErrorType.UNAVAILABLE


def test_nothing_known_is_the_fallback():
    assert classification.classify(KeyError("x"), ErrorType.OTHER) == ErrorType.OTHER
    assert classification.classify(KeyError("x"), ErrorType.TOOL) == ErrorType.TOOL


def test_an_error_raised_from_another_takes_its_type():
    try:
        try:
            raise TimeoutError
        except TimeoutError as cause:
            raise AppTimeout("too slow") from cause
    except AppTimeout as error:
        assert classification.classify(error, ErrorType.OTHER) == ErrorType.TIMEOUT


def test_an_error_raised_while_handling_another_takes_its_type():
    try:
        try:
            raise TimeoutError
        except TimeoutError:
            raise AppTimeout("too slow")  # noqa: B904 (the implicit context is what is tested)
    except AppTimeout as error:
        assert classification.classify(error, ErrorType.OTHER) == ErrorType.TIMEOUT


def test_a_group_of_one_error_takes_its_type():
    assert classification.classify(ExceptionGroup("task group", [TimeoutError()]), ErrorType.OTHER) == ErrorType.TIMEOUT
    two = ExceptionGroup("task group", [TimeoutError(), KeyError("x")])
    assert classification.classify(two, ErrorType.OTHER) == ErrorType.OTHER


def test_a_cycle_of_causes_ends():
    first, second = KeyError("a"), KeyError("b")
    first.__cause__, second.__cause__ = second, first
    assert classification.classify(first, ErrorType.OTHER) == ErrorType.OTHER


@pytest.mark.usefixtures("application_error_classes")
def test_the_application_table_types_its_classes():
    assert classification.classify(InvalidParameters(), ErrorType.TOOL) == ErrorType.INVALID_PARAMETERS


def test_an_empty_table_leaves_the_classification_to_the_package(set_application_error_classes):
    set_application_error_classes({})
    assert classification.classify(Unavailable(), ErrorType.TOOL) == ErrorType.TOOL
    assert classification.classify(TimeoutError(), ErrorType.TOOL) == ErrorType.TIMEOUT


class UnreadableType(Exception):
    """An exception whose type, which a rule reads, cannot be read."""

    @property
    def type(self):
        raise RuntimeError("unreadable")


def test_a_classification_failure_is_a_telemetry_issue_and_gives_the_fallback(caplog):
    with caplog.at_level(logging.ERROR):
        assert classification.classify(UnreadableType(), ErrorType.TOOL) == ErrorType.TOOL
    assert "telemetry failure in error classification" in caplog.text
