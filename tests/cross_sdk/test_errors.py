#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The classification of an error: the application's table, then the response rules and the package's table,
then the fallback."""

import logging
from typing import override

import openai
import pytest
from fastapi import HTTPException
from httpx2 import Request, Response

from ohmnicall._core.conventions import ErrorType
from ohmnicall._core.dependencies import HTTP_CLIENTS, MCP_TYPES, Dependency, DependencyStatus
from ohmnicall._core.errors import classes, classification, rules
from ohmnicall._core.errors.classes import library_error_classes
from ohmnicall._core.errors.rules import library_error_rules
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


@pytest.mark.parametrize("error", [ConnectionRefusedError("refused"), ConnectionResetError("reset")])
def test_pythons_connection_errors_are_an_unavailable_service(error):
    """What a client without exceptions of its own lets through (a socket, a subprocess)."""
    assert classification.classify(error, ErrorType.TOOL) == ErrorType.UNAVAILABLE


def test_an_answer_the_openai_client_cannot_read_is_the_models_behavior():
    error = openai.APIResponseValidationError(Response(200, request=REQUEST), body=None)
    assert classification.classify(error, ErrorType.OTHER) == ErrorType.MODEL_BEHAVIOR


def test_an_error_inside_the_answers_stream_is_a_model_error_on_the_run_too():
    """The stream started under HTTP 200: the client raises its base class, without a status."""
    error = openai.APIError("the server had an error", request=REQUEST, body={"type": "server_error"})
    assert classification.classify(error, ErrorType.OTHER) == ErrorType.MODEL


@pytest.mark.usefixtures("ohmnicall_without_setup")  # the libraries' classes are known before setup()
@pytest.mark.parametrize("client", [client.module for client in HTTP_CLIENTS])
def test_the_package_classifies_the_http_clients_transport_errors(client):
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


@pytest.mark.parametrize("client", [client.module for client in HTTP_CLIENTS])
def test_an_http_status_error_is_typed_by_its_status(client):
    module = pytest.importorskip(client)
    request = module.Request("GET", "http://grid/load")

    def status_error(status: int) -> Exception:
        return module.HTTPStatusError("failure", request=request, response=module.Response(status, request=request))

    assert classification.classify(status_error(503), ErrorType.TOOL) == ErrorType.UNAVAILABLE
    assert classification.classify(status_error(429), ErrorType.TOOL) == ErrorType.RATE_LIMITED
    assert classification.classify(status_error(402), ErrorType.TOOL) == ErrorType.RATE_LIMITED
    assert classification.classify(status_error(404), ErrorType.TOOL) == ErrorType.TOOL


@pytest.mark.parametrize("status", [402, 429, 500, 504])
def test_the_http_error_an_endpoint_answers_is_not_a_services_failure(status):
    """An application turns its own bug into an HTTP error: the status is the one it answers, not one it received."""
    error = HTTPException(status)
    error.__cause__ = KeyError("a bug")
    assert classification.classify(error, ErrorType.OTHER) == ErrorType.OTHER


@pytest.mark.usefixtures("ohmnicall_without_setup")  # the libraries' rules are known before setup()
def test_an_mcp_error_is_typed_by_its_code():
    from mcp.shared.exceptions import MCPError
    from mcp_types import CONNECTION_CLOSED, INTERNAL_ERROR, INVALID_PARAMS, REQUEST_TIMEOUT

    assert classification.classify(MCPError(CONNECTION_CLOSED, "closed"), ErrorType.TOOL) == ErrorType.UNAVAILABLE
    assert classification.classify(MCPError(REQUEST_TIMEOUT, "slow"), ErrorType.TOOL) == ErrorType.TIMEOUT
    invalid = MCPError(INVALID_PARAMS, "unknown substation")
    assert classification.classify(invalid, ErrorType.TOOL) == ErrorType.INVALID_PARAMETERS
    assert classification.classify(MCPError(INTERNAL_ERROR, "the tool failed"), ErrorType.TOOL) == ErrorType.TOOL


def test_the_libraries_table_cannot_be_changed_by_a_caller():
    with pytest.raises(TypeError):
        library_error_classes()[KeyError] = ErrorType.OTHER  # pyright: ignore[reportIndexIssue] (what is tested)


@pytest.fixture
def library_tables_built_again():
    """The libraries' tables built again for the test, and again after it: they are kept per process."""
    for table in (library_error_classes, library_error_rules):
        table.cache_clear()
    yield
    for table in (library_error_classes, library_error_rules):
        table.cache_clear()


def test_a_library_not_usable_adds_nothing_to_the_tables(monkeypatch, library_tables_built_again):
    def absent(dependency: Dependency) -> DependencyStatus:
        return DependencyStatus(dependency, is_importable=False)

    monkeypatch.setattr(classes, "dependency_status", absent)
    monkeypatch.setattr(rules, "dependency_status", absent)
    assert library_error_classes() == {TimeoutError: ErrorType.TIMEOUT, ConnectionError: ErrorType.UNAVAILABLE}
    assert library_error_rules() == ()


def test_the_mcp_rules_need_the_sdk_as_well_as_its_types(monkeypatch, library_tables_built_again):
    def types_only(dependency: Dependency) -> DependencyStatus:
        return DependencyStatus(dependency, is_importable=dependency == MCP_TYPES)

    monkeypatch.setattr(rules, "dependency_status", types_only)
    assert library_error_rules() == ()
    assert classification.classify(TimeoutError(), ErrorType.OTHER) == ErrorType.TIMEOUT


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


def test_an_error_raised_while_handling_another_is_an_error_of_its_own():
    # A fallback that fails: the error it handled does not type it.
    try:
        try:
            raise rate_limit()
        except openai.RateLimitError:
            raise KeyError("not in the cache")  # noqa: B904 (the implicit context is what is tested)
    except KeyError as error:
        assert classification.classify(error, ErrorType.OTHER) == ErrorType.OTHER


@pytest.mark.parametrize(
    ("errors", "error_type"),
    [
        ([TimeoutError()], ErrorType.TIMEOUT),
        ([TimeoutError(), AppTimeout()], ErrorType.TIMEOUT),
        ([TimeoutError(), ExceptionGroup("nested", [TimeoutError(), TimeoutError()])], ErrorType.TIMEOUT),
        ([TimeoutError(), rate_limit()], ErrorType.OTHER),
        ([TimeoutError(), KeyError("x")], ErrorType.OTHER),
    ],
    ids=["one error", "one type", "a group in it", "two types", "one unknown"],
)
def test_a_group_takes_the_type_all_its_errors_have(set_application_error_classes, errors, error_type):
    set_application_error_classes({ErrorType.TIMEOUT: [AppTimeout]})
    group = ExceptionGroup("task group", errors)
    assert classification.classify(group, ErrorType.OTHER) == error_type
    raised_from = RuntimeError("no answer")
    raised_from.__cause__ = group
    assert classification.classify(raised_from, ErrorType.OTHER) == error_type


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


class UnprintableError(Exception):
    """An exception whose message, which a rule reads, cannot be made."""

    @override
    def __str__(self) -> str:
        raise RuntimeError("unprintable")


def test_a_classification_failure_is_a_telemetry_issue_and_gives_the_fallback(caplog):
    with caplog.at_level(logging.ERROR):
        assert classification.classify(UnprintableError(), ErrorType.TOOL) == ErrorType.TOOL
    assert "telemetry failure in error classification" in caplog.text
