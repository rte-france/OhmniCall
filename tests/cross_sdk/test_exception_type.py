#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""exception.type, whatever the SDK: the class of the exception that failed a span, on the span and in its event,
beside error.type, the category the package gives it. Absent when no exception failed the span."""

import asyncio
import contextlib
from collections.abc import Mapping
from typing import NamedTuple

import pytest
from opentelemetry.util.types import AttributeValue

import ohmnicall as telemetry
from ohmnicall._core.conventions import ERROR_TYPE, EXCEPTION_TYPE, ErrorType, EventName, SpanName
from tests.application_errors import GridDown
from tests.conftest import run_root
from tests.cross_sdk import scenarios
from tests.cross_sdk.scenarios import APPLICATION_RUNS, RUNNERS
from tests.cross_sdk.test_run_errors import FailingOpenAI
from tests.fake_openai import FakeOpenAI, tool_call_message

SERVER_ERROR_STATUS = 500
# What each SDK raises on that status.
SERVER_ERROR_CLASSES = {
    "openai": "openai.InternalServerError",
    "openai-agents": "openai.InternalServerError",
    "pydantic-ai": "pydantic_ai.exceptions.ModelServerError",
}


class NoReading(Exception):
    """The application's own exception, that no table knows."""


NO_READING = "tests.cross_sdk.test_exception_type.NoReading"


class Failure(NamedTuple):
    """What a span or an event says of its failure."""

    error_type: AttributeValue
    exception_type: AttributeValue


NO_FAILURE = Failure(None, None)


def failure_in(attributes: Mapping[str, AttributeValue] | None) -> Failure:
    attributes = attributes or {}
    return Failure(attributes.get(ERROR_TYPE), attributes.get(EXCEPTION_TYPE))


def run_failures(ohmnicall_telemetry) -> list[Failure]:
    """The run's failure, on its root span and in its event."""
    (event,) = ohmnicall_telemetry.summaries()
    return [failure_in(run_root(ohmnicall_telemetry.span_list()).attributes), failure_in(event.attributes)]


def call_failures(ohmnicall_telemetry, span_name: SpanName, event_name: EventName) -> list[Failure]:
    """The failure of the run's only model or tool call, on its span and in its event."""
    (span,) = [span for span in ohmnicall_telemetry.span_list() if span.name == span_name]
    (event,) = ohmnicall_telemetry.summaries(event_name)
    return [failure_in(span.attributes), failure_in(event.attributes)]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (KeyError("no answer"), Failure(ErrorType.OTHER, "KeyError")),
        (NoReading("no answer"), Failure(ErrorType.OTHER, NO_READING)),
        (GridDown("no answer"), Failure(ErrorType.UNAVAILABLE, "tests.application_errors.GridDown")),
    ],
    ids=["Python's, without its module", "the application's, not classified", "the application's, in its table"],
)
@pytest.mark.parametrize("sdk", sorted(RUNNERS))
@pytest.mark.usefixtures("application_error_classes")
async def test_a_failed_run_names_the_exception_that_left_it(ohmnicall_telemetry, sdk, error, expected):
    with pytest.raises(type(error)):
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            await RUNNERS[sdk](FakeOpenAI())
            raise error
    assert run_failures(ohmnicall_telemetry) == [expected, expected]


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_the_class_is_the_raised_exceptions_not_its_causes(ohmnicall_telemetry, sdk):
    """The category comes from the cause, which the application's exception names; the class is what its caller gets."""
    with pytest.raises(NoReading):
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            raise NoReading from TimeoutError("the station does not answer")
    expected = Failure(ErrorType.TIMEOUT, NO_READING)
    assert run_failures(ohmnicall_telemetry) == [expected, expected]


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_failed_model_call_names_the_clients_exception(ohmnicall_telemetry, sdk):
    with pytest.raises(Exception), telemetry.user_turn_context("alice", "session-1", 1):  # noqa: B017, PT011 - each SDK's own
        await RUNNERS[sdk](FailingOpenAI(SERVER_ERROR_STATUS))
    expected = Failure(ErrorType.UNAVAILABLE, SERVER_ERROR_CLASSES[sdk])
    assert call_failures(ohmnicall_telemetry, SpanName.LLM_CALL, EventName.LLM_CALL_SUMMARY) == [expected, expected]
    assert run_failures(ohmnicall_telemetry) == [expected, expected]


def weather_without_a_reading(city: str) -> str:
    """The weather in a city."""
    raise NoReading("the station does not answer")


def weather_in_an_unknown_city(city: str) -> str:
    """The weather in a city; the tool types its own failure, then raises."""
    telemetry.tool_failed(ErrorType.INVALID_PARAMETERS)
    raise NoReading("unknown city")


async def ask_with_tool(monkeypatch: pytest.MonkeyPatch, sdk: str, tool) -> None:
    """A question answered with this tool, whose exception the SDK raises or answers to the model."""
    monkeypatch.setattr(scenarios, "weather_now", tool)
    with contextlib.suppress(NoReading), telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city="Lyon")))


@pytest.mark.parametrize(
    ("tool", "error_type"),
    [
        (weather_without_a_reading, ErrorType.TOOL),
        (weather_in_an_unknown_city, ErrorType.INVALID_PARAMETERS),
    ],
    ids=["not classified", "typed by the tool"],
)
@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_failed_tool_call_names_what_the_tool_raised(ohmnicall_telemetry, monkeypatch, sdk, tool, error_type):
    """openai-agents keeps only a text of it: @traced_tool gives the class (the OpenAI SDK's tool already has it)."""
    await ask_with_tool(monkeypatch, sdk, tool if sdk == "openai" else telemetry.traced_tool(tool))
    expected = Failure(error_type, NO_READING)
    assert call_failures(ohmnicall_telemetry, SpanName.TOOL_CALL, EventName.TOOL_CALL_SUMMARY) == [expected, expected]


def weather_unknown(city: str) -> str:
    """The weather in a city; a station that does not answer is handled, and the failure reported."""
    with contextlib.suppress(NoReading):
        return weather_without_a_reading(city)
    telemetry.tool_failed(ErrorType.UNAVAILABLE)
    return "unknown"


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_failure_reported_without_raising_names_no_exception(ohmnicall_telemetry, monkeypatch, sdk):
    with APPLICATION_RUNS[sdk]():
        await ask_with_tool(monkeypatch, sdk, weather_unknown)
        telemetry.run_failed(ErrorType.MODEL_BEHAVIOR)
    tool_failure, run_failure = Failure(ErrorType.UNAVAILABLE, None), Failure(ErrorType.MODEL_BEHAVIOR, None)
    assert call_failures(ohmnicall_telemetry, SpanName.TOOL_CALL, EventName.TOOL_CALL_SUMMARY) == [tool_failure] * 2
    assert run_failures(ohmnicall_telemetry) == [run_failure, run_failure]


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_an_interrupted_run_names_no_exception(ohmnicall_telemetry, sdk):
    with pytest.raises(asyncio.CancelledError):
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            await RUNNERS[sdk](FakeOpenAI())
            raise asyncio.CancelledError
    assert run_failures(ohmnicall_telemetry) == [NO_FAILURE, NO_FAILURE]


async def test_the_class_is_never_a_metric_label(ohmnicall_telemetry):
    """Any class can be raised: too many values for a label, which error.type's fixed list is for."""
    with pytest.raises(Exception), telemetry.user_turn_context("alice", "session-1", 1):  # noqa: B017, PT011 - the SDK's own
        await RUNNERS["openai"](FailingOpenAI(SERVER_ERROR_STATUS))
    labels = [
        set(point.attributes or {})
        for resource in ohmnicall_telemetry.metrics.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        for point in metric.data.data_points
    ]
    assert any(ERROR_TYPE in names for names in labels)
    assert not any(EXCEPTION_TYPE in names for names in labels)
