#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A tool that catches its own error and answers the model with a text, whatever the SDK: telemetry.tool_failed
marks the call failed, with its error type; the run goes on and stays ok."""

import asyncio
import contextlib
import logging

import pytest

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    RUN_STATUS,
    RUN_TOOL_ERRORS,
    TOOL_QUALIFIED_NAME,
    ErrorType,
    RunStatus,
    SpanName,
)
from ohmnicall.openai import run
from tests.cross_sdk import scenarios
from tests.cross_sdk.scenarios import RUNNERS
from tests.fake_openai import FakeOpenAI, tool_call_message

UNKNOWN_CITY = "Atlantis"


def weather_or_error_text(city: str) -> str:
    """The weather in a city; an unknown city is answered as text, without raising."""
    if city == UNKNOWN_CITY:
        telemetry.tool_failed(ErrorType.INVALID_PARAMETERS)
        return f"Error: {city!r} is not a known city."
    return "12 °C"


def tool_calls(ohmnicall_telemetry):
    return [span for span in ohmnicall_telemetry.span_list() if span.name == SpanName.TOOL_CALL]


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_tool_that_answers_its_failure_as_text_is_a_failed_call(ohmnicall_telemetry, monkeypatch, sdk):
    monkeypatch.setattr(scenarios, "weather_now", weather_or_error_text)
    with telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city=UNKNOWN_CITY)))
    (tool,) = tool_calls(ohmnicall_telemetry)
    assert tool.attributes[ERROR_TYPE] == ErrorType.INVALID_PARAMETERS
    assert tool.status.status_code.name == "ERROR"
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK
    assert summary.attributes[RUN_TOOL_ERRORS] == 1


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_tool_that_succeeds_has_no_error(ohmnicall_telemetry, monkeypatch, sdk):
    monkeypatch.setattr(scenarios, "weather_now", weather_or_error_text)
    with telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city="Lyon")))
    (tool,) = tool_calls(ohmnicall_telemetry)
    assert ERROR_TYPE not in tool.attributes


class ToolRefused(Exception):
    """An application's generic tool failure, raised for several reasons."""


def weather_or_quota_refusal(city: str) -> str:
    """The weather in a city; past the application's quota, the call is refused with the generic exception."""
    telemetry.tool_failed(ErrorType.RATE_LIMITED)
    raise ToolRefused("too many weather requests")


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_tool_failed_before_raising_gives_the_type_over_the_exceptions(ohmnicall_telemetry, monkeypatch, sdk):
    monkeypatch.setattr(scenarios, "weather_now", weather_or_quota_refusal)
    # openai-agents answers a tool's exception to the model; the other libraries let it leave the run.
    with contextlib.suppress(ToolRefused), telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city="Lyon")))
    (tool,) = tool_calls(ohmnicall_telemetry)
    assert tool.attributes[ERROR_TYPE] == ErrorType.RATE_LIMITED
    assert tool.status.status_code.name == "ERROR"


def weather_failed_twice_then_refused(city: str) -> str:
    """The weather in a city; the tool reports two failures, then raises the generic exception."""
    telemetry.tool_failed(ErrorType.INVALID_PARAMETERS)
    telemetry.tool_failed(ErrorType.RATE_LIMITED)
    raise ToolRefused("too many weather requests")


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_the_last_tool_failed_before_raising_gives_the_type(ohmnicall_telemetry, monkeypatch, sdk):
    monkeypatch.setattr(scenarios, "weather_now", weather_failed_twice_then_refused)
    # openai-agents answers a tool's exception to the model; the other libraries let it leave the run.
    with contextlib.suppress(ToolRefused), telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city="Lyon")))
    (tool,) = tool_calls(ohmnicall_telemetry)
    assert tool.attributes[ERROR_TYPE] == ErrorType.RATE_LIMITED


async def test_a_failed_call_left_behind_is_abandoned(ohmnicall_telemetry):
    """The run ends while the tool, which has reported a failure, is still at work: its call never ended."""
    never = asyncio.Event()

    @telemetry.traced_tool
    async def slow_weather() -> str:
        telemetry.tool_failed(ErrorType.INVALID_PARAMETERS)
        await never.wait()
        return "12 °C"

    with run(scenarios.AGENT):
        left_behind = asyncio.create_task(slow_weather())
        await asyncio.sleep(0)
    left_behind.cancel()
    (tool,) = tool_calls(ohmnicall_telemetry)
    assert tool.attributes[ERROR_TYPE] == ErrorType.ABANDONED
    assert tool.attributes[TOOL_QUALIFIED_NAME] == "tool.slow_weather"


async def test_outside_a_tool_call_nothing_is_recorded_and_it_is_a_telemetry_issue(ohmnicall_telemetry, caplog):
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context("alice", "session-1", 1), run(scenarios.AGENT):
        telemetry.tool_failed(ErrorType.INVALID_PARAMETERS)  # in the run, not in a tool
    assert "tool_failed() outside a tool call" in caplog.text
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK
    assert all(ERROR_TYPE not in span.attributes for span in ohmnicall_telemetry.span_list())


async def test_a_value_outside_error_type_is_a_tool_error_and_a_telemetry_issue(
    ohmnicall_telemetry, monkeypatch, caplog
):
    def answer_with_a_wrong_type(city: str) -> str:
        telemetry.tool_failed("not found")  # pyright: ignore[reportArgumentType]: what is tested
        return "Error: not found."

    monkeypatch.setattr(scenarios, "weather_now", answer_with_a_wrong_type)
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS["openai"](FakeOpenAI(tool_call_message("weather", city="Lyon")))
    (tool,) = tool_calls(ohmnicall_telemetry)
    assert tool.attributes[ERROR_TYPE] == ErrorType.TOOL
    assert "not an ErrorType" in caplog.text
