#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""@traced_tool in an agent SDK's run: what the decorated function raises types the tool call its SDK fails, and
nothing else. An error the tool handles is not a failure."""

import contextlib

import pytest
from opentelemetry.trace import StatusCode

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    RUN_STATUS,
    RUN_TOOL_ERRORS,
    TOOL_ARGS_HASH,
    ErrorType,
    RunStatus,
    SpanName,
)
from ohmnicall.pydantic_ai import run as pydantic_ai_run
from tests.cross_sdk import scenarios
from tests.cross_sdk.scenarios import RUNNERS
from tests.fake_openai import FakeOpenAI, tool_call_message

AGENT_SDKS = ["openai-agents", "pydantic-ai"]
UNKNOWN_WEATHER = "unknown"


class NoReading(Exception):
    """The tool's own failure, that no table knows."""


@telemetry.traced_tool
def read_station(city: str) -> str:
    """A function the application decorates too, which the tools below call."""
    raise TimeoutError("the station does not answer")


def weather_without_the_station(city: str) -> str:
    """The weather in a city; a station that does not answer is handled."""
    with contextlib.suppress(TimeoutError):
        return read_station(city)
    return UNKNOWN_WEATHER


def weather_failing_after_the_station(city: str) -> str:
    """The weather in a city; a station that does not answer is handled, then the tool fails for its own reason."""
    with contextlib.suppress(TimeoutError):
        return read_station(city)
    raise NoReading


async def ask(sdk: str) -> None:
    with telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city="Lyon")))


def the_tool_call(ohmnicall_telemetry):
    (tool,) = [span for span in ohmnicall_telemetry.span_list() if span.name == SpanName.TOOL_CALL]
    return tool


@pytest.mark.parametrize("sdk", AGENT_SDKS)
async def test_an_error_the_tool_handles_does_not_fail_its_call(ohmnicall_telemetry, monkeypatch, sdk):
    monkeypatch.setattr(scenarios, "weather_now", weather_without_the_station)
    await ask(sdk)
    tool = the_tool_call(ohmnicall_telemetry)
    assert tool.status.status_code is StatusCode.UNSET
    assert ERROR_TYPE not in tool.attributes
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes[RUN_TOOL_ERRORS]) == (RunStatus.OK, 0)


@pytest.mark.parametrize("sdk", AGENT_SDKS)
async def test_a_tool_failing_after_an_error_it_handled_takes_its_own_type(ohmnicall_telemetry, monkeypatch, sdk):
    monkeypatch.setattr(scenarios, "weather_now", telemetry.traced_tool(weather_failing_after_the_station))
    # openai-agents answers a tool's exception to the model; Pydantic AI lets it leave the run.
    with contextlib.suppress(NoReading):
        await ask(sdk)
    assert the_tool_call(ohmnicall_telemetry).attributes[ERROR_TYPE] == ErrorType.TOOL


async def test_pydantic_ai_gives_the_exception_of_a_tool_without_the_decorator(ohmnicall_telemetry, monkeypatch):
    monkeypatch.setattr(scenarios, "weather_now", weather_failing_after_the_station)
    with contextlib.suppress(NoReading):
        await ask("pydantic-ai")
    tool = the_tool_call(ohmnicall_telemetry)
    assert (tool.attributes[ERROR_TYPE], tool.status.description) == (ErrorType.TOOL, NoReading.__name__)


def instructions_without_the_station() -> str:
    """The agent's instructions; a station that does not answer is handled."""
    return f"The weather in Lyon is {weather_without_the_station('Lyon')}."


async def ask_openai_agents_with_these_instructions() -> None:
    agent = scenarios.openai_agents_agent()
    agent.instructions = lambda context, agent: instructions_without_the_station()
    await scenarios.run_openai_agents(FakeOpenAI(), agent=agent)


async def ask_pydantic_ai_with_these_instructions() -> None:
    agent = scenarios.pydantic_ai_agent(FakeOpenAI())
    agent.instructions(instructions_without_the_station)
    with pydantic_ai_run():
        await agent.run(scenarios.QUESTION)


@pytest.mark.parametrize(
    "ask_with_these_instructions",
    [ask_openai_agents_with_these_instructions, ask_pydantic_ai_with_these_instructions],
    ids=AGENT_SDKS,
)
async def test_outside_a_tool_call_the_decorator_records_nothing(ohmnicall_telemetry, ask_with_these_instructions):
    """A decorated function the agent's instructions call: neither its error nor its arguments go to the agent."""
    with telemetry.user_turn_context("alice", "session-1", 1):
        await ask_with_these_instructions()
    spans = ohmnicall_telemetry.span_list()
    assert [span.name for span in spans if {ERROR_TYPE, TOOL_ARGS_HASH} & span.attributes.keys()] == []
    assert all(span.status.status_code is StatusCode.UNSET for span in spans)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK
