#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A plan step marked done (telemetry.step_done) or given up (telemetry.step_cancelled), whatever the SDK: the mark
has its status on the tool call that marks it, its tool_call.summary event and the run's plan.marks."""

import pytest

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    PLAN_MARKS,
    PLAN_STEP_INDEX,
    PLAN_STEP_MARK_STATUS,
    EventName,
    SpanName,
    StepMarkStatus,
)
from tests.conftest import run_root
from tests.cross_sdk import scenarios
from tests.cross_sdk.scenarios import RUNNERS
from tests.fake_openai import FakeOpenAI, tool_call_message

STEPS = ["Load the grid", "Run the load flow"]  # the plan's text, which never reaches the telemetry
GIVEN_UP_STEP = 2


def plan_then_give_up_step_two(city: str) -> str:
    """A tool that reports the plan, then gives its second step up."""
    telemetry.plan(STEPS, "planner")
    telemetry.step_cancelled(GIVEN_UP_STEP)
    return "The load flow cannot run on this grid."


def plan_then_do_step_one(city: str) -> str:
    """A tool that reports the plan, then marks its first step done."""
    telemetry.plan(STEPS, "planner")
    telemetry.step_done(1)
    return "12 °C"


async def recorded_mark(ohmnicall_telemetry, monkeypatch, sdk, tool):
    """The tool call span, its tool_call.summary event and the run's mark, once the tool ran in the SDK's run."""
    monkeypatch.setattr(scenarios, "weather_now", tool)
    with telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](FakeOpenAI(tool_call_message("weather", city="Lyon")))
    spans = ohmnicall_telemetry.span_list()
    (tool_call,) = [span for span in spans if span.name == SpanName.TOOL_CALL]
    (event,) = ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)
    (mark,) = run_root(spans).attributes[PLAN_MARKS]
    return tool_call, event, mark


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_step_given_up_is_recorded_cancelled(ohmnicall_telemetry, monkeypatch, sdk):
    tool_call, event, mark = await recorded_mark(ohmnicall_telemetry, monkeypatch, sdk, plan_then_give_up_step_two)
    assert tool_call.attributes[PLAN_STEP_INDEX] == GIVEN_UP_STEP
    assert tool_call.attributes[PLAN_STEP_MARK_STATUS] == StepMarkStatus.CANCELLED
    assert event.attributes[PLAN_STEP_MARK_STATUS] == StepMarkStatus.CANCELLED
    assert (mark["plan"], mark["step"], mark["status"]) == (1, GIVEN_UP_STEP, StepMarkStatus.CANCELLED)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_step_marked_done_is_recorded_done(ohmnicall_telemetry, monkeypatch, sdk):
    tool_call, event, mark = await recorded_mark(ohmnicall_telemetry, monkeypatch, sdk, plan_then_do_step_one)
    assert tool_call.attributes[PLAN_STEP_MARK_STATUS] == StepMarkStatus.DONE
    assert event.attributes[PLAN_STEP_MARK_STATUS] == StepMarkStatus.DONE
    assert (mark["plan"], mark["step"], mark["status"]) == (1, 1, StepMarkStatus.DONE)
