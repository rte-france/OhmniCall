#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A plan and its steps (telemetry.plan / step_done / step_cancelled) through openai-agents: recorded as the
application reports them, never corrected. A planner hands a plan over to an executor, which works, marks its steps
(done or given up) and may revise it."""

import pytest
from agents import Agent, Runner, function_tool, handoff
from pydantic import BaseModel

import ohmnicall as telemetry
from ohmnicall import openai_agents
from ohmnicall._core.analysis.fingerprint import plan_hash
from ohmnicall._core.conventions import (
    GEN_AI_TOOL_NAME,
    PLAN_ANOMALIES,
    PLAN_COUNT,
    PLAN_HASH,
    PLAN_MARKS,
    PLAN_NUMBER,
    PLAN_PLANNER,
    PLAN_PLANS,
    PLAN_STATUS,
    PLAN_STEP_INDEX,
    PLAN_STEP_MARK_STATUS,
    PLAN_STEPS,
    PLAN_TRAILING_TOOLS,
    TOOL_QUALIFIED_NAME,
    EventName,
    PlanAnomaly,
    PlanStatus,
    SpanName,
    StepMarkStatus,
)
from tests.conftest import run_root
from tests.fake_openai import FakeOpenAI, answer_message, tool_call_message
from tests.openai_agents.served import run_config

PLANNER, EXECUTOR = "planner", "executor"
STEP = "Step"  # the plans' text, which never reaches the telemetry


class ToolUnavailableError(RuntimeError):
    """An exception of the application's: a failed tool call."""


class PlanInput(BaseModel):
    """The plan handed to the executor (None: no plan sent)."""

    plan: list[str] | None = None


async def on_plan(context, input_data: PlanInput) -> None:
    if input_data.plan is not None:
        telemetry.plan(input_data.plan, PLANNER)


@function_tool
def mark_step_done(step: int) -> str:
    """Mark a step of the plan done."""
    telemetry.step_done(step)
    return "ok"


@function_tool
def cancel_step(step: int) -> str:
    """Give a step of the plan up: it cannot be done."""
    telemetry.step_cancelled(step)
    return "ok"


@function_tool
def first_plan_step_cancelled() -> str:
    """An agent still on plan 1 gives its step 2 up after plan 2 was reported: the application names the plan."""
    telemetry.step_cancelled(2, plan=1)
    return "ok"


@function_tool
def revise_plan(steps: list[str]) -> str:
    """Replace the plan (the executor's tool)."""
    telemetry.plan(steps, EXECUTOR)
    return "ok"


@function_tool
def first_plan_step() -> str:
    """An agent still on plan 1 marks its step 2 after plan 2 was reported: the application names the plan."""
    telemetry.step_done(2, plan=1)
    return "ok"


@function_tool
@telemetry.traced_tool
def work(fail: bool) -> str:
    """A step's work."""
    if fail:
        raise ToolUnavailableError("down")
    return "ok"


def steps(count: int) -> list[str]:
    return [f"{STEP} {index}" for index in range(1, count + 1)]


def mark(step: int):
    return tool_call_message("mark_step_done", step=step)


def cancel(step: int):
    return tool_call_message("cancel_step", step=step)


def replan(count: int):
    return tool_call_message("revise_plan", steps=steps(count))


def working(fail: bool = False):
    return tool_call_message("work", fail=fail)


async def study(plan: int | None, *calls) -> None:
    """The planner hands over a plan of that many steps (None: no plan), then the executor makes the calls, one per
    model call, and answers."""
    handover = tool_call_message(f"transfer_to_{EXECUTOR}", **({} if plan is None else {"plan": steps(plan)}))
    server = FakeOpenAI(handover, *calls, answer_message("Study done."))
    executor = Agent(
        name=EXECUTOR,
        tools=[mark_step_done, cancel_step, revise_plan, first_plan_step, first_plan_step_cancelled, work],
    )
    planner = Agent(name=PLANNER, handoffs=[handoff(executor, on_handoff=on_plan, input_type=PlanInput)])
    telemetry.user_turn_context("alice", "session-1", 1)
    with openai_agents.run():
        await Runner.run(planner, "Study the network.", run_config=run_config(server))


def plain(value):
    """Attribute values as the SDK keeps them (tuples, read-only mappings) as lists and dicts."""
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if hasattr(value, "items"):
        return {key: plain(item) for key, item in value.items()}
    return value


def plan_of(ohmnicall_telemetry) -> tuple[dict, dict]:
    """The plan.* attributes of the agent_run span and of the summary event."""
    root = run_root(ohmnicall_telemetry.span_list())
    (summary,) = ohmnicall_telemetry.summaries()

    def pick(attributes) -> dict:
        return {key: plain(value) for key, value in attributes.items() if key.startswith("plan.")}

    return pick(root.attributes), pick(summary.attributes)


def calls(ohmnicall_telemetry, tool: str) -> list:
    """The spans of one tool's calls, in order."""
    spans = [s for s in ohmnicall_telemetry.span_list() if s.attributes.get(GEN_AI_TOOL_NAME) == tool]
    return sorted(spans, key=lambda s: s.start_time)


@pytest.mark.parametrize(
    "plan, calls_made, plans, marks",
    # plans: (steps, declared by); marks: (plan, step), in order
    [
        pytest.param(3, [mark(1), mark(2), mark(3)], [(3, PLANNER)], [(1, 1), (1, 2), (1, 3)], id="followed"),
        pytest.param(4, [mark(1)], [(4, PLANNER)], [(1, 1)], id="unfinished"),
        pytest.param(2, [mark(1), mark(1), mark(2)], [(2, PLANNER)], [(1, 1), (1, 1), (1, 2)], id="marked twice"),
        pytest.param(2, [mark(1), mark(5)], [(2, PLANNER)], [(1, 1), (1, 5)], id="out of the plan"),
        pytest.param(0, [mark(1)], [(0, PLANNER)], [(1, 1)], id="empty plan"),
        pytest.param(
            3,
            [mark(1), replan(2), mark(1), mark(2)],
            [(3, PLANNER), (2, EXECUTOR)],
            [(1, 1), (2, 1), (2, 2)],
            id="second plan",
        ),
        pytest.param(
            3,
            [mark(1), replan(2), tool_call_message("first_plan_step"), mark(1), mark(2)],
            [(3, PLANNER), (2, EXECUTOR)],
            [(1, 1), (1, 2), (2, 1), (2, 2)],
            id="concurrent agents",
        ),
        pytest.param(2, [], [(2, PLANNER)], [], id="no step marked"),
    ],
)
async def test_the_plan_is_recorded_as_reported(ohmnicall_telemetry, plan, calls_made, plans, marks):
    await study(plan, *calls_made)
    on_span, in_summary = plan_of(ohmnicall_telemetry)
    assert on_span == in_summary
    assert [(p["steps"], p["declared_by"]) for p in on_span[PLAN_PLANS]] == plans
    assert [(m["plan"], m["step"]) for m in on_span.get(PLAN_MARKS, [])] == marks


DONE, CANCELLED = StepMarkStatus.DONE, StepMarkStatus.CANCELLED


@pytest.mark.parametrize(
    "plan, calls_made, plans, marks",
    # plans: (steps, declared by); marks: (plan, step, status), in order
    [
        pytest.param(
            3,
            [mark(1), cancel(2), mark(3)],
            [(3, PLANNER)],
            [(1, 1, DONE), (1, 2, CANCELLED), (1, 3, DONE)],
            id="a step given up",
        ),
        pytest.param(
            2,
            [cancel(1), cancel(2)],
            [(2, PLANNER)],
            [(1, 1, CANCELLED), (1, 2, CANCELLED)],
            id="the whole plan given up",
        ),
        pytest.param(
            2,
            [cancel(1), mark(1), mark(2)],
            [(2, PLANNER)],
            [(1, 1, CANCELLED), (1, 1, DONE), (1, 2, DONE)],
            id="given up then done",
        ),
        pytest.param(
            3,
            [mark(1), cancel(2), replan(2), mark(1), mark(2)],
            [(3, PLANNER), (2, EXECUTOR)],
            [(1, 1, DONE), (1, 2, CANCELLED), (2, 1, DONE), (2, 2, DONE)],
            id="a plan replaced after a step given up",
        ),
        pytest.param(
            3,
            [mark(1), replan(2), cancel(1), cancel(2), replan(1), mark(1)],
            [(3, PLANNER), (2, EXECUTOR), (1, EXECUTOR)],
            [(1, 1, DONE), (2, 1, CANCELLED), (2, 2, CANCELLED), (3, 1, DONE)],
            id="three plans, the second given up",
        ),
        pytest.param(2, [mark(1), cancel(7)], [(2, PLANNER)], [(1, 1, DONE), (1, 7, CANCELLED)], id="out of the plan"),
        pytest.param(
            3,
            [mark(1), replan(2), tool_call_message("first_plan_step_cancelled"), mark(1), cancel(2)],
            [(3, PLANNER), (2, EXECUTOR)],
            [(1, 1, DONE), (1, 2, CANCELLED), (2, 1, DONE), (2, 2, CANCELLED)],
            id="concurrent agents",
        ),
        pytest.param(None, [cancel(1), mark(2)], [], [(0, 1, CANCELLED), (0, 2, DONE)], id="without a plan"),
    ],
)
async def test_steps_given_up_are_recorded_as_reported(ohmnicall_telemetry, plan, calls_made, plans, marks):
    await study(plan, *calls_made)
    on_span, in_summary = plan_of(ohmnicall_telemetry)
    assert on_span == in_summary
    assert [(p["steps"], p["declared_by"]) for p in on_span.get(PLAN_PLANS, [])] == plans
    assert [(m["plan"], m["step"], m["status"]) for m in on_span[PLAN_MARKS]] == marks


NOT_FINISHED, EXTRA_MARKS = PlanAnomaly.NOT_FINISHED, PlanAnomaly.EXTRA_MARKS


@pytest.mark.parametrize(
    "plan, calls_made, anomalies, count, planner",
    # anomalies: those of the last plan, in PlanAnomaly's order; none: respected
    [
        pytest.param(3, [mark(1), mark(2), mark(3)], [], 1, PLANNER, id="followed"),
        pytest.param(4, [mark(1)], [NOT_FINISHED], 1, PLANNER, id="unfinished"),
        pytest.param(2, [], [NOT_FINISHED], 1, PLANNER, id="no step marked"),
        pytest.param(2, [mark(1), mark(1), mark(2)], [EXTRA_MARKS], 1, PLANNER, id="marked twice"),
        pytest.param(2, [mark(1), mark(5)], [NOT_FINISHED, EXTRA_MARKS], 1, PLANNER, id="out of the plan"),
        pytest.param(0, [mark(1)], [PlanAnomaly.EMPTY_PLAN, EXTRA_MARKS], 1, PLANNER, id="empty plan"),
        pytest.param(3, [mark(1), cancel(2), mark(3)], [PlanAnomaly.CANCELLED_STEPS], 1, PLANNER, id="a step given up"),
        pytest.param(2, [cancel(1), mark(1), mark(2)], [EXTRA_MARKS], 1, PLANNER, id="given up then done"),
        pytest.param(3, [mark(1), replan(2), mark(1), mark(2)], [], 2, EXECUTOR, id="replanned, the last followed"),
        pytest.param(2, [mark(1), mark(2), replan(3), mark(1)], [NOT_FINISHED], 2, EXECUTOR, id="only the last judged"),
        pytest.param(
            3,
            [mark(1), replan(2), cancel(1), cancel(2), replan(1), mark(1)],
            [],
            3,
            EXECUTOR,
            id="three plans, the second given up",
        ),
        pytest.param(None, [cancel(1), mark(2)], [PlanAnomaly.STEPS_WITHOUT_PLAN], 0, None, id="steps without a plan"),
    ],
)
async def test_the_last_plan_is_judged_once(ohmnicall_telemetry, plan, calls_made, anomalies, count, planner):
    await study(plan, *calls_made)
    on_span, in_summary = plan_of(ohmnicall_telemetry)
    assert on_span == in_summary
    expected = PlanStatus.ANOMALOUS if anomalies else PlanStatus.RESPECTED
    assert (on_span[PLAN_STATUS], on_span.get(PLAN_ANOMALIES, [])) == (expected, anomalies)
    assert (on_span[PLAN_COUNT], on_span.get(PLAN_PLANNER)) == (count, planner)


async def test_a_step_given_up_has_its_work_and_each_mark_its_status(ohmnicall_telemetry):
    # Step 1: one call, given up; step 2: one failed call, done.
    await study(2, working(), cancel(1), working(fail=True), mark(2))
    on_span, _ = plan_of(ohmnicall_telemetry)
    work_tool = "tool.work"
    assert [(m["status"], m["tools"], m["errors"]) for m in on_span[PLAN_MARKS]] == [
        (CANCELLED, [work_tool], []),
        (DONE, [work_tool], [work_tool]),
    ]
    (cancelling,) = calls(ohmnicall_telemetry, "cancel_step")
    (marking,) = calls(ohmnicall_telemetry, "mark_step_done")
    assert (cancelling.attributes[PLAN_STEP_INDEX], cancelling.attributes[PLAN_STEP_MARK_STATUS]) == (1, CANCELLED)
    assert (marking.attributes[PLAN_STEP_INDEX], marking.attributes[PLAN_STEP_MARK_STATUS]) == (2, DONE)
    events = ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)
    assert [e.attributes.get(PLAN_STEP_MARK_STATUS) for e in events] == [None, CANCELLED, None, DONE]
    assert PLAN_STEP_MARK_STATUS not in calls(ohmnicall_telemetry, "work")[0].attributes


async def test_steps_marked_without_a_plan(ohmnicall_telemetry):
    await study(None, mark(1), mark(2))
    on_span, in_summary = plan_of(ohmnicall_telemetry)
    assert on_span == in_summary
    assert PLAN_PLANS not in on_span and PLAN_TRAILING_TOOLS not in on_span
    assert [(m["plan"], m["step"], m["tools"]) for m in on_span[PLAN_MARKS]] == [(0, 1, []), (0, 2, [])]


async def test_the_work_of_steps_marked_without_a_plan(ohmnicall_telemetry):
    await study(None, working(), mark(1), working(), working(fail=True), mark(2))
    on_span, _ = plan_of(ohmnicall_telemetry)
    work_tool = "tool.work"
    assert [(m["tools"], m["errors"]) for m in on_span[PLAN_MARKS]] == [
        ([work_tool], []),
        ([work_tool, work_tool], [work_tool]),
    ]


async def test_the_work_and_time_of_each_step(ohmnicall_telemetry):
    # Step 1: one call; step 2: two, one failed; step 3: none (marked without work); then one more.
    await study(3, working(), mark(1), working(), working(fail=True), mark(2), mark(3), working())
    on_span, in_summary = plan_of(ohmnicall_telemetry)
    assert on_span == in_summary
    marks = on_span[PLAN_MARKS]
    work_tool = "tool.work"
    assert [(m["tools"], m["errors"]) for m in marks] == [
        ([work_tool], []),
        ([work_tool, work_tool], [work_tool]),
        ([], []),
    ]
    assert all(m["duration_s"] >= 0 for m in marks)
    assert on_span[PLAN_TRAILING_TOOLS] == 1
    assert on_span[PLAN_PLANS][0]["after_s"] >= 0


async def test_each_plan_has_a_fingerprint_never_its_text(ohmnicall_telemetry):
    await study(2, mark(1), replan(2), mark(1), mark(2))  # the same steps again
    on_span, _ = plan_of(ohmnicall_telemetry)
    fingerprint = plan_hash(steps(2))
    assert [p["hash"] for p in on_span[PLAN_PLANS]] == [fingerprint, fingerprint]
    (handoff_span,) = [s for s in ohmnicall_telemetry.span_list() if s.name == SpanName.HANDOFF]
    assert handoff_span.attributes[PLAN_HASH] == fingerprint
    exported = [str(plain(v)) for s in ohmnicall_telemetry.span_list() for v in s.attributes.values()]
    exported += [
        str(plain(v)) for e in ohmnicall_telemetry.logs.get_finished_logs() for v in e.log_record.attributes.values()
    ]
    assert not any(STEP in value for value in exported)


async def test_no_plan_no_plan_attributes(ohmnicall_telemetry):
    await study(None)
    on_span, in_summary = plan_of(ohmnicall_telemetry)
    assert on_span == in_summary == {}


async def test_the_plans_and_each_marked_step_carry_their_number(ohmnicall_telemetry):
    await study(3, mark(1), mark(2), replan(2), mark(2))
    (handoff_span,) = [s for s in ohmnicall_telemetry.span_list() if s.name == SpanName.HANDOFF]
    assert (handoff_span.attributes[PLAN_NUMBER], handoff_span.attributes[PLAN_STEPS]) == (1, 3)
    (revision,) = calls(ohmnicall_telemetry, "revise_plan")
    assert (revision.attributes[PLAN_NUMBER], revision.attributes[PLAN_STEPS]) == (2, 2)
    marked = [
        (s.attributes[PLAN_NUMBER], s.attributes[PLAN_STEP_INDEX]) for s in calls(ohmnicall_telemetry, "mark_step_done")
    ]
    assert marked == [(1, 1), (1, 2), (2, 2)]


async def test_every_tool_call_carries_its_plan(ohmnicall_telemetry):
    await study(None, working())  # a run without a plan
    assert [e.attributes[PLAN_NUMBER] for e in ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)] == [0]
    ohmnicall_telemetry.clear()
    # The latest plan when the call starts; revise_plan belongs to the plan it reports.
    await study(3, working(), mark(1), replan(2), working(), mark(1))
    events = [
        (e.attributes[TOOL_QUALIFIED_NAME], e.attributes[PLAN_NUMBER], e.attributes.get(PLAN_STEP_INDEX))
        for e in ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)
    ]
    assert events == [
        ("tool.work", 1, None),
        ("tool.mark_step_done", 1, 1),
        ("tool.revise_plan", 2, None),
        ("tool.work", 2, None),
        ("tool.mark_step_done", 2, 1),
    ]
    tools = sorted(
        (s for s in ohmnicall_telemetry.span_list() if GEN_AI_TOOL_NAME in s.attributes), key=lambda s: s.start_time
    )
    assert [s.attributes[PLAN_NUMBER] for s in tools] == [1, 1, 2, 2, 2]
