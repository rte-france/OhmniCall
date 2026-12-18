#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The plans the application reports (telemetry.plan / step_done / step_cancelled), kept as reported, unchecked."""

from opentelemetry.util.types import AttributeValue

from ..analysis.fingerprint import Fingerprint
from ..conventions import (
    PLAN_ANOMALIES,
    PLAN_COUNT,
    PLAN_MARKS,
    PLAN_PLANNER,
    PLAN_PLANS,
    PLAN_STATUS,
    PLAN_TRAILING_TOOLS,
    PlanAnomaly,
    PlanStatus,
    SpanName,
    StepMarkStatus,
)
from .state import Mark, OpenSpan, Plan, RunState, WorkStart


def add_plan(
    state: RunState,
    span: OpenSpan | None,
    steps: int,
    fingerprint: Fingerprint,
    agent_name: str,
    now: int,
) -> int:
    """A plan of `steps` steps created by `agent_name`, reported on the current span. Returns its number in the
    run (1, 2...)."""
    state.plans.append(Plan(steps, agent_name, fingerprint, now))
    number = len(state.plans)
    state.work_starts[number] = WorkStart(len(state.tool_ends), now)
    if span is not None:
        span.is_plan_report = True
        if span.kind == SpanName.TOOL_CALL:  # a tool that replaces the plan
            span.plan_number = number
    return number


def add_step(
    state: RunState,
    span: OpenSpan | None,
    step_index: int,
    status: StepMarkStatus,
    plan: int | None,
    now: int,
) -> int:
    """A step marked done or cancelled for `plan` (default: the run's latest plan at that moment), with its work:
    the tool calls of the marking agent since the previous step of the plan, or since the plan.
    Returns the plan's number."""
    plan = len(state.plans) if plan is None else plan
    agent = span.agent_name if span else None
    run_start = state.root.start_ns if state.root is not None else now
    start = state.work_starts.get(plan, WorkStart(0, run_start))
    work = [t for t in state.tool_ends[start.tool_rank :] if agent is None or t.agent == agent]
    state.marks.append(
        Mark(
            plan,
            step_index,
            status,
            [t.name for t in work],
            [t.name for t in work if t.error],
            (now - start.time_ns) / 1e9,
        )
    )
    state.work_starts[plan] = WorkStart(len(state.tool_ends), now)
    if span is not None:
        span.is_plan_report = True
        span.plan_number, span.step_index, span.step_mark_status = plan, step_index, status
    return plan


def plan_attributes(state: RunState, run_start_ns: int) -> dict[str, AttributeValue]:
    """The plan of the run, for agent_run and the summary; nothing if the app reported none."""
    if not state.plans and not state.marks:
        return {}
    count = len(state.plans)
    plans = [
        {
            "steps": plan.steps,
            "declared_by": plan.agent_name,
            "hash": plan.fingerprint,
            "after_s": round((plan.reported_ns - run_start_ns) / 1e9, 3),
        }
        for plan in state.plans
    ]
    marks = [
        {
            "plan": m.plan,
            "step": m.step,
            "status": m.status.value,
            "tools": m.tools,
            "errors": m.errors,
            "duration_s": round(m.duration_s, 3),
        }
        for m in state.marks
    ]
    trailing = None
    if count:  # the work after the last plan's last step, or after the plan if none was marked
        trailing = len(state.tool_ends) - state.work_starts[count].tool_rank
    anomalies = plan_anomalies([plan.steps for plan in state.plans], state.marks)
    return {
        PLAN_PLANS: plans or None,
        PLAN_MARKS: marks or None,
        PLAN_TRAILING_TOOLS: trailing,
        PLAN_COUNT: count,
        PLAN_PLANNER: state.plans[-1].agent_name if count else None,
        PLAN_STATUS: (PlanStatus.ANOMALOUS if anomalies else PlanStatus.RESPECTED).value,
        PLAN_ANOMALIES: [anomaly.value for anomaly in anomalies] or None,
    }


def plan_anomalies(plan_sizes: list[int], marks: list[Mark]) -> list[PlanAnomaly]:
    """What departs from the message's last plan (`plan_sizes`: the steps of each plan, in order), given the marks as
    recorded; none: the plan is respected. A step given up then done counts as done."""
    count = len(plan_sizes)
    planned = plan_sizes[-1] if count else 0
    on_last = [m for m in marks if count and m.plan == count]
    in_plan = [m for m in on_last if 1 <= m.step <= planned]
    closed = {m.step for m in in_plan}
    done = {m.step for m in in_plan if m.status == StepMarkStatus.DONE}
    found = {
        PlanAnomaly.STEPS_WITHOUT_PLAN: any(not 1 <= m.plan <= count for m in marks),
        PlanAnomaly.EMPTY_PLAN: count > 0 and planned == 0,
        PlanAnomaly.NOT_FINISHED: count > 0 and len(closed) < planned,
        PlanAnomaly.CANCELLED_STEPS: len(closed) > len(done),
        PlanAnomaly.EXTRA_MARKS: len(on_last) > len(closed),
    }
    return [anomaly for anomaly, present in found.items() if present]
