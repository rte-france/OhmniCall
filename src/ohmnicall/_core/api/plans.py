#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The plans: the plan the application reports in a run (plan()) and its steps done or given up (step_done(),
step_cancelled()). Recorded as reported, never checked: the dashboards show what is odd (plan.* attributes,
docs/convention.md).

Each function hands the call to the package's state (AbstractPlanTelemetry, interfaces.py): NoOpPlanTelemetry
(no_op.py), which does nothing, until setup() puts PlanTelemetry in its place. The run each call belongs to is the
current span's (_core/current_span.py).
"""

from collections.abc import Sequence
from typing import override

from ..analysis.fingerprint import plan_hash
from ..conventions import StepMarkStatus
from ..current_span import current_span
from ..interfaces import AbstractPlanTelemetry
from ..logger import logger
from ..recording import Recorder
from ..state import get_global_state
from ..util.guard import telemetry_guard


class PlanTelemetry(AbstractPlanTelemetry):
    """The package set up: each plan and step is recorded through the recorder."""

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def plan(self, steps: Sequence[str], agent_name: str) -> int | None:
        found = current_span()
        if found is None:
            logger.issue("plan() outside a run: nothing recorded")
            return None
        number = None
        with telemetry_guard("plan()"):
            try:
                texts = [steps] if isinstance(steps, str) else [str(step) for step in steps]
            except TypeError:  # None, a number
                logger.issue("plan(): the steps are not a list: nothing recorded")
                return None
            number = self._recorder.record_plan(found, len(texts), plan_hash(texts), agent_name)
        return number

    @override
    def mark_step(self, caller: str, step_index: int, status: StepMarkStatus, plan: int | None) -> None:
        found = current_span()
        if found is None:
            logger.issue("%s outside a run: nothing recorded", caller)
            return
        if type(step_index) is not int:
            logger.issue("%s: the step index is not an int: nothing recorded", caller)
            return
        with telemetry_guard(caller):
            self._recorder.record_step(found, step_index, status, plan)


def plan(steps: Sequence[str], agent_name: str) -> int | None:
    """Report a plan handed over in the current run: call it where the plan is handed over (the
    handoff's on_handoff, the tool that replaces the plan, or the application's code that receives a planner's
    output). `steps`: the texts of the plan's steps (only their number and a fingerprint are recorded, never the
    texts). `agent_name`: the agent that created the plan, as named in its SDK (plan.planner).

    Returns the plan's number in the run (1, 2...; None outside a run): when agents may still work
    on a plan once a newer one is reported (concurrent agents), keep it with the plan and pass it to
    step_done. Recorded as is, like step_done: a second plan, an empty plan or a step outside the
    plan stays visible in the dashboards (plan.* attributes, docs/convention.md). Steps that are not a list are not
    recorded: a telemetry issue."""
    return get_global_state().plans.plan(steps, agent_name)


def step_done(step_index: int, plan: int | None = None) -> None:
    """Report that the step `step_index` (as numbered in its plan) is done. Call it where the step is marked done (the
    tool the agent uses, or the application's code that receives the mark). `plan`: the number plan() returned for
    that plan, kept by the app (never asked of the model); by default the run's latest plan at that moment. Never
    checked: repeated or out-of-plan steps are kept. A step index that is not an int is not recorded: a
    telemetry issue."""
    get_global_state().plans.mark_step("step_done()", step_index, StepMarkStatus.DONE, plan)


def step_cancelled(step_index: int, plan: int | None = None) -> None:
    """Report that the step `step_index` (as numbered in its plan) is given up: the agent says it cannot be done.
    Call it where the step is given up (the tool, or the application's code that receives it). `plan`: as for
    step_done. Never checked, like step_done."""
    get_global_state().plans.mark_step("step_cancelled()", step_index, StepMarkStatus.CANCELLED, plan)
