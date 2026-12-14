#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0
"""What the package does before setup(), and with the telemetry off: nothing, silently. The package's state
(state.py) starts with these objects; setup() puts in their place the implementations that record (interfaces.py).

Types only for the type checker: those modules import the state, which imports this one."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, override

from .interfaces import (
    AbstractMessageTelemetry,
    AbstractPlanTelemetry,
    AbstractRunTelemetry,
    AbstractToolTelemetry,
    Entered,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .analysis.fingerprint import Fingerprint
    from .api.tools import OwnToolCall
    from .conventions import StepMarkStatus
    from .recording import RunKey


class NoOpMessageTelemetry(AbstractMessageTelemetry):
    """The package not set up: the message is not recorded."""

    @override
    def user_turn(self, user_id: str, session_id: str, turn_index: int) -> AbstractContextManager[None]:
        return nullcontext()

    @override
    def background_turn(self, user_id: str | None, session_id: str | None) -> AbstractContextManager[None]:
        return nullcontext()


class NoOpRunTelemetry(AbstractRunTelemetry):
    """The package not set up: a run() records nothing."""

    @override
    def enter(self, name: str | None) -> Entered:
        return None

    @override
    def exit(self, entered: Entered, exc: BaseException | None) -> None:
        pass

    @override
    def run_failed(self, error_type: Any) -> None:
        pass

    @override
    def mark_interrupted(self, run_key: RunKey) -> None:
        pass


class NoOpPlanTelemetry(AbstractPlanTelemetry):
    """The package not set up: plans and steps are not recorded."""

    @override
    def plan(self, size: int, plan_fingerprint: Fingerprint | None, agent_name: str) -> int | None:
        return None

    @override
    def mark_step(self, caller: str, step_index: int, status: StepMarkStatus, plan: int | None) -> None:
        pass


class NoOpToolTelemetry(AbstractToolTelemetry):
    """The package not set up: tool calls are not recorded."""

    @override
    def tool_failed(self, error_type: Any) -> None:
        pass

    @override
    def annotate_current(self, attributes: dict[str, Any]) -> None:
        pass

    @override
    def retry_current(self) -> None:
        pass

    @override
    def record_arguments(self, arguments: Mapping[str, Any], server: str | None = None) -> None:
        pass

    @override
    def start_own_call(self, name: str) -> OwnToolCall | None:
        return None

    @override
    def end_own_call(self, started: OwnToolCall, arguments: dict, result: Any, error: BaseException | None) -> None:
        pass
