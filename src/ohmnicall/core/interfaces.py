#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0
"""What the application's calls go to, whether the package is set up or not: one interface per notion, from the
message down to the tool call. Each has two implementations: one that does nothing (no_op.py), in the package's state
(state.py) until setup() puts in its place the one that records, in its notion's module: MessageTelemetry
(api/messages.py), RunTelemetry (api/runs.py), PlanTelemetry (api/plans.py), ToolTelemetry (api/tools.py).

Types only for the type checker: those modules import the state, which imports this one."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from contextlib import AbstractContextManager
    from contextvars import Token

    from .analysis.fingerprint import Fingerprint
    from .api.current_span import OwnRun
    from .api.tools import OwnToolCall
    from .conventions import StepMarkStatus
    from .recording import RunKey

# A run entered: the run marked and what puts the previous one back; None: no run of its own.
type Entered = tuple[OwnRun, Token[OwnRun | None]] | None


class AbstractMessageTelemetry(ABC):
    """The message the application handles (user_turn_context(), background_turn_context(), api/messages.py)."""

    @abstractmethod
    def user_turn(self, user_id: str, session_id: str, turn_index: int) -> AbstractContextManager[None]: ...

    @abstractmethod
    def background_turn(self, user_id: str | None, session_id: str | None) -> AbstractContextManager[None]: ...


class AbstractRunTelemetry(ABC):
    """The runs (run(), run_failed(), api/runs.py)."""

    @abstractmethod
    def enter(self, name: str | None) -> Entered: ...

    @abstractmethod
    def exit(self, entered: Entered, exc: BaseException | None) -> None: ...

    @abstractmethod
    def run_failed(self, error_type: Any) -> None: ...

    @abstractmethod
    def mark_interrupted(self, run_key: RunKey) -> None: ...


class AbstractPlanTelemetry(ABC):
    """The plans and their steps (plan(), step_done(), step_cancelled(), api/plans.py)."""

    @abstractmethod
    def plan(self, size: int, plan_fingerprint: Fingerprint | None, agent_name: str) -> int | None: ...

    @abstractmethod
    def mark_step(self, caller: str, step_index: int, status: StepMarkStatus, plan: int | None) -> None: ...


class AbstractToolTelemetry(ABC):
    """The tool calls (@traced_tool, tool_failed(), api/tools.py)."""

    @abstractmethod
    def tool_failed(self, error_type: Any) -> None: ...

    @abstractmethod
    def annotate_current(self, attributes: dict[str, Any]) -> None: ...

    @abstractmethod
    def retry_current(self) -> None: ...

    @abstractmethod
    def record_arguments(self, arguments: Mapping[str, Any], server: str | None = None) -> None: ...

    @abstractmethod
    def start_own_call(self, name: str) -> OwnToolCall | None: ...

    @abstractmethod
    def end_own_call(self, started: OwnToolCall, arguments: dict, result: Any, error: BaseException | None) -> None: ...
