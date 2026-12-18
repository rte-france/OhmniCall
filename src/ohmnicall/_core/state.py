#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's state: everything setup() sets, in one object that the modules read at each call
(get_global_state()). The package's pytest fixtures put a copy in place around each test (set_global_state()).

Types only for the type checker: the modules that read the state import this one, so it imports none of them."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from .conventions import ErrorType
from .interfaces import AbstractMessageTelemetry, AbstractPlanTelemetry, AbstractRunTelemetry, AbstractToolTelemetry
from .no_op import NoOpMessageTelemetry, NoOpPlanTelemetry, NoOpRunTelemetry, NoOpToolTelemetry

if TYPE_CHECKING:
    from opentelemetry.logs import Logger
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.trace import TracerProvider

    from .recording import Recorder
    from .setup.config import TelemetryConfig


@dataclasses.dataclass(frozen=True)
class Started:
    """The telemetry setup() started: its configuration, OpenTelemetry's providers, what records."""

    config: TelemetryConfig
    tracer_provider: TracerProvider
    meter_provider: MeterProvider
    logger_provider: LoggerProvider
    recorder: Recorder
    # The active adapters, by their SDK's name.
    adapters: tuple[str, ...] = ()


@dataclasses.dataclass
class PackageState:
    """What setup() sets. Before it, and with the telemetry off, nothing is started."""

    started: Started | None = None
    # What the application's calls go to: objects that do nothing until setup() puts the ones that record.
    messages: AbstractMessageTelemetry = dataclasses.field(default_factory=NoOpMessageTelemetry)  # api/messages.py
    runs: AbstractRunTelemetry = dataclasses.field(default_factory=NoOpRunTelemetry)  # api/runs.py
    plans: AbstractPlanTelemetry = dataclasses.field(default_factory=NoOpPlanTelemetry)  # api/plans.py
    tools: AbstractToolTelemetry = dataclasses.field(default_factory=NoOpToolTelemetry)  # api/tools.py
    run_context_types: tuple[type, ...] = ()  # tool arguments that are an SDK's run context, never hashed
    # The exception classes by error type: the application's table, the active adapters' (errors/classes.py).
    application_error_classes: dict[type[BaseException], ErrorType] = dataclasses.field(default_factory=dict)
    adapter_error_classes: dict[type[BaseException], ErrorType] = dataclasses.field(default_factory=dict)
    adapter_interruption_classes: tuple[type[Exception], ...] = ()  # an SDK's exceptions for a run cut short, idem
    own_logger: Logger | None = None  # where the package's own logs leave for the collector (logger.py)

    def copy(self) -> PackageState:
        """A copy whose tables are its own: changing them leaves this state unchanged."""
        return dataclasses.replace(
            self,
            application_error_classes=dict(self.application_error_classes),
            adapter_error_classes=dict(self.adapter_error_classes),
        )


_global_state = PackageState()


def get_global_state() -> PackageState:
    return _global_state


def set_global_state(state: PackageState) -> None:
    global _global_state
    _global_state = state


def get_recorder() -> Recorder | None:
    """The recorder setup() built; none before it, and when the telemetry is off."""
    started = _global_state.started
    return None if started is None else started.recorder
