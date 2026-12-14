#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The functions the application calls: the capability on each agent, run() around its code."""

from typing import Any

from pydantic_ai.capabilities import AbstractCapability

from ..core.api.runs import Run
from ..core.state import get_recorder
from .capability import TelemetryCapability


def run() -> Run:
    """The application's code around Pydantic AI's runs, when it changes what its caller gets: retries, a time
    limit, several runs in a row, an error after the agent. One run per call, whose status is what the caller gets
    (the time limit's TimeoutError, the last attempt's result); the agents are Pydantic AI's, its runs inside are
    attempts or steps of this one. Required around every run: a Pydantic AI run outside it is not recorded, a
    telemetry issue.

    As a decorator, above any @retry: `@run()`; inside a generator: `with run():`."""
    return Run(None)


def telemetry_capability() -> AbstractCapability[Any]:
    """The package's capability, for an agent's `capabilities`: one per agent, built after setup(). Before setup(),
    and when the telemetry is off, Pydantic AI's base capability, which changes nothing."""
    recorder = get_recorder()
    if recorder is None:
        return AbstractCapability()
    return TelemetryCapability(recorder)
