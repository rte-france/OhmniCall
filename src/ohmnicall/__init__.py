#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""ohmnicall: the shared OpenTelemetry instrumentation of LLM agent applications.

The application calls setup() once at start-up, puts the configuration pieces in its own objects
(each returns what it is given), and notifies what only it knows (each returns nothing). Without
the package set up, none of them changes what the application does. setup() and the configuration
pieces validate their arguments: a wrong one raises pydantic's ValidationError at start-up, set up or
not. The pieces specific to an SDK
are in its adapter's module (ohmnicall.openai_agents), run() among them.
"""

from ._core import conformity, conventions
from ._core.api.messages import background_turn_context, user_turn_context
from ._core.api.plans import plan, step_cancelled, step_done
from ._core.api.runs import run_failed
from ._core.api.tools import tool_failed, traced_tool
from ._core.conventions import ErrorType
from ._core.setup import TelemetryConfig, instrument_fastapi, setup

__all__ = [
    "ErrorType",
    "TelemetryConfig",
    "background_turn_context",
    "conformity",
    "conventions",
    "instrument_fastapi",
    "plan",
    "run_failed",
    "setup",
    "step_cancelled",
    "step_done",
    "tool_failed",
    "traced_tool",
    "user_turn_context",
]
