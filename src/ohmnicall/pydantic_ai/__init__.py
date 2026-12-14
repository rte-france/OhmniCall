#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The Pydantic AI adapter: activated by telemetry.setup() when Pydantic AI is installed.

The application adds the package's capability to each agent it builds, and leaves Pydantic AI's own
instrumentation off (no Agent.instrument_all(), no Instrumentation capability):

    Agent(model, capabilities=[telemetry_capability()])

Each run, model request and tool call of that agent is then reported (capability.py).
"""

from .api import run, telemetry_capability

__all__ = ["run", "telemetry_capability"]
