#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The openai-agents adapter: activated by telemetry.setup() when openai-agents is installed.

The application puts these pieces in its own configuration; each returns what it is given, enriched,
and changes nothing without the package set up:
- instrument_model_provider(provider) and with_usage(settings) in its RunConfig;
- instrument_agents on its agent factories, or instrument_model(m), when it puts its own Model objects on its agents;
- instrument_mcp_server(server) on each MCP server it builds;
- mark_interrupted(result) after it cancels a streamed run itself, when no exception tells it (run()).
"""

from .api import (
    instrument_agents,
    instrument_mcp_server,
    instrument_model,
    instrument_model_provider,
    mark_interrupted,
    run,
    with_usage,
)

__all__ = [
    "instrument_agents",
    "instrument_mcp_server",
    "instrument_model",
    "instrument_model_provider",
    "mark_interrupted",
    "run",
    "with_usage",
]
