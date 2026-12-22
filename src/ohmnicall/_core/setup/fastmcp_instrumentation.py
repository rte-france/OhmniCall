#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""FastMCP's own spans, disabled: they would count each MCP tool call a second time."""

from enum import StrEnum

from ..dependencies import FASTMCP, dependency_status
from ..util.guard import telemetry_guard

# FastMCP's setting (FASTMCP_TELEMETRY_MODE), absent from its versions before 4.
TELEMETRY_MODE_SETTING = "telemetry_mode"


class FastMCPTelemetryMode(StrEnum):
    """The values of FastMCP's telemetry_mode the package knows."""

    NATIVE = "native"  # FastMCP's default: its own spans
    PROPAGATION_ONLY = "propagation_only"  # no span of its own; the trace still goes on to the MCP server


def disable_fastmcp_spans() -> None:
    """Disable the spans FastMCP creates for its MCP calls: a tool call has the package's tool_call span, and the MCP
    SDK's client span under it. A mode the application chose, by FastMCP's environment variable or its settings, is
    kept."""
    if not dependency_status(FASTMCP).is_usable:
        return
    with telemetry_guard("FastMCP's settings"):
        # Imported here: FastMCP is the application's dependency.
        import fastmcp

        settings = fastmcp.settings
        if TELEMETRY_MODE_SETTING in type(settings).model_fields and (
            TELEMETRY_MODE_SETTING not in settings.model_fields_set
        ):
            settings.telemetry_mode = FastMCPTelemetryMode.PROPAGATION_ONLY.value
