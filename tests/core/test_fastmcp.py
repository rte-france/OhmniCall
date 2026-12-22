#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""disable_fastmcp_spans(): FastMCP's spans are off unless the application chose a mode."""

import fastmcp
import pytest
from fastmcp.settings import Settings

from ohmnicall._core.setup.fastmcp_instrumentation import FastMCPTelemetryMode, disable_fastmcp_spans

MODE_VARIABLE = "FASTMCP_TELEMETRY_MODE"


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        (None, FastMCPTelemetryMode.PROPAGATION_ONLY),
        (FastMCPTelemetryMode.NATIVE, FastMCPTelemetryMode.NATIVE),
    ],
)
def test_the_mode_the_application_chose_is_kept(monkeypatch, chosen, expected):
    monkeypatch.delenv(MODE_VARIABLE, raising=False)
    if chosen:
        monkeypatch.setenv(MODE_VARIABLE, chosen)
    monkeypatch.setattr(fastmcp, "settings", Settings())  # read again, as when the application starts

    disable_fastmcp_spans()

    assert fastmcp.settings.telemetry_mode == expected
