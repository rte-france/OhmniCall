#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Telemetry destinations allowlist."""

import pytest

from ohmnicall.core.setup.egress import (
    TelemetryDestinationError,
    check_destinations,
    destination_problems,
    host_of,
)

ALLOWED = ()  # no adapter's check


def test_host_of():
    assert host_of("http://alloy:4317") == "alloy"
    assert host_of("alloy:4317") == "alloy"
    assert host_of("https://api.openai.com/v1/traces/ingest") == "api.openai.com"


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_internal_destination_passes(monkeypatch):
    for variable in ("OTEL_EXPORTER_OTLP_ENDPOINT", "LOGFIRE_TOKEN"):
        monkeypatch.delenv(variable, raising=False)
    check_destinations(["http://alloy:4317"], {"alloy"}, ALLOWED)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_external_endpoint_is_refused(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://otlp.vendor.example/v1/traces")
    with pytest.raises(TelemetryDestinationError, match="otlp.vendor.example"):
        check_destinations(["http://alloy:4317"], {"alloy"}, ALLOWED)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_vendor_token_is_refused(monkeypatch):
    monkeypatch.setenv("LOGFIRE_TOKEN", "x")
    assert any("LOGFIRE_TOKEN" in p for p in destination_problems([], {"alloy"}, ALLOWED))
