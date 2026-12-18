#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's own problems leave as OTLP logs with EventName telemetry.issue (Loki label event_name)."""

from ohmnicall._core.util.guard import telemetry_guard


def broken_measure() -> int:
    """A bug in the package's own work."""
    raise ValueError("boom")


def test_a_failure_in_the_guard_is_a_telemetry_issue(otlp_logs):
    with telemetry_guard("a broken step"):
        broken_measure()  # never goes further: the agent run goes on
    (record,) = otlp_logs()
    assert record.severity_text == "ERROR"
    assert "telemetry failure in a broken step" in record.body
    assert "ValueError" in record.attributes["exception.type"]
    assert "otel.event.name" not in record.attributes  # the name is in the EventName field only


def test_a_value_the_failed_work_gives_keeps_its_fallback(otlp_logs):
    measured = None
    with telemetry_guard("a measure"):
        measured = broken_measure()
    assert measured is None
    assert len(otlp_logs()) == 1


def test_the_guard_logs_nothing_when_the_work_succeeds(otlp_logs):
    with telemetry_guard("a measure"):
        pass
    assert not otlp_logs()
