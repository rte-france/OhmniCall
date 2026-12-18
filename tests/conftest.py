#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's pytest fixtures (ohmnicall.pytest_fixtures), turned on in pyproject.toml as in an application's
tests: the package set up once for the session, the adapter of each SDK installed activated, so each test folder
needs only its own SDK; its state put back after each test. A test of the package not set up asks for
`ohmnicall_without_setup`."""

import os

import pytest

from ohmnicall._core.conventions import TRACE_PROVENANCE, EventName, Provenance, SpanName
from ohmnicall._core.errors import classes
from ohmnicall._core.recording.recorder import Recorder
from ohmnicall._core.state import get_recorder
from tests.application_errors import APPLICATION_ERROR_CLASSES, SESSION_ERROR_CLASSES

# The resource of the test application, read by setup().
os.environ.update({"OTEL_SERVICE_NAME": "test.app", "OTEL_RESOURCE_ATTRIBUTES": "service.namespace=test"})

# The settings an application gives in its environment, for the tests of setup() and its configuration.
REQUIRED = {
    "OTEL_SERVICE_NAME": "chat2grid.app",
    "OTEL_RESOURCE_ATTRIBUTES": "service.namespace=chat2grid",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://alloy:4318",
    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
    "PSEUDONYMIZATION_KEY": "a-key",
    "TELEMETRY_CAPTURE_MESSAGE_CONTENT": "false",
}


@pytest.fixture(scope="session")
def ohmnicall_error_classes():
    """The table the session's setup() starts with: redefined here, as an application's conftest.py gives its own."""
    return SESSION_ERROR_CLASSES


@pytest.fixture
def environment(monkeypatch):
    """A clean telemetry environment; returns a function setting variables."""
    for name in (*REQUIRED, "OTEL_SDK_DISABLED"):
        monkeypatch.delenv(name, raising=False)

    def set_env(**variables: str) -> None:
        for name, value in variables.items():
            monkeypatch.setenv(name, value)

    return set_env


def run_root(spans):
    """The run's root: the agent_run span of the application's run(), trace.provenance=root (the SDK runs in it are
    agent_run spans too)."""
    (root,) = [
        span
        for span in spans
        if span.name == SpanName.AGENT_RUN and (span.attributes or {}).get(TRACE_PROVENANCE) == Provenance.ROOT
    ]
    return root


def package_recorder() -> Recorder:
    """The recorder setup() registered, for the tests that look inside."""
    recorder = get_recorder()
    assert recorder is not None
    return recorder


@pytest.fixture
def set_application_error_classes():
    """Sets a table of the test's own, as setup(error_classes=...) does: the session's is put back after the test."""
    return classes.configure


@pytest.fixture
def application_error_classes(set_application_error_classes) -> None:
    """Sets the imaginary application's table, APPLICATION_ERROR_CLASSES (tests/application_errors.py), for the test."""
    set_application_error_classes(APPLICATION_ERROR_CLASSES)


@pytest.fixture
def otlp_logs(ohmnicall_telemetry):
    """The package's own problems (telemetry.issue), sent through OpenTelemetry's Logs API (_core/logger.py)."""
    return lambda: ohmnicall_telemetry.summaries(EventName.TELEMETRY_ISSUE)
