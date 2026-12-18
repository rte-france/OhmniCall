#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""setup() from the environment: the switch, the required settings, OpenTelemetry's own configuration."""

import importlib.metadata
import json
import logging
from pathlib import Path

import pytest
from opentelemetry import metrics, trace
from opentelemetry.logs import get_logger_provider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from pydantic import ValidationError

import ohmnicall as telemetry
from ohmnicall._core.conventions import ErrorType
from ohmnicall._core.dependencies import Dependency, DependencyStatus, dependency_status
from ohmnicall._core.errors import classes
from ohmnicall._core.setup import (
    TelemetryConfig,
    TelemetryConfigurationError,
    is_telemetry_started,
)
from ohmnicall._core.setup.egress import TelemetryDestinationError
from ohmnicall.pytest_fixtures import NO_EXPORTER
from tests.application_errors import APPLICATION_ERROR_CLASSES, InvalidParameters, Unavailable
from tests.conftest import REQUIRED


@pytest.mark.parametrize(
    "arguments",
    [
        {"error_classes": {"down": [Unavailable]}},
        {"error_classes": {ErrorType.UNAVAILABLE: ["Unavailable"]}},
        {"error_classes": {ErrorType.UNAVAILABLE: [KeyboardInterrupt]}},
        {"error_classes": {ErrorType.TIMEOUT: TimeoutError}},
        {"error_classes": []},
        {"config": "http://alloy:4318"},
    ],
    ids=[
        "not an ErrorType",
        "a name, not a class",
        "not an exception",
        "a class, not a list",
        "not a mapping",
        "not a TelemetryConfig",
    ],
)
def test_a_wrong_argument_stops_the_start_even_disabled(environment, arguments):
    environment(OTEL_SDK_DISABLED="true")
    with pytest.raises(ValidationError):
        telemetry.setup(**arguments)


def test_only_the_wrong_settings_are_named(environment):
    environment(**{k: v for k, v in REQUIRED.items() if k != "PSEUDONYMIZATION_KEY"})
    with pytest.raises(TelemetryConfigurationError) as error:
        TelemetryConfig.from_env()
    assert "1 validation error for TelemetryConfig\nPSEUDONYMIZATION_KEY\n  Field required" in str(error.value)


def test_the_values_read_are_never_shown(environment):
    """A missing setting: pydantic would show every value read, the key's text before it becomes a SecretStr."""
    environment(**{k: v for k, v in REQUIRED.items() if k != "TELEMETRY_CAPTURE_MESSAGE_CONTENT"})
    with pytest.raises(TelemetryConfigurationError) as error:
        TelemetryConfig.from_env()
    assert "TELEMETRY_CAPTURE_MESSAGE_CONTENT" in str(error.value)
    assert REQUIRED["PSEUDONYMIZATION_KEY"] not in str(error.value)


def test_an_endpoint_that_is_not_a_url_stops_the_application(environment):
    environment(**{**REQUIRED, "OTEL_EXPORTER_OTLP_ENDPOINT": "alloy:4318"})
    with pytest.raises(TelemetryConfigurationError, match=r"OTEL_EXPORTER_OTLP_ENDPOINT\n  URL scheme"):
        TelemetryConfig.from_env()


def test_the_configuration_from_the_environment(environment):
    environment(**{**REQUIRED, "TELEMETRY_CAPTURE_MESSAGE_CONTENT": "True"})
    config = TelemetryConfig.from_env()
    assert str(config.otlp_endpoint) == "http://alloy:4318/"
    assert config.pseudonymization_key.get_secret_value() == "a-key"
    assert "a-key" not in repr(config)  # the key is a secret: never shown
    assert config.capture_message_content


@pytest.mark.parametrize(
    ("value", "captured"),
    [
        ("true", True),
        ("FALSE", False),
        ("1", True),
        ("0", False),
        ("yes", True),
        ("no", False),
        ("on", True),
        ("off", False),
    ],
)
def test_content_capture_reads_the_booleans_pydantic_accepts(environment, value, captured):
    environment(**{**REQUIRED, "TELEMETRY_CAPTURE_MESSAGE_CONTENT": value})
    assert TelemetryConfig.from_env().capture_message_content is captured


@pytest.mark.parametrize("value", ["flase", "enabled", "2", ""], ids=["flase", "enabled", "2", "empty"])
def test_content_capture_other_than_true_or_false_stops_the_application(environment, value):
    environment(**{**REQUIRED, "TELEMETRY_CAPTURE_MESSAGE_CONTENT": value})
    with pytest.raises(
        TelemetryConfigurationError, match=r"TELEMETRY_CAPTURE_MESSAGE_CONTENT\n  Input should be a valid boolean"
    ):
        TelemetryConfig.from_env()


def test_opentelemetry_builds_the_global_providers(ohmnicall_telemetry):
    """The package adds its parts to the providers OpenTelemetry configured from OTEL_*, never its own."""
    assert ohmnicall_telemetry.tracer_provider is trace.get_tracer_provider()
    assert ohmnicall_telemetry.meter_provider is metrics.get_meter_provider()
    assert ohmnicall_telemetry.logger_provider is get_logger_provider()
    assert ohmnicall_telemetry.tracer_provider.resource.attributes["service.name"] == "test.app"


def test_another_destination_stops_the_application_before_anything_can_send(
    ohmnicall_without_setup, environment, caplog
):
    """OpenTelemetry builds no provider: no exporter holds the package's logs, to send them to the forbidden host when
    the process exits. The refusal is in the console logs only."""
    # NO_EXPORTER: a start that went on would still send nothing from the test.
    environment(**REQUIRED, **NO_EXPORTER, OTEL_EXPORTER_OTLP_LOGS_ENDPOINT="https://vendor.example/v1/logs")
    with caplog.at_level(logging.CRITICAL), pytest.raises(TelemetryDestinationError) as error:
        telemetry.setup()
    assert "vendor.example" in str(error.value) and str(error.value) in caplog.text
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)
    assert not isinstance(metrics.get_meter_provider(), MeterProvider)
    assert not isinstance(get_logger_provider(), LoggerProvider)


def test_disabled_the_package_does_not_start(ohmnicall_without_setup, environment, caplog):
    environment(OTEL_SDK_DISABLED="TRUE")  # read as the SDK reads it: case-insensitive
    with caplog.at_level(logging.WARNING):
        telemetry.setup()
    assert not is_telemetry_started()
    assert "OTEL_SDK_DISABLED=true" in caplog.text


def test_setup_sets_the_application_table(ohmnicall_without_setup, environment):
    environment(OTEL_SDK_DISABLED="true")
    telemetry.setup(error_classes=APPLICATION_ERROR_CLASSES)
    assert classes.match_application_classes(InvalidParameters()) == ErrorType.INVALID_PARAMETERS


@pytest.mark.usefixtures("environment")
def test_all_missing_settings_stop_the_application(ohmnicall_without_setup, caplog):
    with caplog.at_level(logging.CRITICAL), pytest.raises(TelemetryConfigurationError) as error:
        telemetry.setup()
    for name in (
        "OTEL_SERVICE_NAME",
        "service.namespace",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "PSEUDONYMIZATION_KEY",
        "TELEMETRY_CAPTURE_MESSAGE_CONTENT",
    ):
        assert name in str(error.value)
    assert "OTEL_SDK_DISABLED=true" in str(error.value)
    assert str(error.value) in caplog.text  # in the logs too
    assert not is_telemetry_started()


def test_a_dependency_without_an_extra_is_usable_when_python_finds_its_module():
    present, absent = Dependency("json"), Dependency("no_such_module")
    assert dependency_status(present) == DependencyStatus(present, is_importable=True)
    assert dependency_status(absent) == DependencyStatus(absent, is_importable=False)


def test_a_dependency_whose_extra_requires_nothing_installed_is_absent_without_a_problem():
    dependency = Dependency("json", extra="no-such-extra")
    status = dependency_status(dependency)
    assert status == DependencyStatus(dependency, is_importable=False)
    assert not status.is_usable


@pytest.fixture
def dependencies_detected_again():
    """The detection of dependencies run again for the test, and again after it: its answers are kept per process."""
    dependency_status.cache_clear()
    yield
    dependency_status.cache_clear()


def test_without_the_packages_metadata_an_sdk_is_not_usable_and_says_why(monkeypatch, dependencies_detected_again):
    def metadata_missing(distribution_name: str) -> list[str]:
        raise importlib.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(importlib.metadata, "requires", metadata_missing)

    status = dependency_status(Dependency("json", extra="openai-agents"))

    assert status.is_importable
    assert not status.is_usable
    assert status.problem is not None
    assert "installed metadata (ohmnicall) is missing" in status.problem


# A version of openai-agents its extra does not allow.
DISALLOWED_VERSION = "0.99.0"


def install_openai_agents(directory: Path) -> Path:
    """openai-agents' installed metadata, in a version its extra does not allow, put first on Python's path: the
    package's extra finds it before any other. Its dist-info directory."""
    distribution_info = directory / f"openai_agents-{DISALLOWED_VERSION}.dist-info"
    distribution_info.mkdir(parents=True)
    (distribution_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: openai-agents\nVersion: {DISALLOWED_VERSION}\n", encoding="utf-8"
    )
    return distribution_info


def make_package(directory: Path, name: str) -> None:
    (directory / name).mkdir(parents=True)
    (directory / name / "__init__.py").write_text("", encoding="utf-8")


def test_a_module_of_the_sdks_name_from_elsewhere_hides_the_sdk(monkeypatch, tmp_path, dependencies_detected_again):
    install_openai_agents(tmp_path / "site")
    make_package(tmp_path / "application", "own_module")
    monkeypatch.syspath_prepend(tmp_path / "application")
    monkeypatch.syspath_prepend(tmp_path / "site")

    status = dependency_status(Dependency("own_module", extra="openai-agents"))

    assert not status.is_importable
    assert status.problem is not None
    assert "another one of that name" in status.problem


def test_an_sdk_in_a_version_its_extra_does_not_allow_is_not_usable_and_says_why(
    monkeypatch, tmp_path, dependencies_detected_again
):
    install_openai_agents(tmp_path / "site")
    make_package(tmp_path / "site", "sdk_module")
    monkeypatch.syspath_prepend(tmp_path / "site")

    status = dependency_status(Dependency("sdk_module", extra="openai-agents"))

    assert status.is_importable
    assert status.problem is not None
    assert f"but finds openai-agents {DISALLOWED_VERSION}" in status.problem


def test_an_sdk_installed_editable_is_found_in_its_project(monkeypatch, tmp_path, dependencies_detected_again):
    distribution_info = install_openai_agents(tmp_path / "site")
    make_package(tmp_path / "project", "editable_module")
    direct_url = {"url": (tmp_path / "project").as_uri(), "dir_info": {"editable": True}}
    (distribution_info / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path / "project")
    monkeypatch.syspath_prepend(tmp_path / "site")

    status = dependency_status(Dependency("editable_module", extra="openai-agents"))

    assert status.is_importable
    assert status.problem is not None
    assert f"but finds openai-agents {DISALLOWED_VERSION}" in status.problem
