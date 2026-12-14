#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""setup() from the environment: the switch, the required settings, OpenTelemetry's own configuration."""

import logging

import pytest
from opentelemetry import metrics, trace
from opentelemetry.logs import get_logger_provider
from pydantic import ValidationError

import ohmnicall as telemetry
from ohmnicall.core.conventions import ErrorType
from ohmnicall.core.errors import classes
from ohmnicall.core.setup import TelemetryConfig, TelemetryConfigurationError, check_destination, is_telemetry_started
from ohmnicall.core.setup.egress import TelemetryDestinationError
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


def test_another_destination_stops_the_application(environment, caplog):
    environment(**REQUIRED, OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="https://vendor.example/v1/traces")
    with caplog.at_level(logging.CRITICAL), pytest.raises(TelemetryDestinationError) as error:
        check_destination(TelemetryConfig.from_env())
    assert "vendor.example" in str(error.value) and str(error.value) in caplog.text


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
