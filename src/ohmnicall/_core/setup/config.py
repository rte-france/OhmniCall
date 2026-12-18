#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's own settings, read from the environment, and the check of the OpenTelemetry ones it requires."""

import os
from typing import Annotated

from opentelemetry.sdk.environment_variables import (
    OTEL_EXPORTER_OTLP_ENDPOINT,
    OTEL_EXPORTER_OTLP_PROTOCOL,
    OTEL_RESOURCE_ATTRIBUTES,
    OTEL_SDK_DISABLED,
    OTEL_SERVICE_NAME,
)
from opentelemetry.sdk.resources import OTELResourceDetector
from pydantic import Field, HttpUrl, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..names import SERVICE_NAME, SERVICE_NAMESPACE

# OTEL_SDK_DISABLED is on only with "true", as the OpenTelemetry SDK reads it.
OTEL_TRUE = "true"
# How to run without telemetry, said with every configuration error.
DISABLE_HINT = f"{OTEL_SDK_DISABLED}={OTEL_TRUE}"


class TelemetryConfigurationError(RuntimeError):
    """Telemetry is on but cannot run as configured: the application stops."""


def sdk_disabled() -> bool:
    """OTEL_SDK_DISABLED, read as the OpenTelemetry SDK reads it."""
    return os.environ.get(OTEL_SDK_DISABLED, "").strip().lower() == OTEL_TRUE


class TelemetryConfig(BaseSettings):
    """The package's settings, read from the environment variables named by each field's alias, or given by field
    name (tests and scripts). Every field is required. Validated by pydantic: a missing or wrong setting raises
    ValidationError."""

    # Errors never show the values read: the key is one of them.
    model_config = SettingsConfigDict(
        frozen=True, populate_by_name=True, str_strip_whitespace=True, hide_input_in_errors=True
    )

    # The collector: the only host telemetry may leave for.
    otlp_endpoint: Annotated[HttpUrl, Field(validation_alias=OTEL_EXPORTER_OTLP_ENDPOINT)]
    # The HMAC key of the user and session pseudonyms: a secret, masked wherever the configuration is shown.
    pseudonymization_key: Annotated[SecretStr, Field(min_length=1, validation_alias="PSEUDONYMIZATION_KEY")]
    # Conversation content in the spans, GenAI names. False: the package never writes it. Required, so that no
    # application captures or skips the content by mistake.
    capture_message_content: Annotated[bool, Field(validation_alias="TELEMETRY_CAPTURE_MESSAGE_CONTENT")]

    @classmethod
    def from_env(cls) -> "TelemetryConfig":
        """The configuration from the environment, with the OpenTelemetry settings the package requires;
        TelemetryConfigurationError lists every one missing or wrong."""
        # OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES, parsed by the SDK's own detector.
        attributes = OTELResourceDetector().detect().attributes
        problems = [
            f"{name}: missing"
            for name, value in (
                (OTEL_SERVICE_NAME, attributes.get(SERVICE_NAME)),
                (f"{SERVICE_NAMESPACE} in {OTEL_RESOURCE_ATTRIBUTES}", attributes.get(SERVICE_NAMESPACE)),
                (OTEL_EXPORTER_OTLP_PROTOCOL, os.environ.get(OTEL_EXPORTER_OTLP_PROTOCOL, "").strip()),
            )
            if not value
        ]
        try:
            # The fields come from the environment, which pyright cannot see (pydantic issue 3753).
            config = cls()  # pyright: ignore[reportCallIssue]
        except ValidationError as error:
            problems.append(str(error))  # pydantic's own report: one line per setting, named by its variable
            config = None
        if config is None or problems:
            raise TelemetryConfigurationError(
                f"Telemetry is on but misconfigured. Fix the environment, or set {DISABLE_HINT} to run without "
                "telemetry.\n" + "\n".join(problems)
            )
        return config
