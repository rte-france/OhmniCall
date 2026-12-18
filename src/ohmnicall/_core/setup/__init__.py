#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's entry point and the pieces the application puts in its own configuration.

setup() (once, at start-up) checks the required settings (config.py), then lets OpenTelemetry configure
itself from the standard OTEL_* variables, as its auto-instrumentation does (initialize(): the providers,
the exporters, the resource, and every instrumentation installed, httpx included; the logging one is
narrowed to the package's loggers and OpenTelemetry's). It then adds the package's own parts to the global
providers: the recorder (recording/), the pseudonyms, and the adapter of each SDK installed in a version its
extra allows (openai-agents: its trace processor). Signal path: SDK -> (batch processors / periodic metric
reader) -> OTLP -> the collector at OTEL_EXPORTER_OTLP_ENDPOINT.

OTEL_SDK_DISABLED=true (the OpenTelemetry SDK's own switch): the package records nothing, and removes the SDKs'
own exports to their platforms (openai-agents' to OpenAI's): telemetry never goes elsewhere. Otherwise every
required setting must be there, or setup() stops the application and says which ones are missing.

Every other function either records and returns nothing, or returns what it was given, enriched:
without the package set up they change nothing, so the application behaves the same with or without
telemetry. setup() and the configuration pieces, called at start-up, validate their arguments (pydantic's
validate_call) and raise on a wrong one, set up or not.
"""

from ..conventions import INSTRUMENTATION_NAME
from .config import TelemetryConfig, TelemetryConfigurationError
from .fastapi_instrumentation import instrument_fastapi
from .startup import (
    FORWARDED_LOGGERS,
    check_destination,
    is_telemetry_started,
    setup,
)

__all__ = [
    "INSTRUMENTATION_NAME",
    "FORWARDED_LOGGERS",
    "TelemetryConfig",
    "TelemetryConfigurationError",
    "check_destination",
    "instrument_fastapi",
    "is_telemetry_started",
    "setup",
]
