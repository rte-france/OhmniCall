#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""An application without openai-agents that stops while a run is open, run in its own process by
test_stopped_during_a_run.py: OpenTelemetry's console exporter prints, as JSON, the spans that reach the backend."""

import os

os.environ.update(
    {
        "OTEL_SERVICE_NAME": "test.app",
        "OTEL_RESOURCE_ATTRIBUTES": "service.namespace=test",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://localhost:4318",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
        "OTEL_TRACES_EXPORTER": "console",
        "OTEL_METRICS_EXPORTER": "none",
        "OTEL_LOGS_EXPORTER": "none",
        "PSEUDONYMIZATION_KEY": "a-key",
        "TELEMETRY_CAPTURE_MESSAGE_CONTENT": "false",
    }
)

from agents.tracing import set_trace_processors  # noqa: E402

import ohmnicall as telemetry  # noqa: E402
from ohmnicall.openai import run  # noqa: E402

telemetry.setup()
set_trace_processors([])  # without openai-agents: its trace processor never ends the package's spans at exit
run("chat").__enter__()  # the process stops before the run ends
