#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Telemetry destinations allowlist: telemetry only leaves for approved internal hosts.

Checked at startup, before OpenTelemetry builds its exporters, whatever the agent SDK or the model provider
(OpenAI, Mistral, Perplexity...):
- the OTLP endpoints the package and the standard OTEL_* variables point to;
- known vendor export switches (a Logfire token would send traces to Logfire's cloud).
The SDKs' own exporters are not checked: activating an adapter replaces them (openai-agents: the package's trace
processor in place of the default OpenAI exporter).
Model providers still receive the prompts to answer them: a contract matter, not telemetry.
"""

import os
from urllib.parse import urlparse

OTEL_ENDPOINT_VARIABLES = (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
)
VENDOR_EXPORT_VARIABLES = ("LOGFIRE_TOKEN",)


SCHEME_SEPARATOR = "://"  # an endpoint without it is a host[:port]


class TelemetryDestinationError(RuntimeError):
    pass


def host_of(endpoint: str) -> str:
    parsed = urlparse(endpoint if SCHEME_SEPARATOR in endpoint else f"//{endpoint}")
    return (parsed.hostname or "").lower()


def destination_problems(endpoints: list[str], allowed_hosts: set[str]) -> list[str]:
    problems = []
    candidates = [*endpoints, *(os.environ[v] for v in OTEL_ENDPOINT_VARIABLES if os.environ.get(v))]
    for endpoint in candidates:
        if host_of(endpoint) not in allowed_hosts:
            problems.append(f"telemetry endpoint {endpoint!r} is not an allowed host")
    for variable in VENDOR_EXPORT_VARIABLES:
        if os.environ.get(variable):
            problems.append(f"{variable} is set: traces would go to a vendor platform")
    return problems


def check_destinations(endpoints: list[str], allowed_hosts: set[str]) -> None:
    problems = destination_problems(endpoints, allowed_hosts)
    if problems:
        raise TelemetryDestinationError("; ".join(problems))
