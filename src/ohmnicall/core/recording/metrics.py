#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""GenAI metric instruments. Labels stay low-cardinality: never user.id or session.id."""

from opentelemetry.metrics import Meter

from ..conventions import MetricName

# Bucket boundaries recommended by the GenAI semantic conventions.
DURATION_BUCKETS_S = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92]
TOKEN_BUCKETS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304]


class GenAiMetrics:
    def __init__(self, meter: Meter) -> None:
        self.operation_duration = meter.create_histogram(
            MetricName.OPERATION_DURATION,
            unit="s",
            description="Duration of GenAI operations (LLM calls)",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS_S,
        )
        self.token_usage = meter.create_histogram(
            MetricName.TOKEN_USAGE,
            unit="{token}",
            description="Tokens used per LLM call, by token type",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS,
        )
