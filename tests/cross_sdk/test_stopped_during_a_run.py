#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""An application that stops while a run is open, in a new process (stopped_during_a_run.py): its exit is the test."""

import json
import subprocess
import sys
from pathlib import Path

from ohmnicall._core.conventions import ERROR_TYPE, ErrorType, SpanName

STOPPED_DURING_A_RUN = Path(__file__).with_name("stopped_during_a_run.py")


def exported_spans(console_output: str) -> list[dict]:
    """The spans OpenTelemetry's console exporter printed: one JSON object each."""
    decoder, spans, position = json.JSONDecoder(), [], 0
    while (start := console_output.find("{", position)) != -1:
        span, position = decoder.raw_decode(console_output, start)
        spans.append(span)
    return spans


def test_the_spans_open_when_the_application_stops_reach_the_backend_abandoned_whatever_the_sdk():
    """OpenTelemetry exports a span once ended only: the package ends those still open at exit, without counting on
    an SDK to tell it the application stops."""
    completed = subprocess.run(
        [sys.executable, str(STOPPED_DURING_A_RUN)],
        capture_output=True,
        text=True,
        check=True,
        cwd=STOPPED_DURING_A_RUN.parents[2],
    )
    (root,) = [span for span in exported_spans(completed.stdout) if span["name"] == SpanName.AGENT_RUN]
    assert root["attributes"][ERROR_TYPE] == ErrorType.ABANDONED
