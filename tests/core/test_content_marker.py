#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Whether the application captures the conversation content, on all its spans."""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import ohmnicall as telemetry
from ohmnicall._core.conventions import MESSAGE_CONTENT_CAPTURED
from ohmnicall._core.recording.content_marker import ContentMarkerSpanProcessor
from ohmnicall.pytest_fixtures import NO_EXPORTER

OTHER_INSTRUMENTATION = "opentelemetry.instrumentation.httpx"


@pytest.mark.parametrize("captured", [True, False])
def test_every_span_is_marked_whatever_its_instrumentation(captured):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ContentMarkerSpanProcessor(captured))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("ohmnicall").start_as_current_span("agent_run"):
        with provider.get_tracer(OTHER_INSTRUMENTATION).start_as_current_span("POST"):
            pass
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert all((span.attributes or {}).get(MESSAGE_CONTENT_CAPTURED) is captured for span in spans)


@pytest.mark.parametrize("captured", [True, False])
@pytest.mark.usefixtures("ohmnicall_without_setup")
def test_setup_marks_every_span_with_its_configuration(monkeypatch, ohmnicall_config, captured):
    for name, value in NO_EXPORTER.items():
        monkeypatch.setenv(name, value)
    telemetry.setup(ohmnicall_config.model_copy(update={"capture_message_content": captured}))
    exporter = InMemorySpanExporter()
    tracer_provider = trace.get_tracer_provider()
    assert isinstance(tracer_provider, TracerProvider)
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    with tracer_provider.get_tracer(OTHER_INSTRUMENTATION).start_as_current_span("POST"):
        pass
    (span,) = exporter.get_finished_spans()
    assert (span.attributes or {}).get(MESSAGE_CONTENT_CAPTURED) is captured
