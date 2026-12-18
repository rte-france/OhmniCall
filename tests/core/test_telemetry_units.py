#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

import json

import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

from ohmnicall._core.analysis.classification import classify_intent, complexity, detect_language
from ohmnicall._core.analysis.fingerprint import args_hash, plan_hash
from ohmnicall._core.analysis.request_shape import measure
from ohmnicall._core.conventions import (
    Complexity,
    Intent,
    Language,
    McpMethod,
    Origin,
    RunStatus,
    SpanName,
)
from ohmnicall._core.correlation.pseudonymize import Pseudonymizer
from ohmnicall._core.recording.recorder import HANDLERS
from ohmnicall._core.setup import TelemetryConfig


def test_pseudonyms_are_stable_and_prefixed():
    pseudo = Pseudonymizer("key")
    assert pseudo.user("alice") == pseudo.user("alice")
    assert pseudo.user("alice").startswith("u_") and len(pseudo.user("alice")) == 18
    assert pseudo.session("alice").startswith("s_")
    # Same raw value, different domains: different pseudonyms.
    assert pseudo.user("x")[2:] != pseudo.session("x")[2:]


def test_pseudonyms_never_change():
    pseudo = Pseudonymizer("test-key")
    assert pseudo.user("alice") == "u_15796e2b30a80066"
    assert pseudo.session("session-1") == "s_52aae7eb3553a3e0"


def test_fingerprints_never_change():
    assert args_hash("weather", {"city": "Lyon"}) == "bad33105d8488f43"
    assert args_hash("weather", {"city": "Lyon"}, server="grid") == "3f20b0a83f3dcca7"
    assert plan_hash(["Step 1", "Step 2"]) == "f6153c5a4e027a20"
    shape = measure("Be brief.", [{"name": "weather"}], [{"role": "user", "content": "hi"}])
    assert (shape.instructions_hash, shape.tools_hash) == ("213c22ed7234eb11", "476c4d2d49df2c9e")


def test_pseudonyms_depend_on_the_key():
    assert Pseudonymizer("k1").user("alice") != Pseudonymizer("k2").user("alice")


@pytest.mark.parametrize(
    "fields",
    [
        {"pseudonymization_key": ""},
        {"otlp_endpoint": ""},
        {"capture_message_content": "sometimes"},
    ],
    ids=["no key", "no endpoint", "not a boolean"],
)
def test_a_wrong_configuration_is_refused_when_built(fields):
    valid = {"otlp_endpoint": "http://alloy:4318", "pseudonymization_key": "a-key", "capture_message_content": False}
    with pytest.raises(ValidationError):
        TelemetryConfig(**(valid | fields))


def test_classification_labels():
    assert detect_language("Quelle est la consommation électrique en Bretagne ?") == Language.FRENCH
    assert detect_language("What is the weather like in Paris today?") == Language.ENGLISH
    assert detect_language("12 * 7") == Language.UNKNOWN
    assert classify_intent("consommation en Bretagne") == Intent.ENERGY
    assert classify_intent("c'est quoi OTLP ?") == Intent.DOCUMENTATION
    assert classify_intent("12 * 7") == Intent.CALCULATION
    assert classify_intent("bonjour") == Intent.OTHER
    assert complexity(tool_calls=2, handoffs=0) == Complexity.MULTI_STEP
    assert complexity(tool_calls=0, handoffs=1) == Complexity.SINGLE_STEP


def test_args_hash_is_one_tool_with_the_same_arguments():
    assert args_hash("t", {"a": 1, "b": "x"}) == args_hash("t", {"b": "x", "a": 1})  # key order
    assert args_hash("t", {"a": 1}) != args_hash("t", {"a": 2})
    assert args_hash("t", {"a": 1}) != args_hash("u", {"a": 1})  # same arguments, another tool


def test_every_span_name_of_the_convention_has_its_handler():
    assert set(HANDLERS) == set(SpanName)


def test_convention_values_are_sent_as_plain_strings():
    """An enum member is written as its value: OTLP and JSON carry "background", never an enum."""
    members = (Origin.BACKGROUND, RunStatus.INTERRUPTED, McpMethod.TOOLS_LIST)
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("test").start_as_current_span("span") as span:
        span.set_attributes({f"attribute.{index}": member for index, member in enumerate(members)})
    # As the OTLP exporter encodes them.
    (resource_spans,) = encode_spans(exporter.get_finished_spans()).resource_spans
    encoded = {pair.key: pair.value for pair in resource_spans.scope_spans[0].spans[0].attributes}
    for index, member in enumerate(members):
        assert encoded[f"attribute.{index}"].string_value == member.value
        assert json.dumps(member) == f'"{member.value}"'
