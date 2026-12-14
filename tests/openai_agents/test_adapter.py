#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The openai-agents adapter: its pieces without setup, its destination check, its failures."""

import dataclasses
import sys
from typing import override

import pytest
from agents import ModelSettings, OpenAIChatCompletionsModel, OpenAIProvider, ResponsesWebSocketSession, RunConfig
from agents.mcp import MCPServerStdio
from agents.models.multi_provider import MultiProvider
from agents.tracing import add_trace_processor
from agents.tracing.processors import default_processor
from pydantic import ValidationError

import ohmnicall as telemetry
from ohmnicall.core.setup.egress import destination_problems
from ohmnicall.openai_agents import instrument_agents, instrument_mcp_server, instrument_model_provider, with_usage
from ohmnicall.openai_agents.activation import activate, processor_problems
from tests.conftest import package_recorder
from tests.fake_openai import FakeOpenAI, async_client
from tests.openai_agents.served import MODEL

ALLOWED = (processor_problems,)


@pytest.mark.parametrize("piece", [instrument_model_provider, instrument_mcp_server, instrument_agents])
def test_a_piece_given_a_wrong_object_stops_the_start_even_without_setup(piece):
    with pytest.raises(ValidationError):
        piece("grid")


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_without_arguments_the_sdk_defaults_instrumented():
    assert isinstance(instrument_model_provider(), MultiProvider)
    assert with_usage().include_usage is True


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_the_instrumented_provider_is_the_applications_own_object():
    """Its get_model is wrapped in place: the SDK's checks on its type pass (a Responses websocket session asks for a
    MultiProvider), and the models it gives keep their own type."""
    client = async_client(FakeOpenAI())
    provider = MultiProvider(openai_client=client)
    assert instrument_model_provider(provider) is provider
    ResponsesWebSocketSession(provider=provider.openai_provider, run_config=RunConfig(model_provider=provider))
    own = instrument_model_provider(OpenAIProvider(openai_client=client, use_responses=False))
    assert isinstance(own.get_model(MODEL), OpenAIChatCompletionsModel)


def test_default_openai_exporter_is_refused(ohmnicall_telemetry):
    add_trace_processor(default_processor())  # what an SDK would register by default
    try:
        problems = destination_problems([], {"alloy"}, ALLOWED)
    finally:
        activate(package_recorder())  # the package's processor only, as setup() left it
    assert any("unexpected openai-agents trace processor" in p for p in problems)


def test_a_request_shape_failure_is_a_telemetry_issue(otlp_logs):
    from ohmnicall.openai_agents.model import measure

    class Unreadable:
        @override
        def __str__(self) -> str:
            raise TypeError("unknown item")

    assert measure("prompt", [Unreadable()], [], []) is None  # never raises: the call goes on
    (record,) = otlp_logs()
    assert record.severity_text == "ERROR" and "telemetry failure in request shape" in record.body
    assert "TypeError" in record.attributes["exception.type"]


def test_a_dataclass_item_is_measured_as_its_fields():
    from ohmnicall.openai_agents.model import measure

    @dataclasses.dataclass
    class Message:
        role: str
        content: str

    as_object = measure("prompt", [Message(role="user", content="météo à Lyon")], [], [])
    as_dict = measure("prompt", [{"role": "user", "content": "météo à Lyon"}], [], [])
    assert as_object is not None and as_object == as_dict


def test_the_pieces_return_what_they_are_given_without_setup(ohmnicall_without_setup):
    provider, settings = MultiProvider(), ModelSettings()
    server = MCPServerStdio(params={"command": sys.executable}, name="grid")
    assert instrument_model_provider(provider) is provider
    assert with_usage(settings) is settings
    assert instrument_mcp_server(server) is server


def test_without_arguments_the_sdk_defaults_without_setup(ohmnicall_without_setup):
    assert isinstance(instrument_model_provider(), MultiProvider)
    assert with_usage() == ModelSettings()


def test_disabled_nothing_goes_to_openai(ohmnicall_without_setup, monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    add_trace_processor(default_processor())  # the SDK's default exporter to OpenAI's platform
    telemetry.setup()
    assert processor_problems() == []  # the SDK's default exporter removed
