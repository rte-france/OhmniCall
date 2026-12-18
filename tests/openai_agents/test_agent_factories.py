#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""An application that puts its own Model objects on its agents: instrument_agents on its agent
factories, or instrument_model(m), wraps them as instrument_model_provider() wraps a provider's. The model is the SDK's
own Chat Completions model, on the in-memory OpenAI server."""

import pytest
from agents import Agent, Model, OpenAIChatCompletionsModel, RunConfig, Runner

import ohmnicall as telemetry
from ohmnicall import openai_agents
from ohmnicall._core.conventions import LLM_REQUEST_INSTRUCTIONS_SIZE, EventName
from ohmnicall.openai_agents import instrument_agents, instrument_model, with_usage
from tests.fake_openai import FakeOpenAI, async_client
from tests.openai_agents.served import MODEL

USER, SESSION = "alice", "session-1"  # raw, as the application reports them
INSTRUCTIONS = "Answer briefly."


@instrument_agents
def create_agent(model: Model | str | None) -> Agent:
    """An agent factory of the application."""
    return Agent(name="assistant", instructions=INSTRUCTIONS, model=model)


@instrument_agents
async def create_agent_async(model: Model) -> Agent:
    return Agent(name="assistant", instructions=INSTRUCTIONS, model=model)


async def run(agent: Agent) -> None:
    telemetry.user_turn_context(USER, SESSION, 1)
    with openai_agents.run():
        await Runner.run(agent, "What is the weather in Lyon?", run_config=RunConfig(model_settings=with_usage()))


def model_on(server: FakeOpenAI) -> Model:
    """A Model object the application builds itself."""
    return OpenAIChatCompletionsModel(model=MODEL, openai_client=async_client(server))


def assert_wrapped_call(server: FakeOpenAI, ohmnicall_telemetry, agent_name: str = "assistant") -> None:
    (request,) = server.requests
    assert request.headers["x-litellm-end-user-id"] == ohmnicall_telemetry.user_pseudonym(USER)
    assert request.headers["x-litellm-session-id"] == ohmnicall_telemetry.session_pseudonym(SESSION)
    assert request.headers["x-litellm-agent-id"] == agent_name
    assert request.headers["x-litellm-tags"] == "origin:user"
    (summary,) = ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)
    assert summary.attributes[LLM_REQUEST_INSTRUCTIONS_SIZE] == len(INSTRUCTIONS)


async def test_a_decorated_factory_wraps_the_agents_model(ohmnicall_telemetry):
    server = FakeOpenAI()
    await run(create_agent(model_on(server)))
    assert_wrapped_call(server, ohmnicall_telemetry)


async def test_a_clone_keeps_the_wrapped_model(ohmnicall_telemetry):
    server = FakeOpenAI()
    clone = create_agent(model_on(server)).clone(name="forecaster")
    await run(clone)
    assert_wrapped_call(server, ohmnicall_telemetry, agent_name="forecaster")


async def test_an_async_factory_wraps_the_agents_model(ohmnicall_telemetry):
    server = FakeOpenAI()
    await run(await create_agent_async(model_on(server)))
    assert_wrapped_call(server, ohmnicall_telemetry)


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_an_agent_with_a_model_name_is_unchanged():
    assert create_agent("gpt-4.1").model == "gpt-4.1"
    assert create_agent(None).model is None


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_model_wraps_once():
    model = model_on(FakeOpenAI())
    get_response = instrument_model(model).get_response
    assert instrument_model(model) is model
    assert model.get_response == get_response  # not wrapped a second time
    assert instrument_model("gpt-4.1") == "gpt-4.1"


def test_a_generator_is_refused():
    with pytest.raises(TypeError, match="not a generator"):

        @instrument_agents
        def agents():
            yield Agent(name="assistant")


def test_the_factory_keeps_its_name_and_docstring():
    assert create_agent.__name__ == "create_agent"
    assert create_agent.__doc__ == "An agent factory of the application."


def test_without_setup_everything_is_returned_as_is(ohmnicall_without_setup):
    model = model_on(FakeOpenAI())
    assert instrument_model(model) is model
    assert create_agent(model).model is model


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_the_instrumented_model_is_the_applications_own_object():
    """Its methods are wrapped in place: its type, its attributes and the methods the package does not wrap stay the
    application's."""
    built = model_on(FakeOpenAI())
    assert instrument_model(built) is built
    assert create_agent(built).model is built
    assert isinstance(built, OpenAIChatCompletionsModel)
