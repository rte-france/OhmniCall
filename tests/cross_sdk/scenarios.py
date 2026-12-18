#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The same agent with each supported SDK, against the in-memory OpenAI server: one question, one tool
call (weather in a city), two model calls. Agent name, instructions and tool are the same everywhere."""

import json
from typing import cast

from agents import Agent as AgentsAgent
from agents import RunConfig, Runner, function_tool
from agents.models.openai_provider import OpenAIProvider as AgentsOpenAIProvider
from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider as PydanticOpenAIProvider

import ohmnicall as telemetry
from ohmnicall.openai import instrument_client, run
from ohmnicall.openai_agents import instrument_model_provider, with_usage
from ohmnicall.openai_agents import run as openai_agents_run
from ohmnicall.pydantic_ai import run as pydantic_ai_run
from ohmnicall.pydantic_ai import telemetry_capability
from tests.fake_openai import FakeOpenAI, async_client

AGENT = "meteo"
INSTRUCTIONS = "You are a weather forecaster."
QUESTION = "What is the weather in Lyon?"
TOOLS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "The weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def weather_now(city: str) -> str:
    """The weather in a city."""
    return "12 °C"


def openai_agents_agent(name: str = AGENT, tools=None) -> AgentsAgent:
    return AgentsAgent(
        name=name,
        instructions=INSTRUCTIONS,
        tools=tools or [function_tool(weather_now, name_override="weather")],
    )


async def run_openai_agents_alone(
    server: FakeOpenAI, question: str = QUESTION, agent: AgentsAgent | None = None, agent_name: str = AGENT
):
    """openai-agents with its Chat Completions model, through the package's model provider, without the application's
    run() around it: a misuse the package reports."""
    client = async_client(server)
    config = RunConfig(
        model="gpt-test",
        trace_include_sensitive_data=True,
        model_provider=instrument_model_provider(AgentsOpenAIProvider(openai_client=client, use_responses=False)),
        model_settings=with_usage(),
    )
    return await Runner.run(agent or openai_agents_agent(agent_name), question, run_config=config)


async def run_openai_agents(
    server: FakeOpenAI, question: str = QUESTION, agent: AgentsAgent | None = None, agent_name: str = AGENT
):
    """The same, in the application's run(), as the guides require."""
    with openai_agents_run():
        return await run_openai_agents_alone(server, question, agent, agent_name)


def pydantic_ai_agent(server: FakeOpenAI, name: str = AGENT, client: AsyncOpenAI | None = None) -> PydanticAgent:
    client = client or async_client(server)
    model = OpenAIChatModel("gpt-test", provider=PydanticOpenAIProvider(openai_client=client))
    agent = PydanticAgent(model, name=name, instructions=INSTRUCTIONS, capabilities=[telemetry_capability()])
    agent.tool_plain(name="weather")(weather_now)
    return agent


async def run_pydantic_ai_alone(server: FakeOpenAI, question: str = QUESTION, agent_name: str = AGENT):
    """Pydantic AI without the application's run() around it: a misuse the package reports."""
    return await pydantic_ai_agent(server, agent_name).run(question)


async def run_pydantic_ai(server: FakeOpenAI, question: str = QUESTION, agent_name: str = AGENT):
    """Pydantic AI in the application's run(), as the guides require."""
    with pydantic_ai_run():
        return await run_pydantic_ai_alone(server, question, agent_name)


@telemetry.traced_tool
def weather(city: str) -> str:
    """The weather in a city."""
    return weather_now(city)


async def run_openai(server: FakeOpenAI, question: str = QUESTION, agent_name: str = AGENT):
    """The OpenAI SDK alone: the application's own tool loop, in a run it marks."""
    client = instrument_client(async_client(server))
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": question},
    ]
    with run(agent_name):
        first = await client.chat.completions.create(model="gpt-test", messages=messages, tools=TOOLS)
        answer = first.choices[0].message
        messages.append(cast(ChatCompletionAssistantMessageParam, answer.model_dump(exclude_none=True)))
        for call in answer.tool_calls or []:
            assert isinstance(call, ChatCompletionMessageFunctionToolCall)
            result = weather(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return await client.chat.completions.create(model="gpt-test", messages=messages, tools=TOOLS)


RUNNERS = {"openai-agents": run_openai_agents, "pydantic-ai": run_pydantic_ai, "openai": run_openai}
# The run() an application of each library puts around its code (the OpenAI SDK alone: the named run).
APPLICATION_RUNS = {
    "openai-agents": openai_agents_run,
    "pydantic-ai": pydantic_ai_run,
    "openai": lambda: run(AGENT),
}
