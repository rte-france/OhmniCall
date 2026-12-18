#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""SDKs combined in one application: a single run per message, the outermost one, and each call counted
once. Not a documented use: the package keeps the data right if an application does it anyway."""

from agents import RunConfig, Runner, function_tool, trace
from agents.models.openai_provider import OpenAIProvider as AgentsOpenAIProvider
from httpx2 import Client, MockTransport
from openai import OpenAI

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    GEN_AI_AGENT_NAME,
    GEN_AI_TOOL_NAME,
    PLAN_NUMBER,
    PLAN_PLANS,
    RUN_LLM_CALLS,
    RUN_TOOL_CALLS,
    TRACE_PROVENANCE,
    Provenance,
    SpanName,
)
from ohmnicall.openai import instrument_client, run
from ohmnicall.openai_agents import instrument_model_provider
from ohmnicall.openai_agents import run as openai_agents_run
from ohmnicall.pydantic_ai import run as pydantic_ai_run
from tests.conftest import run_root
from tests.cross_sdk.scenarios import (
    openai_agents_agent,
    pydantic_ai_agent,
    run_openai_agents,
    run_openai_agents_alone,
    run_pydantic_ai,
)
from tests.fake_openai import FakeOpenAI, async_client, tool_call_message
from tests.openai_agents.served import run_config


def by_name(spans, name):
    return [s for s in spans if s.name == name]


def single_run(ohmnicall_telemetry):
    """The message's one run: its root span, its nested runs (agents used as tools), its summary; one trace."""
    spans = ohmnicall_telemetry.span_list()
    assert len({s.context.trace_id for s in spans}) == 1
    nested = [s for s in by_name(spans, SpanName.AGENT_RUN) if s.attributes[TRACE_PROVENANCE] == Provenance.SUBAGENT]
    (summary,) = ohmnicall_telemetry.summaries()
    return run_root(spans), nested, summary.attributes


async def test_an_openai_agents_run_inside_an_openai_run_is_a_subagent(ohmnicall_telemetry):
    with run("chat"):
        await run_openai_agents(FakeOpenAI(tool_call_message("weather", city="Lyon")))
    root, nested, summary = single_run(ohmnicall_telemetry)
    assert root.attributes[GEN_AI_AGENT_NAME] == "chat"
    assert len(nested) == 1
    assert summary[RUN_LLM_CALLS] == 2 and summary[RUN_TOOL_CALLS] == 1


async def test_a_pydantic_ai_run_inside_an_openai_run_is_a_subagent(ohmnicall_telemetry):
    with run("chat"):
        await run_pydantic_ai(FakeOpenAI(tool_call_message("weather", city="Lyon")))
    root, nested, summary = single_run(ohmnicall_telemetry)
    assert root.attributes[GEN_AI_AGENT_NAME] == "chat"
    assert len(nested) == 1
    assert summary[RUN_LLM_CALLS] == 2 and summary[RUN_TOOL_CALLS] == 1


async def test_a_pydantic_ai_agent_called_from_an_openai_agents_tool(ohmnicall_telemetry):
    expert = pydantic_ai_agent(FakeOpenAI(tool_call_message("make_plan", steps=["look", "answer"])), name="expert")

    @expert.tool_plain
    def make_plan(steps: list[str]) -> str:
        """Plan the answer."""
        telemetry.plan(steps, "expert")  # inside the innermost run: the Pydantic AI tool call
        return "ok"

    @function_tool
    async def ask_expert(question: str) -> str:
        """Ask the expert."""
        return (await expert.run(question)).output

    agent = openai_agents_agent(tools=[ask_expert])
    await run_openai_agents(FakeOpenAI(tool_call_message("ask_expert", question="Lyon ?")), agent=agent)
    root, _, summary = single_run(ohmnicall_telemetry)
    assert root.attributes[GEN_AI_AGENT_NAME] == "meteo"
    assert summary[RUN_LLM_CALLS] == 4 and summary[RUN_TOOL_CALLS] == 2
    (plan,) = summary[PLAN_PLANS]
    assert plan["declared_by"] == "expert"
    tools = {s.attributes[GEN_AI_TOOL_NAME]: s for s in by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)}
    assert tools["make_plan"].attributes[PLAN_NUMBER] == 1


async def test_an_openai_agents_run_called_from_a_pydantic_ai_tool(ohmnicall_telemetry):
    assistant = pydantic_ai_agent(FakeOpenAI(tool_call_message("ask_assistant", question="Lyon ?")), name="front")

    @assistant.tool_plain
    async def ask_assistant(question: str) -> str:
        """Ask the assistant."""
        result = await run_openai_agents(FakeOpenAI(tool_call_message("weather", city="Lyon")), question=question)
        return result.final_output

    with pydantic_ai_run():
        await assistant.run("What is the weather in Lyon?")
    root, _, summary = single_run(ohmnicall_telemetry)
    assert root.attributes[GEN_AI_AGENT_NAME] == "front"
    assert summary[RUN_LLM_CALLS] == 4 and summary[RUN_TOOL_CALLS] == 2


async def test_openai_agents_with_an_instrumented_client_counts_each_call_once(ohmnicall_telemetry):
    client = instrument_client(async_client(FakeOpenAI(tool_call_message("weather", city="Lyon"))))
    config = RunConfig(
        model="gpt-test",
        model_provider=instrument_model_provider(AgentsOpenAIProvider(openai_client=client, use_responses=False)),
    )
    with openai_agents_run():
        await Runner.run(openai_agents_agent(), "What is the weather in Lyon?", run_config=config)
    assert len(by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)) == 2


async def test_pydantic_ai_with_an_instrumented_client_counts_each_call_once(ohmnicall_telemetry):
    server = FakeOpenAI(tool_call_message("weather", city="Lyon"))
    with pydantic_ai_run():
        await pydantic_ai_agent(server, client=instrument_client(async_client(server))).run("What is the weather?")
    assert len(by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)) == 2


def call_the_model() -> None:
    """A model call of the application's own, with the OpenAI SDK."""
    http = Client(transport=MockTransport(FakeOpenAI()))
    client = instrument_client(OpenAI(api_key="fake", base_url="http://fake/v1", http_client=http))
    client.chat.completions.create(model="gpt-test", messages=[{"role": "user", "content": "Weather?"}])


async def test_a_call_in_an_openai_agents_trace_outside_its_runs_is_recorded(ohmnicall_telemetry):
    with openai_agents_run(), trace("workflow"):
        await run_openai_agents_alone(FakeOpenAI())
        call_the_model()  # no span of the SDK in progress: no adapter would report it
    assert len(by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)) == 2


async def test_a_call_after_a_streamed_openai_agents_run_is_recorded(ohmnicall_telemetry):
    """The SDK's spans start and end in its own task: none stays the current one in the application's."""
    with openai_agents_run():
        result = Runner.run_streamed(openai_agents_agent(), "Weather?", run_config=run_config(FakeOpenAI()))
        async for _ in result.stream_events():
            pass
        call_the_model()
    calls = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    root = run_root(ohmnicall_telemetry.span_list())
    assert [call.parent.span_id == root.context.span_id for call in calls] == [False, True]
