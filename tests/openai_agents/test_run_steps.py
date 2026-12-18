#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The steps of an openai-agents run, on the in-memory OpenAI server: a handoff, an agent used as a tool, a
guardrail, the tool path of each turn."""

import pytest
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    Runner,
    function_tool,
    input_guardrail,
)

import ohmnicall as telemetry
from ohmnicall import openai_agents
from ohmnicall._core.conventions import (
    AGENT_HANDOFF_FROM,
    AGENT_HANDOFF_INDEX,
    AGENT_HANDOFF_TO,
    ERROR_TYPE,
    EXCEPTION_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_USAGE_INPUT_TOKENS,
    GUARDRAIL_NAME,
    GUARDRAIL_TRIGGERED,
    REQUEST_COMPLEXITY,
    REQUEST_INTENT,
    RUN_HANDOFFS,
    RUN_LLM_CALLS,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    RUN_TOOL_INDEX,
    RUN_TURNS,
    SESSION_TOOL_SEQUENCE,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_CHAIN,
    TOOL_QUALIFIED_NAME,
    TRACE_PROVENANCE,
    EventName,
    Intent,
    Provenance,
    RunStatus,
    SpanName,
)
from tests.conftest import run_root
from tests.fake_openai import FakeOpenAI, answer_message, tool_call_message
from tests.openai_agents.served import run_config

USER, SESSION = "alice", "session-1"
QUESTION = "What is the weather in Lyon?"


@function_tool
def get_weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"


@function_tool
def get_load(region: str) -> str:
    """The load of a region."""
    return "42 MW"


@input_guardrail(name="on_topic")
def on_topic(context, agent, input) -> GuardrailFunctionOutput:
    """Trips on a question about the stock market."""
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered="stock market" in str(input))


async def run(agent: Agent, answers, message: str = QUESTION, turn_index: int = 1):
    """One message; the server gives these answers in order."""
    telemetry.user_turn_context(USER, SESSION, turn_index)
    with openai_agents.run():
        return await Runner.run(agent, message, run_config=run_config(FakeOpenAI(*answers)))


def expert() -> Agent:
    return Agent(name="expert", instructions="Answer with your tools.", tools=[get_weather, get_load])


def by_name(spans, name):
    return [s for s in spans if s.name == name]


TOTALS = {GEN_AI_AGENT_NAME, GEN_AI_USAGE_INPUT_TOKENS, REQUEST_COMPLEXITY, RUN_STATUS}


def totals_on_span_and_in_summary(ohmnicall_telemetry) -> tuple[dict, dict]:
    """What the run's root span and its summary event both give."""
    root = run_root(ohmnicall_telemetry.span_list()).attributes
    (summary,) = ohmnicall_telemetry.summaries()
    shared = set(root) & set(summary.attributes)
    return {key: root[key] for key in shared}, {key: summary.attributes[key] for key in shared}


async def test_a_handoff(ohmnicall_telemetry):
    triage = Agent(name="triage", instructions="Hand over.", handoffs=[expert()])
    result = await run(
        triage,
        [
            tool_call_message("transfer_to_expert"),
            tool_call_message("get_weather", city="Lyon"),
            answer_message("Sunny."),
        ],
    )
    assert result.last_agent.name == "expert"
    spans = ohmnicall_telemetry.span_list()
    (handoff,) = by_name(spans, SpanName.HANDOFF)
    assert (handoff.attributes[AGENT_HANDOFF_FROM], handoff.attributes[AGENT_HANDOFF_TO]) == ("triage", "expert")
    assert handoff.attributes[AGENT_HANDOFF_INDEX] == 1
    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert tool.attributes[GEN_AI_AGENT_NAME] == "expert"
    root = run_root(spans)
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_HANDOFFS], summary.attributes[RUN_TURNS]) == (1, 3)
    assert summary.attributes[RUN_LLM_CALLS] == 3
    on_span, in_summary = totals_on_span_and_in_summary(ohmnicall_telemetry)
    assert on_span == in_summary
    assert TOTALS | {SESSION_TOOL_SEQUENCE} <= set(on_span)
    assert root.attributes[REQUEST_INTENT] == summary.attributes[REQUEST_INTENT] == Intent.WEATHER


async def test_the_tool_path_starts_again_with_each_turn(ohmnicall_telemetry):
    """The next message answers a new question: its first tool does not follow the last one."""
    await run(
        expert(),
        [
            tool_call_message("get_weather", city="Lyon"),
            tool_call_message("get_load", region="north"),
            answer_message("Done."),
        ],
    )
    await run(expert(), [tool_call_message("get_load", region="south"), answer_message("Done.")], turn_index=2)
    first, second, third = [e.attributes for e in ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)]
    assert [list(first[TOOL_CHAIN]), list(second[TOOL_CHAIN])] == [
        ["tool.get_weather"],
        ["tool.get_weather", "tool.get_load"],
    ]
    assert [first[RUN_TOOL_INDEX], second[RUN_TOOL_INDEX]] == [1, 2]
    assert (third[SESSION_TURN_INDEX], third[RUN_TOOL_INDEX], list(third[TOOL_CHAIN])) == (2, 1, ["tool.get_load"])
    spans = sorted(by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL), key=lambda s: s.start_time)
    assert [e[TOOL_ARGS_HASH] for e in (first, second, third)] == [s.attributes[TOOL_ARGS_HASH] for s in spans]


async def test_an_agent_used_as_a_tool_is_a_nested_run(ohmnicall_telemetry):
    writer = Agent(name="report_writer", instructions="Write the report.")
    main = Agent(
        name="main",
        instructions="Answer.",
        tools=[writer.as_tool(tool_name="write_report", tool_description="Write a report.")],
    )
    await run(
        main, [tool_call_message("write_report", input="the load"), answer_message("Report."), answer_message("Done.")]
    )
    spans = ohmnicall_telemetry.span_list()
    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert tool.attributes[TOOL_QUALIFIED_NAME] == "tool.write_report"
    runs = {s.attributes[TRACE_PROVENANCE]: s for s in by_name(spans, SpanName.AGENT_RUN)}
    assert set(runs) == set(Provenance)
    assert runs[Provenance.SUBAGENT].parent.span_id == tool.context.span_id  # the run inside the tool
    agents = {s.attributes[GEN_AI_AGENT_NAME]: s for s in by_name(spans, SpanName.AGENT)}
    assert agents["report_writer"].attributes[TRACE_PROVENANCE] == Provenance.SUBAGENT
    (summary,) = ohmnicall_telemetry.summaries()  # one summary: the nested run belongs to the main one
    assert summary.attributes[RUN_TOOL_CALLS] == 1


async def test_a_tripped_guardrail_fails_the_run(ohmnicall_telemetry):
    agent = Agent(name="main", instructions="Answer.", input_guardrails=[on_topic])
    with pytest.raises(InputGuardrailTripwireTriggered):
        await run(agent, [answer_message("Buy.")], message="Advice on the stock market?")
    spans = ohmnicall_telemetry.span_list()
    (guardrail,) = by_name(spans, SpanName.GUARDRAIL)
    assert guardrail.attributes[GUARDRAIL_NAME] == "on_topic"
    assert guardrail.attributes[GUARDRAIL_TRIGGERED] is True
    root = run_root(spans)
    assert root.attributes[RUN_STATUS] == RunStatus.ERROR
    on_span, in_summary = totals_on_span_and_in_summary(ohmnicall_telemetry)
    assert on_span == in_summary
    assert TOTALS | {ERROR_TYPE, EXCEPTION_TYPE} <= set(on_span)
