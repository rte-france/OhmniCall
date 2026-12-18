#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's spans are the current OTel span while they are open: what runs inside a step of a run (a library's
span, the MCP SDK's client spans) hangs under that step, in the run's trace, with no web request around the run."""

import logging
import sys
from pathlib import Path

from agents import Agent, GuardrailFunctionOutput, Runner, function_tool, input_guardrail
from agents.mcp import MCPServerStdio
from opentelemetry import trace
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai.models.test import TestModel

import ohmnicall as telemetry
from ohmnicall._core.conventions import SpanName
from ohmnicall.openai_agents import instrument_mcp_server, run
from ohmnicall.pydantic_ai import run as pydantic_ai_run
from ohmnicall.pydantic_ai import telemetry_capability
from tests.fake_openai import FakeOpenAI, answer_message, tool_call, tool_call_message, tool_calls_message
from tests.openai_agents.served import run_config

GRID_SERVER = str(Path(__file__).parents[1] / "openai_agents" / "grid_server.py")
# The library's instrumentation scope.
LIBRARY = "a.library"


def library_span(step: str) -> None:
    """What a library instrumented with OpenTelemetry does inside a step: a span of its own. Its tracer is taken from
    the global provider of the test: each test has its own."""
    with trace.get_tracer(LIBRARY).start_as_current_span(f"library.{step}"):
        pass


@function_tool
def lookup(term: str) -> str:
    """Look a term up."""
    library_span("function_tool")
    return "found"


@function_tool
def inner_lookup(term: str) -> str:
    """The tool of an agent used as a tool."""
    library_span("agent_as_tool")
    return "found"


@input_guardrail
def on_topic(context, agent, input):
    library_span("guardrail")
    return GuardrailFunctionOutput(output_info=None, tripwire_triggered=False)


@telemetry.traced_tool
def own_tool(term: str) -> str:
    """A tool the application calls itself, in its run()."""
    library_span("own_tool")
    return "found"


def tree(ohmnicall_telemetry):
    """Each span outside the package: its parent's name, and whether it is in the trace of a run."""
    spans = ohmnicall_telemetry.span_list()
    names = {span.context.span_id: span.name for span in spans}
    runs = {span.context.trace_id for span in spans if span.name == SpanName.AGENT_RUN and span.parent is None}
    return {
        span.name: (names.get(span.parent.span_id) if span.parent else None, span.context.trace_id in runs)
        for span in spans
        if span.instrumentation_scope is not None
        and span.instrumentation_scope.name != "ohmnicall"
        and span.name.split(" ")[0] not in ("server/discover", "initialize")  # the server's start-up, outside any run
    }


async def test_openai_agents_steps_without_a_web_request(ohmnicall_telemetry, caplog):
    server = instrument_mcp_server(
        MCPServerStdio(params={"command": sys.executable, "args": [GRID_SERVER]}, name="grid")
    )
    async with server:
        inner = Agent(name="inner", instructions="Look up.", tools=[inner_lookup])
        agent = Agent(
            name="main",
            instructions="Answer.",
            mcp_servers=[server],
            input_guardrails=[on_topic],
            tools=[lookup, inner.as_tool(tool_name="ask_inner", tool_description="Ask the inner agent.")],
        )
        server = FakeOpenAI(
            tool_calls_message(tool_call("lookup", term="mw"), tool_call("get_load", region="north")),
            tool_call_message("ask_inner", input="mw"),
            tool_call_message("inner_lookup", term="mw"),  # the inner agent
            answer_message("Found."),
            answer_message("Done."),
        )
        config = run_config(server)
        telemetry.user_turn_context("alice", "session-1", 1)
        with caplog.at_level(logging.ERROR, logger="opentelemetry.context"):
            with run():
                await Runner.run(agent, "What is a MW?", run_config=config)
                library_span("application_code_in_run")
                own_tool("mw")

    spans = tree(ohmnicall_telemetry)
    assert spans["library.function_tool"] == (SpanName.TOOL_CALL, True)
    assert spans["tools/call get_load"] == (SpanName.TOOL_CALL, True)
    assert spans["tools/list"] == (SpanName.MCP_LIST_TOOLS, True)
    assert spans["library.guardrail"] == (SpanName.GUARDRAIL, True)
    assert spans["library.agent_as_tool"] == (SpanName.TOOL_CALL, True)
    assert spans["library.application_code_in_run"] == (SpanName.AGENT_RUN, True)
    assert spans["library.own_tool"] == (SpanName.TOOL_CALL, True)
    assert not caplog.records  # every span left the context where it entered it
    assert trace.get_current_span() is trace.INVALID_SPAN  # and nothing stays current after the run


async def test_pydantic_ai_tool_without_a_web_request(ohmnicall_telemetry):
    def lookup(term: str) -> str:
        """Look a term up."""
        library_span("pydantic_ai_tool")
        return "found"

    agent = PydanticAgent(TestModel(), name="pyd", tools=[lookup], capabilities=[telemetry_capability()])
    telemetry.user_turn_context("alice", "session-1", 2)
    with pydantic_ai_run():
        await agent.run("What is a MW?")

    assert tree(ohmnicall_telemetry)["library.pydantic_ai_tool"] == (SpanName.TOOL_CALL, True)
    assert trace.get_current_span() is trace.INVALID_SPAN
