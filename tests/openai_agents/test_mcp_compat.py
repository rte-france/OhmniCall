#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""MCP workarounds (mcp_compat.py): what they fix, and sentinels telling when to remove them."""

import inspect
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from agents import Agent, Runner
from agents.mcp import MCPServerStdio
from agents.mcp.util import MCPUtil
from mcp.shared import jsonrpc_dispatcher
from mcp.shared.exceptions import MCPError
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

import ohmnicall as telemetry
from ohmnicall import openai_agents
from ohmnicall.core.conventions import (
    ERROR_TYPE,
    GEN_AI_OPERATION_NAME,
    GEN_AI_TOOL_NAME,
    MCP_METHOD_NAME,
    RUN_STATUS,
    RUN_TOOL_ERRORS,
    TOOL_ARGS_HASH,
    TOOL_QUALIFIED_NAME,
    ErrorType,
    McpMethod,
    RunStatus,
    SpanName,
)
from ohmnicall.core.recording.mcp_compat import MCP_SDK_SCOPE, McpClientSpanProcessor
from ohmnicall.openai_agents import instrument_mcp_server
from tests.fake_openai import FakeOpenAI, answer_message, tool_call_message
from tests.openai_agents.served import run_config

GRID_SERVER = str(Path(__file__).parent / "grid_server.py")


def _finished(scope: str, names: list[str]) -> dict[str, Mapping[str, Any]]:
    """The attributes of each finished span, by span name."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(McpClientSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer(scope)
    for name in names:
        method = name.removeprefix("MCP send ").split(" ")[0]
        with tracer.start_as_current_span(name, kind=SpanKind.CLIENT, attributes={MCP_METHOD_NAME: method}):
            pass
    return {s.name: s.attributes or {} for s in exporter.get_finished_spans()}


def test_mcp_client_spans_follow_the_convention():
    spans = _finished(
        MCP_SDK_SCOPE, ["MCP send tools/call define", "MCP send tools/list", "tools/call already_aligned"]
    )
    call = spans["tools/call define"]
    assert call[GEN_AI_TOOL_NAME] == "define"
    assert GEN_AI_OPERATION_NAME not in call  # the tool call is the package's tool_call span
    assert GEN_AI_TOOL_NAME not in spans[McpMethod.TOOLS_LIST]
    assert GEN_AI_TOOL_NAME not in spans["tools/call already_aligned"]


def test_other_scopes_are_untouched():
    assert "MCP send tools/call define" in _finished("other", ["MCP send tools/call define"])


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_instrument_mcp_server_chains_and_is_idempotent():
    built = MCPServerStdio(
        params={"command": sys.executable},
        name="grid",
        custom_data_extractor=lambda context: {"tool": context.tool_name},
    )
    server = instrument_mcp_server(instrument_mcp_server(built))
    first = server.custom_data_extractor
    assert instrument_mcp_server(server).custom_data_extractor is first


async def test_an_mcp_tool_answering_is_error_is_a_failed_tool_call(ohmnicall_telemetry):
    server = instrument_mcp_server(
        MCPServerStdio(params={"command": sys.executable, "args": [GRID_SERVER]}, name="grid")
    )
    async with server:
        agent = Agent(name="main", instructions="Answer.", mcp_servers=[server])
        config = run_config(FakeOpenAI(tool_call_message("define", term="zorglub"), answer_message("Unknown term.")))
        telemetry.user_turn_context("alice", "session-1", 1)
        with openai_agents.run():
            await Runner.run(agent, "What is a zorglub?", run_config=config)
    (define,) = [s for s in ohmnicall_telemetry.span_list() if s.name == SpanName.TOOL_CALL]
    assert define.attributes[TOOL_QUALIFIED_NAME] == "tool.grid.define"
    assert define.attributes[ERROR_TYPE] == ErrorType.TOOL
    assert define.attributes[MCP_METHOD_NAME] == McpMethod.TOOLS_CALL
    assert len(define.attributes[TOOL_ARGS_HASH]) == 16  # MCP tool calls are fingerprinted too
    assert define.status.status_code == StatusCode.ERROR
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_TOOL_ERRORS] == 1
    assert summary.attributes[RUN_STATUS] == RunStatus.OK  # the model got the error and answered


CLIENT_TIME_LIMIT_S = 0.5  # far under the grid server's slow tool


async def run_mcp_tool(tool: str) -> None:
    """A run whose model calls one tool of the grid server, then answers."""
    server = instrument_mcp_server(
        MCPServerStdio(
            params={"command": sys.executable, "args": [GRID_SERVER]},
            name="grid",
            client_session_timeout_seconds=CLIENT_TIME_LIMIT_S,
        )
    )
    async with server:
        agent = Agent(name="main", instructions="Answer.", mcp_servers=[server])
        config = run_config(FakeOpenAI(tool_call_message(tool), answer_message("The grid is not answering.")))
        telemetry.user_turn_context("alice", "session-1", 1)
        with openai_agents.run():
            await Runner.run(agent, "What is the load?", run_config=config)


def failed_tool_call(ohmnicall_telemetry):
    (call,) = [s for s in ohmnicall_telemetry.span_list() if s.name == SpanName.TOOL_CALL]
    assert call.status.status_code == StatusCode.ERROR
    return call


async def test_an_mcp_call_over_the_client_time_limit_is_a_timeout(ohmnicall_telemetry):
    """The MCP client raises MCPError -32001; openai-agents turns it into a text for the model before ending the tool
    call's span: the type comes from the exception, not tool_error."""
    await run_mcp_tool("slow")
    assert failed_tool_call(ohmnicall_telemetry).attributes[ERROR_TYPE] == ErrorType.TIMEOUT
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK  # the model got the error and answered


async def test_an_mcp_call_losing_its_connection_is_unavailable(ohmnicall_telemetry):
    """The server stops during the call (MCPError -32000); the next turn's tool list fails the run."""
    with pytest.raises(MCPError):
        await run_mcp_tool("crash")
    assert failed_tool_call(ohmnicall_telemetry).attributes[ERROR_TYPE] == ErrorType.UNAVAILABLE
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes[ERROR_TYPE]) == (RunStatus.ERROR, ErrorType.UNAVAILABLE)


async def test_the_application_table_types_an_mcp_call_failing_in_the_client(
    ohmnicall_telemetry, set_application_error_classes
):
    set_application_error_classes({ErrorType.INVALID_PARAMETERS: [MCPError]})  # comes before the package's MCP rules
    await run_mcp_tool("slow")
    assert failed_tool_call(ohmnicall_telemetry).attributes[ERROR_TYPE] == ErrorType.INVALID_PARAMETERS


# --- Sentinels: when one fails, upstream changed; check whether the workaround is still needed.


def test_sentinel_mcp_sdk_still_names_client_spans_mcp_send():
    assert 'f"MCP send {method}' in inspect.getsource(jsonrpc_dispatcher)


def test_sentinel_agents_still_ignores_mcp_is_error():
    assert "set_error" not in inspect.getsource(MCPUtil.invoke_mcp_tool)
