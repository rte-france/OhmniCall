#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""openai-agents' MCP spans: the tools a server lists, its name and its tools', normalized in the spans and the tool
call event."""

from agents.tracing import function_span, mcp_tools_span, trace

import ohmnicall as telemetry
from ohmnicall import openai_agents
from ohmnicall._core.conventions import (
    GEN_AI_TOOL_NAME,
    MCP_METHOD_NAME,
    MCP_TOOLS_COUNT,
    RUN_MCP_LIST_TOOLS,
    TOOL_MCP_SERVER,
    TOOL_QUALIFIED_NAME,
    EventName,
    McpMethod,
    SpanName,
)


def test_the_tools_an_mcp_server_lists_are_counted(ohmnicall_telemetry):
    telemetry.user_turn_context("alice", "session-1", 1)
    with openai_agents.run(), trace("study"):
        with mcp_tools_span(server="grid", result=["define", "slow"]):
            pass
        with mcp_tools_span(server="grid"):  # the listing gave nothing
            pass
    listed, without_result = [span.attributes or {} for span in ohmnicall_telemetry.span_list()][:2]
    assert (listed[TOOL_MCP_SERVER], listed[MCP_METHOD_NAME]) == ("grid", McpMethod.TOOLS_LIST)
    assert listed[MCP_TOOLS_COUNT] == 2
    assert MCP_TOOLS_COUNT not in without_result
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_MCP_LIST_TOOLS] == 2


def test_an_mcp_server_name_is_normalized_in_every_signal(ohmnicall_telemetry):
    server = "PyPowsybl MCP Server"
    telemetry.user_turn_context("alice", "session-1", 1)
    with openai_agents.run(), trace("study"):
        with mcp_tools_span(server=server, result=["pypowsybl__run_loadflow"]):
            pass
        with function_span("pypowsybl__run_loadflow") as span:
            span.span_data.mcp_data = {"server": server}
    spans = {span.name: span.attributes or {} for span in ohmnicall_telemetry.span_list()}
    assert spans[SpanName.MCP_LIST_TOOLS][TOOL_MCP_SERVER] == "pypowsybl_mcp_server"
    call = spans[SpanName.TOOL_CALL]
    assert call[TOOL_MCP_SERVER] == "pypowsybl_mcp_server"
    assert call[TOOL_QUALIFIED_NAME] == "tool.pypowsybl_mcp_server.pypowsybl__run_loadflow"
    (event,) = ohmnicall_telemetry.summaries(EventName.TOOL_CALL_SUMMARY)
    assert event.attributes[TOOL_QUALIFIED_NAME] == call[TOOL_QUALIFIED_NAME]


def test_a_tool_name_is_normalized_with_its_case(ohmnicall_telemetry):
    telemetry.user_turn_context("alice", "session-1", 1)
    with openai_agents.run(), trace("study"), function_span("Network.getInfo") as span:
        span.span_data.mcp_data = {"server": "grid"}
    (call,) = [span.attributes or {} for span in ohmnicall_telemetry.span_list() if span.name == SpanName.TOOL_CALL]
    assert call[TOOL_QUALIFIED_NAME] == "tool.grid.Network_getInfo"
    assert call[GEN_AI_TOOL_NAME] == "Network.getInfo"  # the raw name
