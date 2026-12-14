#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The mcp_list_tools span: an MCP server's tools listed for an agent."""

from typing import override

from ..conventions import MCP_METHOD_NAME, MCP_TOOLS_COUNT, TOOL_MCP_SERVER, ErrorType, McpMethod
from ..names import normalize_name
from .handler import SpanHandler
from .state import OpenSpan, RunState, SpanEnd, clean


class McpListTools(SpanHandler):
    @override
    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        state.mcp_list_tools += 1
        span.otel.set_attributes(
            clean(
                {
                    TOOL_MCP_SERVER: normalize_name(end.mcp_server),
                    MCP_METHOD_NAME: McpMethod.TOOLS_LIST,
                    MCP_TOOLS_COUNT: end.tools_count,
                }
            )
        )
