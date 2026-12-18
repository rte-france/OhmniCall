#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Workarounds for MCP telemetry gaps in mcp 2.3 and openai-agents 0.24.

- The MCP SDK names its client spans "MCP send <method> [<target>]" instead of the OTel MCP
  convention "<method> [<target>]", and does not set gen_ai.tool.name. Its gen_ai.operation.name
  stays unset: the tool call is the package's tool_call span, which encloses it; an execute_tool
  here would count each MCP tool call twice.
- openai-agents does not flag the function span when an MCP tool answers isError=true: the flag
  only reaches the server's custom_data_extractor, which runs inside that function span. The fix
  lives in the openai-agents adapter (openai_agents/api.py), next to the fingerprint of MCP tool calls,
  which is not a workaround and stays.

Every fix is conditional, so it turns into a no-op once upstream is fixed. Remove this module
when the sentinels in tests/test_mcp_compat.py fail; dashboards depend on the convention only.
"""

from typing import override

from opentelemetry.context import Context
from opentelemetry.sdk.trace import Span, SpanProcessor

from ..conventions import GEN_AI_TOOL_NAME, McpMethod

MCP_SDK_SCOPE = "mcp-python-sdk"
_LEGACY_PREFIX = "MCP send "


class McpClientSpanProcessor(SpanProcessor):
    """Renames MCP SDK client spans and adds the tool's name, at span start."""

    @override
    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        scope = span.instrumentation_scope
        if scope is None or scope.name != MCP_SDK_SCOPE or not span.name.startswith(_LEGACY_PREFIX):
            return
        name = span.name[len(_LEGACY_PREFIX) :]
        span.update_name(name)
        method, _, target = name.partition(" ")
        if method == McpMethod.TOOLS_CALL and target and GEN_AI_TOOL_NAME not in (span.attributes or {}):
            span.set_attribute(GEN_AI_TOOL_NAME, target)
