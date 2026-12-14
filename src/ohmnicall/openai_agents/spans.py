#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What the processor reads from an openai-agents span: its usage, error type, tool call fingerprint and model call
content."""

import json
from typing import Any

from agents.tracing import SpanError
from agents.tracing.span_data import GenerationSpanData, SpanData

from ..core.analysis import content, fingerprint
from ..core.analysis.fingerprint import Fingerprint
from ..core.conventions import ErrorType
from ..core.errors.rules import match_openai_agents_error_rules
from ..core.recording import Usage
from .span_kinds import ERROR_TYPES

# openai-agents gives a span's error as text only, never the exception: its fixed span messages and its exceptions'
# texts (in the error's data when the run traces sensitive data) name the failure (core/errors/rules.py).
_EXCEPTION_TEXT = "error"  # the key of the exception's text in a span error's data


def usage(usage: dict[str, Any] | None) -> Usage | None:
    """A Chat Completions or Responses usage dict, as the SDK keeps it."""
    if not usage:
        return None
    input_details = usage.get("input_tokens_details") or {}
    return Usage(
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        cached_tokens=int(usage.get("cached_input_tokens", input_details.get("cached_tokens", 0)) or 0),
        cache_write_tokens=input_details.get("cache_write_tokens"),
        reasoning_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
    )


def error_type(data: SpanData, error: SpanError) -> ErrorType:
    details = error["data"] or {}
    error_message = f"{error['message']} {details.get(_EXCEPTION_TEXT, '')}"
    if error_type := match_openai_agents_error_rules(error_message):
        return error_type
    return ERROR_TYPES.get(type(data), ErrorType.OTHER)


def args_hash(tool: str, mcp_server: str | None, arguments: str | None) -> Fingerprint | None:
    """The fingerprint of a tool call from the arguments the SDK hands over (with sensitive data on), as
    @traced_tool and the MCP hook compute it."""
    if not arguments:
        return None
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    return fingerprint.args_hash(tool, parsed, mcp_server)


def llm_content(data: Any) -> dict[str, str]:
    """A model call's content in the GenAI names (empty unless the SDK hands it over)."""
    attributes: dict[str, str] = {}
    if isinstance(data, GenerationSpanData):
        if data.input:
            attributes.update(content.chat_input(data.input))
        if data.output:
            attributes.update(content.chat_output(data.output))
    else:  # response (Responses API)
        response = getattr(data, "response", None)
        if data.input:
            attributes.update(content.response_input(data.input, getattr(response, "instructions", None)))
        # The SDK keeps the response object either way: its input tells whether content is on.
        if response is not None and data.input:
            attributes.update(content.response_output(response.output))
    return attributes
