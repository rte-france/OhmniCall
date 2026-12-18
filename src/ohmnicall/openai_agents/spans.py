#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What the processor reads from an openai-agents span: its usage, tool call fingerprint and model call content."""

import json
from collections.abc import Mapping

from agents.tracing.span_data import GenerationSpanData, ResponseSpanData

from .._core.analysis import content, fingerprint
from .._core.analysis.fingerprint import Fingerprint
from .._core.recording import Usage


def _tokens(usage: Mapping[str, object], field: str) -> int | None:
    """The number of tokens in a field of the usage, None when it is not reported."""
    tokens = usage.get(field)
    return tokens if isinstance(tokens, int) else None


def _token_details(usage: Mapping[str, object], field: str) -> Mapping[str, object]:
    """The breakdown of the tokens in a field of the usage, empty when it is not reported."""
    details = usage.get(field)
    return details if isinstance(details, Mapping) else {}


def usage(usage: Mapping[str, object] | None) -> Usage | None:
    """A Chat Completions or Responses usage dict, as the SDK keeps it."""
    if not usage:
        return None
    input_details = _token_details(usage, "input_tokens_details")
    return Usage(
        input_tokens=_tokens(usage, "input_tokens") or 0,
        output_tokens=_tokens(usage, "output_tokens") or 0,
        cached_tokens=_tokens(usage, "cached_input_tokens") or _tokens(input_details, "cached_tokens") or 0,
        cache_write_tokens=_tokens(input_details, "cache_write_tokens"),
        reasoning_tokens=_tokens(_token_details(usage, "output_tokens_details"), "reasoning_tokens"),
    )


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


def _answer_content(answer: Mapping[str, object]) -> dict[str, str]:
    """The content of the model's answer to a Chat Completions call, which the SDK keeps as a dict:
    - received whole, OpenAI's ChatCompletionMessage;
    - streamed, OpenAI's Response, whose `output` lists the answer's items."""
    output_items = answer.get("output")
    if isinstance(output_items, list):
        return content.response_output(output_items)
    return content.chat_output([answer])


def llm_content(data: GenerationSpanData | ResponseSpanData) -> dict[str, str]:
    """A model call's content in the GenAI names (empty unless the SDK hands it over)."""
    attributes: dict[str, str] = {}
    if isinstance(data, GenerationSpanData):
        if data.input:
            attributes.update(content.chat_input(data.input))
        if data.output:
            (answer,) = data.output  # the SDK keeps one answer per call
            attributes.update(_answer_content(answer))
    else:  # response (Responses API)
        response = getattr(data, "response", None)
        if data.input:
            attributes.update(content.response_input(data.input, getattr(response, "instructions", None)))
        # The SDK keeps the response object either way: its input tells whether content is on.
        if response is not None and data.input:
            attributes.update(content.response_output(response.output))
    return attributes
