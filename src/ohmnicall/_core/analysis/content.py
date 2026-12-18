#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Conversation content in the OpenTelemetry GenAI format: only when content is on.

The SDK hands spans their content only with trace_include_sensitive_data=True (the app's RunConfig).
The recorder reads the question from it (language, intent) and, when content is on
(TelemetryConfig.capture_message_content), writes it with the GenAI semantic convention names, JSON-encoded:
- gen_ai.system_instructions: [{"type": "text", "content": ...}]
- gen_ai.input.messages / gen_ai.output.messages: [{"role": ..., "parts": [...]}], parts being
  {"type": "text", "content"}, {"type": "tool_call", "id", "name", "arguments"} or
  {"type": "tool_call_response", "id", "response"};
- gen_ai.tool.call.arguments / gen_ai.tool.call.result on tool calls.
Alloy sends it on to the content tool (Langfuse) and deletes it before Tempo and Loki.
"""

import json
from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum

from pydantic_core import to_jsonable_python

from ..conventions import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_CALL_RESULT,
    PartType,
    Role,
)


class ItemType(StrEnum):
    """An item's type in the Responses API (OpenAI): the ones read as messages."""

    MESSAGE = "message"
    FUNCTION_CALL = "function_call"
    FUNCTION_CALL_OUTPUT = "function_call_output"


def _jsonable(value: object) -> object:
    """What stands in the JSON for an object json does not know. An iterator is never read: it would be empty for the
    application."""
    return type(value).__name__ if isinstance(value, Iterator) else to_jsonable_python(value, fallback=str)


def json_text(value: object) -> str:
    """Content as compact JSON: pydantic models and dataclasses as structured JSON, an iterator (a generator, a file, a
    database cursor) as its class's name, any other unknown object as its str. Raises TypeError for a dict key JSON
    does not have (a date, a tuple), ValueError for a structure that contains itself."""
    return json.dumps(value, default=_jsonable, ensure_ascii=False, separators=(",", ":"))


def _arguments(raw: object) -> object:
    """Tool arguments arrive as a JSON string: keep them structured when they parse."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def _mappings(value: object) -> list[Mapping[str, object]]:
    """The mappings a JSON list holds; none for any other value."""
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, Iterable) else []


def _text(content: object) -> str | None:
    """Chat Completions content: a string, or a list of parts holding text."""
    if isinstance(content, str):
        return content
    texts = [part.get("text") or part.get("content") for part in _mappings(content)]
    return "\n".join(text for text in texts if isinstance(text, str)) or None


def _chat_message(message: Mapping[str, object]) -> dict[str, object]:
    role = message.get("role", Role.USER)
    parts: list[dict[str, object]] = []
    if role == Role.TOOL:
        parts.append(
            {
                "type": PartType.TOOL_CALL_RESPONSE,
                "id": message.get("tool_call_id"),
                "response": _text(message.get("content")),
            }
        )
        return {"role": Role.TOOL, "parts": parts}
    text = _text(message.get("content"))
    if text:
        parts.append({"type": PartType.TEXT, "content": text})
    for call in _mappings(message.get("tool_calls")):
        function = call.get("function")
        if not isinstance(function, Mapping):
            function = {}
        parts.append(
            {
                "type": PartType.TOOL_CALL,
                "id": call.get("id"),
                "name": function.get("name"),
                "arguments": _arguments(function.get("arguments")),
            }
        )
    return {"role": role, "parts": parts}


def _response_item(item: Mapping[str, object]) -> dict[str, object] | None:
    """One Responses API item (input or output) as a GenAI message."""
    match item.get("type", ItemType.MESSAGE):
        case ItemType.FUNCTION_CALL:
            return {
                "role": Role.ASSISTANT,
                "parts": [
                    {
                        "type": PartType.TOOL_CALL,
                        "id": item.get("call_id"),
                        "name": item.get("name"),
                        "arguments": _arguments(item.get("arguments")),
                    }
                ],
            }
        case ItemType.FUNCTION_CALL_OUTPUT:
            return {
                "role": Role.TOOL,
                "parts": [
                    {
                        "type": PartType.TOOL_CALL_RESPONSE,
                        "id": item.get("call_id"),
                        "response": item.get("output"),
                    }
                ],
            }
        case ItemType.MESSAGE:
            return _message_item(item)
        case _ if item.get("role") is not None:  # a message given with its role only
            return _message_item(item)
        case _:  # the other items (reasoning, hosted tools...): not messages
            return None


def _message_item(item: Mapping[str, object]) -> dict[str, object]:
    text = _text(item.get("content"))
    return {
        "role": item.get("role", Role.ASSISTANT),
        "parts": [{"type": PartType.TEXT, "content": text}] if text else [],
    }


def chat_input(messages: Iterable[Mapping[str, object]]) -> dict[str, str]:
    """A generation span's input (Chat Completions messages, system first) as span attributes."""
    system, rest = [], []
    for message in messages:
        if message.get("role") in (Role.SYSTEM, Role.DEVELOPER):
            text = _text(message.get("content"))
            if text:
                system.append({"type": PartType.TEXT, "content": text})
        else:
            rest.append(_chat_message(message))
    attributes = {GEN_AI_INPUT_MESSAGES: json_text(rest)}
    if system:
        attributes[GEN_AI_SYSTEM_INSTRUCTIONS] = json_text(system)
    return attributes


def chat_output(messages: Iterable[Mapping[str, object]]) -> dict[str, str]:
    return {GEN_AI_OUTPUT_MESSAGES: json_text([_chat_message(m) for m in messages])}


def response_input(items: str | Iterable[Mapping[str, object]], instructions: str | None) -> dict[str, str]:
    """A response span's input (Responses API) as span attributes."""
    if isinstance(items, str):
        messages = [{"role": Role.USER, "parts": [{"type": PartType.TEXT, "content": items}]}]
    else:
        messages = [m for m in (_response_item(i) for i in items) if m is not None]
    attributes = {GEN_AI_INPUT_MESSAGES: json_text(messages)}
    if instructions:
        attributes[GEN_AI_SYSTEM_INSTRUCTIONS] = json_text([{"type": PartType.TEXT, "content": instructions}])
    return attributes


def response_output(items: Iterable[object]) -> dict[str, str]:
    return {
        GEN_AI_OUTPUT_MESSAGES: json_text(
            [m for m in map(_response_item, to_jsonable_python(list(items))) if m is not None]
        )
    }


def tool_call(arguments: str | None, result: object) -> dict[str, str]:
    attributes = {}
    if arguments is not None:
        attributes[GEN_AI_TOOL_CALL_ARGUMENTS] = arguments
    if result is not None:
        attributes[GEN_AI_TOOL_CALL_RESULT] = result if isinstance(result, str) else json_text(result)
    return attributes


def message_text(messages: str | None) -> str | None:
    """The text parts of GenAI messages (JSON), joined: what language and intent are read from."""
    if not messages:
        return None
    texts = [
        part.get("content")
        for message in json.loads(messages)
        for part in message.get("parts", [])
        if part.get("type") == PartType.TEXT and isinstance(part.get("content"), str)
    ]
    return "\n".join(texts) or None


def last_user_message(input_messages: str) -> str | None:
    """The run's question: the last user message of its first model call (JSON in, JSON out)."""
    users = [m for m in json.loads(input_messages) if m.get("role") == Role.USER]
    return json_text(users[-1:]) if users else None
