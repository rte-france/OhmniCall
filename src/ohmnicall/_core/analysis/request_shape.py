#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The shape of a model request: how big each of its three parts is, without keeping any content.

The parts are those of the OpenTelemetry GenAI conventions, which carry their content (opt-in, off
here): the system instructions (gen_ai.system_instructions; a `system` / `developer` message counts
too), the tool definitions (gen_ai.tool.definitions; handoffs included) and the messages
(gen_ai.input.messages: user and assistant messages, the model's tool calls, the tool results, in the
OpenAI formats: Responses items or Chat Completions messages). SDK-neutral core: each SDK adapter
hands over the request in this form.

Sizes are characters of the JSON sent, not tokens: no provider tokenizer is needed; dashboards
show each part's share of the characters sent. The fingerprints (SHA-256, truncated) of the
instructions and of the tools tell whether an agent's prefix stays the same from one call to the
next, which a provider's prompt cache needs (a random path in the instructions breaks it).
"""

import json
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import NamedTuple

from opentelemetry.util.types import AttributeValue

from ..conventions import (
    LLM_REQUEST_INSTRUCTIONS_HASH,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_TOOLS_HASH,
    LLM_REQUEST_TOOLS_SIZE,
)
from .fingerprint import Fingerprint, fingerprint

_INSTRUCTION_ROLES = ("system", "developer")


@dataclass(frozen=True)
class RequestShape:
    instructions_size: int
    tools_size: int
    messages_size: int
    instructions_hash: Fingerprint | None
    tools_hash: Fingerprint | None

    def attributes(self) -> dict[str, AttributeValue]:
        return {
            LLM_REQUEST_INSTRUCTIONS_SIZE: self.instructions_size,
            LLM_REQUEST_TOOLS_SIZE: self.tools_size,
            LLM_REQUEST_MESSAGES_SIZE: self.messages_size,
            LLM_REQUEST_INSTRUCTIONS_HASH: self.instructions_hash,
            LLM_REQUEST_TOOLS_HASH: self.tools_hash,
        }


def json_text(value: object) -> str:
    """The JSON text whose length the shape measures."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _hash(text: str) -> Fingerprint | None:
    return fingerprint(text) if text else None


def measure(
    instructions: str | None,
    tools: Sequence[Mapping[str, object]],
    items: Sequence[Mapping[str, object]],
) -> RequestShape:
    """Sizes and prefix fingerprints of one model request, in its neutral form."""
    prompt = [instructions] if instructions else []
    messages: list[Mapping[str, object]] = []
    for item in items:
        if item.get("role") in _INSTRUCTION_ROLES:
            text = item.get("content")  # its text as is, like instructions passed apart
            prompt.append(text if isinstance(text, str) else json_text(text))
        else:
            messages.append(item)
    prompt_text = "\n".join(prompt)
    tools_text = json_text(list(tools)) if tools else ""
    return RequestShape(
        instructions_size=len(prompt_text),
        tools_size=len(tools_text),
        messages_size=len(json_text(messages)) if messages else 0,
        instructions_hash=_hash(prompt_text),
        tools_hash=_hash(tools_text),
    )


class Request(NamedTuple):
    """What the adapter knows of a request before it is sent."""

    shape: RequestShape | None
    model: str | None  # the model requested, by its name; None: the adapter does not know it


# The request being sent, from the adapter to the recorder: the adapter measures it just before calling the
# model, and the model call's span, started by the SDK in the same task, takes it. Set and taken in the task's
# context (a streamed call runs as an async generator, in its caller's context), never reset across an await.
_current: ContextVar[Request | None] = ContextVar("request", default=None)


def hand_over(shape: RequestShape | None, model: str | None) -> None:
    _current.set(Request(shape, model))


def take() -> Request | None:
    """The request of the call being started, once."""
    request = _current.get()
    if request is not None:
        _current.set(None)
    return request
