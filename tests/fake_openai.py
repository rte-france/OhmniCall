#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""An OpenAI server in memory, for the adapters' tests: Chat Completions and Responses, streamed or not."""

import asyncio
import json
import uuid
from typing import override

from httpx2 import AsyncClient, MockTransport, Request, Response
from openai import AsyncOpenAI

ANSWER: dict = {"role": "assistant", "content": "It is 12 °C."}
RESPONSES_USAGE = {
    "input_tokens": 120,
    "output_tokens": 15,
    "total_tokens": 135,
    "input_tokens_details": {"cached_tokens": 100},
    "output_tokens_details": {"reasoning_tokens": 3},
}
CHAT_USAGE = {
    "prompt_tokens": 120,
    "completion_tokens": 15,
    "total_tokens": 135,
    "prompt_tokens_details": {"cached_tokens": 100},
    "completion_tokens_details": {"reasoning_tokens": 3},
}
SSE = {"content-type": "text/event-stream"}
# The server answers with a dated version of the model requested, as OpenAI does for an alias.
SERVED_VERSION = "-2026-01-01"
SLOW_ANSWER_S = 5.0  # SlowOpenAI's answer: much later than the time limit a test sets


class FakeOpenAI:
    """An OpenAI server in memory: the requests it received, and canned answers."""

    def __init__(self, *answers: dict) -> None:
        self.requests: list[Request] = []
        self.answers = list(answers)  # the Chat Completions messages to answer, in order, then ANSWER

    def body(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)

    def __call__(self, request: Request) -> Response:
        self.requests.append(request)
        body = json.loads(request.content)
        if body["model"] == "broken":
            return Response(500, json={"error": {"message": "upstream failure", "type": "server_error"}})
        if request.url.path.endswith("/chat/completions"):
            return self._chat(body)
        return self._responses(body)

    def _chat(self, body: dict) -> Response:
        answer = self.answers.pop(0) if self.answers else ANSWER
        finish = "tool_calls" if answer.get("tool_calls") else "stop"
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": body["model"] + SERVED_VERSION}
        if body.get("stream"):
            chunks = [
                {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                for delta in streamed_deltas(answer)
            ]
            chunks.append({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            if (body.get("stream_options") or {}).get("include_usage"):
                chunks.append({**chunk, "choices": [], "usage": CHAT_USAGE})
            text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return Response(200, text=text, headers=SSE)
        choice = {"index": 0, "message": answer, "finish_reason": finish}
        return Response(200, json={**chunk, "object": "chat.completion", "choices": [choice], "usage": CHAT_USAGE})

    def _responses(self, body: dict) -> Response:
        output = [
            {
                "type": "message",
                "id": "m",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": ANSWER["content"], "annotations": []}],
            }
        ]
        response = {
            "id": "r",
            "object": "response",
            "created_at": 1,
            "model": body["model"] + SERVED_VERSION,
            "status": "completed",
            "output": output,
            "usage": RESPONSES_USAGE,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        if not body.get("stream"):
            return Response(200, json=response)
        started = {**response, "status": "in_progress", "output": [], "usage": None}
        item = {**output[0], "status": "in_progress", "content": []}
        part = {"type": "output_text", "text": "", "annotations": []}
        events = [
            {"type": "response.created", "sequence_number": 0, "response": started},
            {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": item},
            {
                "type": "response.content_part.added",
                "sequence_number": 2,
                "item_id": "m",
                "output_index": 0,
                "content_index": 0,
                "part": part,
            },
            {
                "type": "response.output_text.delta",
                "sequence_number": 3,
                "item_id": "m",
                "output_index": 0,
                "content_index": 0,
                "delta": ANSWER["content"],
                "logprobs": [],
            },
            {"type": "response.completed", "sequence_number": 4, "response": response},
        ]
        text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return Response(200, text=text, headers=SSE)


class SlowOpenAI(FakeOpenAI):
    """The in-memory server, answering after SLOW_ANSWER_S."""

    @override
    async def __call__(self, request: Request) -> Response:  # type: ignore[override]
        await asyncio.sleep(SLOW_ANSWER_S)
        return super().__call__(request)


class FailingOpenAI(FakeOpenAI):
    """The in-memory server, failing every model call with an HTTP status."""

    def __init__(self, status: int, error: dict | None = None) -> None:
        super().__init__()
        self.status, self.error = status, error or {"message": "failure", "type": "server_error"}

    @override
    def __call__(self, request: Request) -> Response:
        self.requests.append(request)
        return Response(self.status, json={"error": self.error})


def streamed_deltas(answer: dict) -> list[dict]:
    """A Chat Completions answer in pieces, as OpenAI streams it: its message, each tool call without its arguments,
    then the arguments."""
    calls = list(enumerate(answer.get("tool_calls") or []))
    if not calls:
        return [answer]
    named = [{"index": i, **call, "function": {**call["function"], "arguments": ""}} for i, call in calls]
    arguments = [{"index": i, "function": {"arguments": call["function"]["arguments"]}} for i, call in calls]
    return [{**answer, "tool_calls": named}, {"tool_calls": arguments}]


def async_client(server: FakeOpenAI) -> AsyncOpenAI:
    """The real OpenAI client, its HTTP requests answered by the server."""
    http = AsyncClient(transport=MockTransport(server))
    return AsyncOpenAI(api_key="fake", base_url="http://fake/v1", max_retries=0, http_client=http)


def tool_call(name: str, **arguments) -> dict:
    """One tool call of a Chat Completions answer."""
    call = {"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function"}
    return {**call, "function": {"name": name, "arguments": json.dumps(arguments)}}


def tool_calls_message(*calls: dict) -> dict:
    """A Chat Completions answer that calls these tools."""
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def tool_call_message(name: str, **arguments) -> dict:
    """A Chat Completions answer that calls one tool."""
    return tool_calls_message(tool_call(name, **arguments))


def answer_message(text: str) -> dict:
    """A Chat Completions answer in text."""
    return {"role": "assistant", "content": text}


def refusal_message(text: str) -> dict:
    """A Chat Completions answer in which the model refuses."""
    return {"role": "assistant", "content": None, "refusal": text}
