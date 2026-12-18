#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""One model call of an instrumented OpenAI client: its llm_call span, from the request to the response.

Chat Completions and Responses, streamed or not. Before the call: the request's shape (_core/
request_shape.py), in the neutral form, and the caller's context for a LiteLLM proxy, in HTTP headers
(_core/correlation/proxy.py). After it: the model, the tokens as the provider reports them (cached and reasoning tokens
included) and the content, which the recorder writes only when content is on. A streamed call ends
with its stream: the events go through unchanged, the last ones carry the usage; the SDK's own accumulator puts a
Chat Completions answer back together from its chunks, when content is on only. A stream left before
its end (the SDK's stream() helpers close the HTTP response, not the stream) ends its call once
released, at the recorder's next operation. An answer the client hands back without raising, though the OpenAI Agents
SDK raises on it (a Responses answer failed or incomplete, an error event, a Chat Completions answer stopped at the
token limit before any output), ends its call in error, model_behavior, as with that SDK.
"""

import weakref
from collections.abc import Iterable, Mapping
from enum import StrEnum
from types import TracebackType
from typing import override

from openai import AsyncStream, Stream
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseStreamEvent,
    ResponseUsage,
)
from pydantic_core import to_jsonable_python
from wrapt import ObjectProxy

from .._core.analysis import content, request_shape
from .._core.conventions import ErrorType, Role, SpanName
from .._core.correlation import proxy
from .._core.current_span import current_span
from .._core.errors.classification import classify
from .._core.logger import logger
from .._core.recording import OpenSpan, Recorder, SpanEnd, Usage
from .._core.util.guard import telemetry_guard


class Api(StrEnum):
    """The two OpenAI APIs a call goes through."""

    CHAT = "chat"  # Chat Completions
    RESPONSES = "responses"


type StreamEvent = ChatCompletionChunk | ResponseStreamEvent

_RAW_RESPONSE_HEADER = "X-Stainless-Raw-Response"  # set by with_raw_response / with_streaming_response
_FINAL_RESPONSE_EVENTS = (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent)
_UNUSABLE_RESPONSE_STATUSES = ("failed", "incomplete")
_ERROR_EVENTS = ("error", "response.error")
_TOKEN_LIMIT_REACHED = "length"  # a Chat Completions finish reason
_CUT_BEFORE_ANY_OUTPUT = f"finish_reason {_TOKEN_LIMIT_REACHED}"  # a Chat Completions answer stopped there, empty


def _given_text(request: Mapping[str, object], field: str) -> str | None:
    """The request's field when it is a text, None when it is not given."""
    value = request.get(field)
    return value if isinstance(value, str) else None


def _given_headers(request: Mapping[str, object]) -> Mapping[str, object]:
    """The headers the application adds to the request."""
    headers = request.get("extra_headers")
    return headers if isinstance(headers, Mapping) else {}


def _items(value: object) -> list[Mapping[str, object]]:
    """The request's messages or items, none when they are not given."""
    if isinstance(value, str):
        return [{"role": Role.USER, "content": value}]
    if not isinstance(value, Iterable):
        return []
    items = to_jsonable_python(list(value), exclude_none=True, fallback=str)
    return [item if isinstance(item, Mapping) else {"content": str(item)} for item in items]


def _tool(tool: object) -> dict[str, object]:
    """A tool offered to the model, as sent: Chat Completions nests functions, Responses does not."""
    tool = to_jsonable_python(tool, exclude_none=True, fallback=str)
    if not isinstance(tool, Mapping):
        return {"name": str(tool)}
    function = tool.get("function")
    definition = function if isinstance(function, Mapping) else tool
    fields = {
        "name": definition.get("name") or tool.get("type"),
        "description": definition.get("description"),
        "parameters": definition.get("parameters"),
    }
    return {key: value for key, value in fields.items() if value is not None}


def _request_items(api: Api, request: Mapping[str, object]) -> list[Mapping[str, object]]:
    return _items(request.get("messages") if api == Api.CHAT else request.get("input"))


def _measure(api: Api, request: Mapping[str, object]) -> request_shape.RequestShape | None:
    """A failure leaves this call unmeasured (no shape) and is a telemetry issue: the call goes on."""
    shape = None
    with telemetry_guard("request shape"):
        instructions = _given_text(request, "instructions") if api == Api.RESPONSES else None
        given_tools = request.get("tools")
        tools = [_tool(tool) for tool in given_tools] if isinstance(given_tools, Iterable) else []
        shape = request_shape.measure(instructions, tools, _request_items(api, request))
    return shape


def _input_content(api: Api, request: Mapping[str, object]) -> dict[str, str]:
    if api == Api.CHAT:
        return content.chat_input(_request_items(api, request))
    items = request.get("input")
    return content.response_input(
        items if isinstance(items, str) else _items(items), _given_text(request, "instructions")
    )


def _chat_output(answer: ChatCompletion) -> dict[str, str]:
    """The content of a Chat Completions answer, whole or put back together from its chunks: the assistant's, though
    some servers leave the role out of the chunks and others repeat it."""
    messages = to_jsonable_python([choice.message for choice in answer.choices or []], exclude_none=True)
    return content.chat_output([{**message, "role": Role.ASSISTANT} for message in messages])


def _has_output(message: ChatCompletionMessage | ChoiceDelta) -> bool:
    """A Chat Completions message, or a streamed delta, with text, a tool call or a refusal."""
    return any(getattr(message, field, None) for field in ("content", "tool_calls", "refusal"))


def _usage(usage: CompletionUsage | ResponseUsage | None) -> Usage | None:
    """A Chat Completions (prompt / completion) or Responses (input / output) usage."""
    if usage is None:
        return None
    if isinstance(usage, CompletionUsage):
        prompt, completion = usage.prompt_tokens_details, usage.completion_tokens_details
        return Usage(
            input_tokens=usage.prompt_tokens or 0,
            output_tokens=usage.completion_tokens or 0,
            cached_tokens=getattr(prompt, "cached_tokens", None) or 0,
            reasoning_tokens=getattr(completion, "reasoning_tokens", None),
        )
    details, output_details = usage.input_tokens_details, usage.output_tokens_details
    return Usage(
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cached_tokens=getattr(details, "cached_tokens", None) or 0,
        reasoning_tokens=getattr(output_details, "reasoning_tokens", None),
    )


class Call:
    """One model call in progress; started only when no agent SDK's adapter reports it."""

    def __init__(self, recorder: Recorder, api: Api, request: Mapping[str, object], parent: OpenSpan) -> None:
        self._recorder = recorder
        self._ended = False
        self._usage: Usage | None = None
        self._streamed_answer: ChatCompletionStreamState | None = None  # Chat Completions, when content is on
        self._content: dict[str, str] = {}
        self._output: dict[str, str] = {}
        self._unusable_answer: str | None = None  # why the answer cannot be used, though the client raised nothing
        self._answered = False  # a streamed Chat Completions answer has text, a tool call or a refusal
        self.agent = parent.agent_name
        request_shape.hand_over(_measure(api, request), _given_text(request, "model"))
        self._span = recorder.start_span(parent, SpanName.LLM_CALL, activate=False)
        with telemetry_guard("model call content"):
            self._content = _input_content(api, request)

    @classmethod
    def start(cls, recorder: Recorder, api: Api, request: Mapping[str, object]) -> "Call | None":
        parent = current_span()
        if parent is not None and parent.is_sdk_span:
            return None
        if _RAW_RESPONSE_HEADER in _given_headers(request):
            return None
        if parent is None:  # the developer forgot run(name): the call is not recorded
            logger.issue(
                "a model call outside run(name), not recorded: put ohmnicall.openai.run(name) around the code that "
                "calls the model"
            )
            return None
        call = None
        with telemetry_guard("model call start"):
            call = cls(recorder, api, request, parent)
        return call

    def request(self, request: dict[str, object]) -> dict[str, object]:
        """The request as it is sent: with the caller's context for a LiteLLM proxy, in its headers."""
        return {**request, "extra_headers": {**_given_headers(request), **proxy.headers(self.agent)}}

    def activated(self):
        """The model call is the current OTel span while the request is sent: the HTTP client span,
        hence the proxy's spans, nest under it."""
        return self._recorder.activated(self._span)

    def response(self, response: ChatCompletion | Response) -> None:
        """A complete response: Chat Completions, Responses, or the final Responses event's."""
        self._usage = _usage(getattr(response, "usage", None)) or self._usage
        if isinstance(response, ChatCompletion):
            self._output = _chat_output(response)
            choices = response.choices or []
            if choices and choices[0].finish_reason == _TOKEN_LIMIT_REACHED and not _has_output(choices[0].message):
                self._unusable_answer = _CUT_BEFORE_ANY_OUTPUT
        else:
            self._output = content.response_output(getattr(response, "output", None) or [])
            status = getattr(response, "status", None)
            if status in _UNUSABLE_RESPONSE_STATUSES:
                self._unusable_answer = f"response.{status}"

    def event(self, event: StreamEvent) -> None:
        """A streamed event: a Chat Completions chunk, or a Responses event."""
        if isinstance(event, ChatCompletionChunk):
            self._usage = _usage(getattr(event, "usage", None)) or self._usage
            for choice in event.choices or []:
                self._answered = self._answered or _has_output(choice.delta)
                if choice.finish_reason == _TOKEN_LIMIT_REACHED and not self._answered:
                    self._unusable_answer = _CUT_BEFORE_ANY_OUTPUT
            if self._recorder.sinks.capture_message_content:
                self._streamed_answer = self._streamed_answer or ChatCompletionStreamState()
                self._streamed_answer.handle_chunk(event)
        elif isinstance(event, _FINAL_RESPONSE_EVENTS):
            self.response(event.response)
        elif (event_type := getattr(event, "type", None)) in _ERROR_EVENTS:
            self._unusable_answer = event_type

    def end_soon(self) -> None:
        """End the call at the recorder's next operation: the stream's finalizer, run by garbage collection anywhere,
        takes no lock (Recorder.defer)."""
        self._recorder.defer(self.end)

    def end(self, error: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        end = SpanEnd(usage=self._usage)
        if self._streamed_answer is not None:
            with telemetry_guard("streamed answer"):
                self._output = _chat_output(self._streamed_answer.current_completion_snapshot)
        end.content = {**self._content, **self._output}
        if isinstance(error, Exception):
            end.exception_class, end.error_type = type(error), classify(error, ErrorType.MODEL)
        elif self._unusable_answer is not None:
            end.error, end.error_type = self._unusable_answer, ErrorType.MODEL_BEHAVIOR
        self._recorder.end_span(self._span, end)


class InstrumentedStream(ObjectProxy[Stream[StreamEvent]]):
    """The SDK's stream, unchanged for the application (type, attributes, context manager), whose
    events are read on their way."""

    def __init__(self, stream: Stream[StreamEvent], call: Call) -> None:
        super().__init__(stream)
        self._self_call = call
        weakref.finalize(self, call.end_soon)

    @override
    def __iter__(self):
        return self

    def __next__(self):
        try:
            event = self.__wrapped__.__next__()
        except StopIteration:
            self._self_call.end()
            raise
        except BaseException as exc:
            self._self_call.end(exc)
            raise
        with telemetry_guard("model call event"):
            self._self_call.event(event)
        return event

    @override
    def __enter__(self):
        self.__wrapped__.__enter__()
        return self

    @override
    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._self_call.end()
        self.__wrapped__.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        self._self_call.end()
        self.__wrapped__.close()


class InstrumentedAsyncStream(ObjectProxy[AsyncStream[StreamEvent]]):
    """The async counterpart of InstrumentedStream."""

    def __init__(self, stream: AsyncStream[StreamEvent], call: Call) -> None:
        super().__init__(stream)
        self._self_call = call
        weakref.finalize(self, call.end_soon)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            event = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._self_call.end()
            raise
        except BaseException as exc:
            self._self_call.end(exc)
            raise
        with telemetry_guard("model call event"):
            self._self_call.event(event)
        return event

    @override
    async def __aenter__(self):
        await self.__wrapped__.__aenter__()
        return self

    @override
    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._self_call.end()
        await self.__wrapped__.__aexit__(exc_type, exc, tb)

    async def close(self) -> None:
        self._self_call.end()
        await self.__wrapped__.close()


def finish(call: Call, result: object) -> object:
    """The SDK's result handed back: a stream wrapped to be read on its way, a response read now."""
    if isinstance(result, Stream):
        return InstrumentedStream(result, call)
    if isinstance(result, AsyncStream):
        return InstrumentedAsyncStream(result, call)
    if isinstance(result, ChatCompletion | Response):
        with telemetry_guard("model call response"):
            call.response(result)
    call.end()
    return result
