#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""One model call of an instrumented OpenAI client: its llm_call span, from the request to the response.

Chat Completions and Responses, streamed or not. Before the call: the request's shape (core/
request_shape.py), in the neutral form, and the caller's context for a LiteLLM proxy, in HTTP headers
(core/correlation/proxy.py). After it: the model, the tokens as the provider reports them (cached and reasoning tokens
included) and the content, which the recorder writes only when content is on. A streamed call ends
with its stream: the events go through unchanged, the last ones carry the usage. A stream left before
its end (the SDK's stream() helpers close the HTTP response, not the stream) ends its call once
released.
"""

import weakref
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, override

from openai import AsyncStream, Stream
from pydantic_core import to_jsonable_python
from wrapt import ObjectProxy

from ..core.analysis import content, request_shape
from ..core.api.current_span import OwnRun, own_run, sdk_current_span
from ..core.conventions import ErrorType, Role, SpanName
from ..core.correlation import proxy
from ..core.errors.classification import classify
from ..core.logger import logger
from ..core.recording import Recorder, SpanEnd, Usage, new_span_key
from ..core.util.guard import telemetry_guard


class Api(StrEnum):
    """The two OpenAI APIs a call goes through."""

    CHAT = "chat"  # Chat Completions
    RESPONSES = "responses"


_RAW_RESPONSE_HEADER = "X-Stainless-Raw-Response"  # set by with_raw_response / with_streaming_response
_FINAL_RESPONSE_EVENTS = ("response.completed", "response.incomplete", "response.failed")


def _items(value: Any) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if isinstance(value, str):
        return [{"role": Role.USER, "content": value}]
    items = to_jsonable_python(list(value), exclude_none=True, fallback=str)
    return [item if isinstance(item, Mapping) else {"content": str(item)} for item in items]


def _tool(tool: Any) -> dict[str, Any]:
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


def _request_items(api: Api, request: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return _items(request.get("messages") if api == Api.CHAT else request.get("input"))


def _measure(api: Api, request: Mapping[str, Any]) -> request_shape.RequestShape | None:
    """A failure leaves this call unmeasured (no shape) and is a telemetry issue: the call goes on."""
    shape = None
    with telemetry_guard("request shape"):
        instructions = request.get("instructions") if api == Api.RESPONSES else None
        tools = [_tool(t) for t in request.get("tools") or []]
        shape = request_shape.measure(instructions, tools, _request_items(api, request))
    return shape


def _input_content(api: Api, request: Mapping[str, Any]) -> dict[str, str]:
    if api == Api.CHAT:
        return content.chat_input(_request_items(api, request))
    items = request.get("input")
    return content.response_input(items if isinstance(items, str) else _items(items), request.get("instructions"))


def _usage(usage: Any) -> Usage | None:
    """A Chat Completions (prompt / completion) or Responses (input / output) usage."""
    if usage is None:
        return None
    if hasattr(usage, "prompt_tokens"):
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

    def __init__(self, recorder: Recorder, api: Api, request: Mapping[str, Any], marked_run: OwnRun) -> None:
        self._recorder = recorder
        self._api = api
        self._model = request.get("model")
        self._ended = False
        self._usage: Usage | None = None
        self._streamed_text: list[str] = []
        self._content: dict[str, str] = {}
        self._output: dict[str, str] = {}
        self.agent = marked_run.agent_name
        self._run_key, parent = (
            marked_run.run_key,
            marked_run.span_key or marked_run.root_key,
        )  # in the run the application marks
        self._span_key = new_span_key()
        request_shape.hand_over(_measure(api, request))
        recorder.start_span(self._run_key, self._span_key, parent, SpanName.LLM_CALL, activate=False)
        with telemetry_guard("model call content"):
            self._content = _input_content(api, request)

    @classmethod
    def start(cls, recorder: Recorder, api: Api, request: Mapping[str, Any]) -> "Call | None":
        if sdk_current_span() is not None:
            return None
        if _RAW_RESPONSE_HEADER in (request.get("extra_headers") or {}):
            return None
        marked_run = own_run.get()
        if marked_run is None:  # the developer forgot run(name): the call is not recorded
            logger.issue(
                "a model call outside run(name), not recorded: put ohmnicall.openai.run(name) around the code that "
                "calls the model"
            )
            return None
        call = None
        with telemetry_guard("model call start"):
            call = cls(recorder, api, request, marked_run)
        return call

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        """The request as it is sent: with the caller's context for a LiteLLM proxy, in its headers."""
        headers = {**(request.get("extra_headers") or {}), **proxy.headers(self.agent)}
        return {**request, "extra_headers": headers}

    def activated(self):
        """The model call is the current OTel span while the request is sent: the HTTP client span,
        hence the proxy's spans, nest under it."""
        return self._recorder.activated(self._span_key)

    def response(self, response: Any) -> None:
        """A complete response: Chat Completions, Responses, or the final Responses event's."""
        self._usage = _usage(getattr(response, "usage", None)) or self._usage
        if self._api == Api.CHAT:
            choices = getattr(response, "choices", None) or []
            self._output = content.chat_output(
                to_jsonable_python([choice.message for choice in choices], exclude_none=True)
            )
        else:
            self._output = content.response_output(getattr(response, "output", None) or [])

    def event(self, event: Any) -> None:
        """A streamed event: a Chat Completions chunk, or a Responses event."""
        if self._api == Api.CHAT:
            self._usage = _usage(getattr(event, "usage", None)) or self._usage
            for choice in getattr(event, "choices", None) or []:
                text = getattr(choice.delta, "content", None)
                if text:
                    self._streamed_text.append(text)
        elif getattr(event, "type", None) in _FINAL_RESPONSE_EVENTS:
            self.response(event.response)

    def end(self, error: BaseException | None = None) -> None:
        if self._ended:
            return
        self._ended = True
        end = SpanEnd(request_model=self._model, usage=self._usage)
        if self._streamed_text:
            self._output = content.chat_output([{"role": Role.ASSISTANT, "content": "".join(self._streamed_text)}])
        end.content = {**self._content, **self._output}
        if isinstance(error, Exception):
            end.error, end.error_type = str(error) or type(error).__name__, classify(error, ErrorType.MODEL)
        self._recorder.end_span(self._run_key, self._span_key, end)


class InstrumentedStream(ObjectProxy):
    """The SDK's stream, unchanged for the application (type, attributes, context manager), whose
    events are read on their way."""

    def __init__(self, stream: Any, call: Call) -> None:
        super().__init__(stream)
        self._self_call = call
        weakref.finalize(self, call.end)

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
    def __exit__(self, *exc_info):
        self._self_call.end()
        return self.__wrapped__.__exit__(*exc_info)

    def close(self) -> None:
        self._self_call.end()
        self.__wrapped__.close()


class InstrumentedAsyncStream(ObjectProxy):
    """The async counterpart of InstrumentedStream."""

    def __init__(self, stream: Any, call: Call) -> None:
        super().__init__(stream)
        self._self_call = call
        weakref.finalize(self, call.end)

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
    async def __aexit__(self, *exc_info):
        self._self_call.end()
        return await self.__wrapped__.__aexit__(*exc_info)

    async def close(self) -> None:
        self._self_call.end()
        await self.__wrapped__.close()


def finish(call: Call, result: Any) -> Any:
    """The SDK's result handed back: a stream wrapped to be read on its way, a response read now."""
    if isinstance(result, Stream):
        return InstrumentedStream(result, call)
    if isinstance(result, AsyncStream):
        return InstrumentedAsyncStream(result, call)
    with telemetry_guard("model call response"):
        call.response(result)
    call.end()
    return result
