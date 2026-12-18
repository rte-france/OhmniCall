#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's instrumentation of every openai-agents model call (instrument_model_provider, instrument_model).

1. The request's shape (_core/analysis/request_shape.py): the instructions, the tools and the messages the SDK is
   about to send, handed over in the neutral form and measured, for the llm_call span and event, with the model's
   name.
2. The caller's context for a LiteLLM proxy, in HTTP headers (_core/correlation/proxy.py): the proxy alone prices
   model calls.

The provider and the models stay the application's own objects, as OpenTelemetry's instrumentations leave them: the
provider's get_model and each model's get_response and stream_response are wrapped in place, on the instance
(_core/util/wrapping.py), and pass the call on. Every model call reads the message being handled
and the calling agent, which changes from one call to the next within a run, through the public openai-agents
interfaces.
"""

import functools
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import replace

from agents import Handoff, ModelResponse, ModelSettings, Tool, TResponseInputItem
from agents.items import TResponseStreamEvent
from agents.models.interface import Model, ModelProvider
from agents.tracing import TurnSpanData, get_current_span
from pydantic_core import to_jsonable_python

from .._core.analysis import request_shape
from .._core.conventions import Role
from .._core.correlation import proxy
from .._core.util.guard import telemetry_guard
from .._core.util.wrapping import wrap_instance_method


def _tool(tool: Tool | Handoff) -> dict[str, object]:
    """An openai-agents tool (function tools, MCP tools included; hosted tools) or handoff, as sent."""
    fields = {
        "name": getattr(tool, "tool_name", None) or getattr(tool, "name", None) or type(tool).__name__,
        "description": getattr(tool, "tool_description", None) or getattr(tool, "description", None),
        "parameters": getattr(tool, "input_json_schema", None) or getattr(tool, "params_json_schema", None),
    }
    return {key: value for key, value in fields.items() if value is not None}


def _item(item: TResponseInputItem) -> Mapping[str, object]:
    data = to_jsonable_python(item, exclude_none=True, fallback=str)
    return data if isinstance(data, Mapping) else {"content": str(data)}


def measure(
    system_instructions: str | None, input: str | list[TResponseInputItem], tools: list[Tool], handoffs: list[Handoff]
) -> request_shape.RequestShape | None:
    """openai-agents' request, in the neutral form (its items already are OpenAI Responses items).
    A failure leaves this call unmeasured (no shape) and is a telemetry issue: the call goes on."""
    shape = None
    with telemetry_guard("request shape"):
        items = [{"role": Role.USER, "content": input}] if isinstance(input, str) else [_item(i) for i in input]
        offered = [_tool(t) for t in (tools or [])] + [_tool(h) for h in (handoffs or [])]
        shape = request_shape.measure(system_instructions, offered, items)
    return shape


def instrument_provider(provider: ModelProvider) -> ModelProvider:
    """The provider itself, its get_model wrapped in place: each model it gives is instrumented."""
    wrap_instance_method(provider, "get_model", _get_model)
    return provider


def _get_model(
    wrapped: Callable[..., Model], instance: ModelProvider, args: tuple[object, ...], kwargs: dict[str, object]
) -> Model:
    model = wrapped(*args, **kwargs)
    return instrument(model, inspect.signature(wrapped).bind(*args, **kwargs).arguments.get("model_name"))


def instrument(model: Model, requested: str | None = None) -> Model:
    """The model itself, its get_response and stream_response wrapped in place: every call is measured and sends the
    message's context for a LiteLLM proxy. `requested`: the name its provider was asked for, if any."""
    wrap_instance_method(model, "get_response", functools.partial(_get_response, requested))
    wrap_instance_method(model, "stream_response", functools.partial(_stream_response, requested))
    return model


def _sent_name(model: Model, requested: str | None) -> str | None:
    """The name the model sends, which every model class of the SDK tells: one object may serve several names of the
    application's, and a provider may take a prefix off. An application's own class may not tell it: the name its
    provider was asked for, if any."""
    name = getattr(model, "model", None)
    return name if isinstance(name, str) else requested


def _call(
    model: Model,
    requested: str | None,
    contract: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> tuple[tuple[object, ...], dict[str, object]]:
    """The call's arguments, read by the SDK's Model interface (`contract`: the model class may name them otherwise),
    its request measured and handed over, its settings with the proxy's headers. A failure is a telemetry issue: the
    call goes on with its arguments unchanged."""
    handed = (args, kwargs)
    with telemetry_guard("model call instrumentation"):
        call = inspect.signature(contract).bind(None, *args, **kwargs)  # None: the interface's self
        arguments = call.arguments
        shape = measure(arguments["system_instructions"], arguments["input"], arguments["tools"], arguments["handoffs"])
        request_shape.hand_over(shape, _sent_name(model, requested))
        arguments["model_settings"] = _with_proxy_headers(arguments["model_settings"])
        handed = (call.args[1:], call.kwargs)
    return handed


def _with_proxy_headers(model_settings: ModelSettings) -> ModelSettings:
    # The model is called inside the SDK span of the turn of the agent making the call.
    span = get_current_span()
    agent = span.span_data.agent_name if span and isinstance(span.span_data, TurnSpanData) else None
    headers = {**(model_settings.extra_headers or {}), **proxy.headers(agent)}
    return replace(model_settings, extra_headers=headers)


async def _get_response(
    requested: str | None,
    wrapped: Callable[..., Awaitable[ModelResponse]],
    instance: Model,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> ModelResponse:
    args, kwargs = _call(instance, requested, Model.get_response, args, kwargs)
    return await wrapped(*args, **kwargs)


async def _stream_response(
    requested: str | None,
    wrapped: Callable[..., AsyncIterator[TResponseStreamEvent]],
    instance: Model,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> AsyncIterator[TResponseStreamEvent]:
    args, kwargs = _call(instance, requested, Model.stream_response, args, kwargs)
    stream = wrapped(*args, **kwargs)
    try:
        async for event in stream:
            yield event
    finally:
        # Closed with this stream, as the SDK closes it (its HTTP response), rather than left to garbage collection.
        # The SDK's interface does not ask a model's stream for aclose().
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()
