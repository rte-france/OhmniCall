#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The functions the application calls, each in its own configuration."""

import functools
import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import cast

from agents import Agent, ModelSettings, MultiProvider, RunResultStreaming
from agents.mcp import MCPServer, MCPToolCustomDataContext, MCPToolMetaContext
from agents.models.interface import Model, ModelProvider
from agents.tracing import FunctionSpanData, get_current_span
from pydantic import InstanceOf, validate_call

from .._core.api.runs import Run
from .._core.api.tools import record_tool_arguments, record_tool_exception, tool_failed
from .._core.current_span import current_span
from .._core.setup import is_telemetry_started
from .._core.util.guard import telemetry_guard
from .._core.util.wrapping import is_instrumented, wrap_instance_method
from . import processor
from .model import instrument, instrument_provider

URL_SCHEME_END = "://"  # what follows the scheme of a URL: http://...


def run() -> Run:
    """The application's code around openai-agents's runs, when it changes what its caller gets: retries, a time
    limit, several runs in a row, an error after the agent. One run per call, whose status is what the caller gets
    (the time limit's TimeoutError, the last attempt's result); the agents are openai-agents's, its runs inside are
    attempts or steps of this one. Required around every run: an openai-agents run outside it is not recorded, a
    telemetry issue.

    As a decorator, above any @retry: `@run()`; inside a generator: `with run():`."""
    return Run(None)


@validate_call
def instrument_model_provider(provider: InstanceOf[ModelProvider] | None = None) -> ModelProvider:
    """The application's model provider (RunConfig.model_provider; none: the SDK's default,
    MultiProvider): every model call is measured (the request's shape) and sends the message's context
    and the calling agent for a LiteLLM proxy (costs). The same object is returned, its get_model instrumented in
    place."""
    provider = provider or MultiProvider()
    if not is_telemetry_started():
        return provider
    return instrument_provider(provider)


def with_usage(settings: ModelSettings | None = None) -> ModelSettings:
    """The application's model settings (RunConfig.model_settings; none: empty settings), with usage
    always reported: the SDK only asks for it in streamed Chat Completions when the server is OpenAI
    itself, so behind a proxy (LiteLLM...) streamed calls would report zero tokens."""
    settings = settings or ModelSettings()
    if not is_telemetry_started():
        return settings
    return settings.resolve(ModelSettings(include_usage=True))


def instrument_model[M: Model | str | None](model: M) -> M:
    """A Model object the application puts on an agent itself, instrumented in place as instrument_model_provider()
    instruments the provider's: every call is measured and sends the message's context for a LiteLLM proxy. The same
    object is returned; a model name or None as is (the RunConfig's provider handles it), and any model without the
    package set up."""
    if not is_telemetry_started() or not isinstance(model, Model):
        return model
    return cast(M, instrument(model))


@validate_call
def instrument_agents[F: Callable[..., object]](factory: F) -> F:
    """An agent factory (sync or async) whose agent carries the application's own Model object:
    instrument_model() is applied to the agent's model at each call, so whether the package is set up is
    read then, not at import. Nothing else of the agent changes; an agent built outside a decorated factory
    is not covered."""
    if inspect.isgeneratorfunction(factory) or inspect.isasyncgenfunction(factory):
        raise TypeError("instrument_agents decorates a function returning an agent, not a generator")

    def instrumented[T](agent: T) -> T:
        if isinstance(agent, Agent):
            agent.model = instrument_model(agent.model)
        return agent

    if inspect.iscoroutinefunction(factory):

        @functools.wraps(factory)
        async def async_factory(*args: object, **kwargs: object) -> object:
            return instrumented(await factory(*args, **kwargs))

        return cast(F, async_factory)

    @functools.wraps(factory)
    def sync_factory(*args: object, **kwargs: object) -> object:
        return instrumented(factory(*args, **kwargs))

    return cast(F, sync_factory)


@validate_call
def instrument_mcp_server[S: InstanceOf[MCPServer]](server: S) -> S:
    """Every openai-agents MCP server, once built: names the server of its tool calls and fingerprints them when
    they start, so that a failed or cancelled call has both, and flags its isError results as tool_call errors,
    which openai-agents does not do (a workaround, _core/recording/mcp_compat.py). A call the MCP client fails
    (connection lost, time limit, a JSON-RPC error) gets the type of its exception, which openai-agents turns into a
    text for the model before ending the tool call's span. Chains any tool_meta_resolver and custom_data_extractor
    the application already set; idempotent."""
    if not is_telemetry_started() or is_instrumented(server, "call_tool"):
        return server
    previous_resolver = getattr(server, "tool_meta_resolver", None)
    previous_extractor = getattr(server, "custom_data_extractor", None)

    async def resolver(context: MCPToolMetaContext) -> dict[str, object] | None:
        """The SDK's hook before each tool call."""
        with telemetry_guard("MCP tool call start"):
            _name_mcp_server(context.server_name)
            record_tool_arguments(context.arguments or {}, server=context.server_name)
        if previous_resolver is None:
            return None
        meta = previous_resolver(context)
        return await meta if inspect.isawaitable(meta) else meta

    async def extractor(context: MCPToolCustomDataContext) -> Mapping[str, object] | None:
        """The SDK's hook after each result."""
        if context.is_error:
            tool_failed()
        if previous_extractor is None:
            return None
        result = previous_extractor(context)
        return await result if inspect.isawaitable(result) else result

    server.tool_meta_resolver = resolver
    server.custom_data_extractor = extractor
    wrap_instance_method(server, "call_tool", _typed_call_tool)
    return server


def _has_url(server_name: str) -> bool:
    """Whether the server's name has a URL in it: the SDK calls a server the application did not name by its URL, which
    may hold credentials."""
    return URL_SCHEME_END in server_name


def _name_mcp_server(server_name: str) -> None:
    """Put the MCP server on the SDK's span of the running tool call, as the SDK does after a success only. A name
    with a URL is left to the SDK, which removes its credentials."""
    span = get_current_span()
    if span is not None and isinstance(span.span_data, FunctionSpanData) and not _has_url(server_name):
        span.span_data.mcp_data = {"server": server_name}


async def _typed_call_tool(
    wrapped: Callable[..., Awaitable[object]], instance: object, args: tuple[object, ...], kwargs: dict[str, object]
) -> object:
    """The MCP client's call: its exception, unchanged, after its type is put on the running tool call."""
    try:
        return await wrapped(*args, **kwargs)
    except Exception as error:
        with telemetry_guard("MCP tool call error type"):
            record_tool_exception(error)
        raise


def mark_interrupted(result: RunResultStreaming) -> None:
    """The application cut a streamed run short (the user stopped the answer), right after cancelling it
    itself: the SDK ends a cancelled run like a finished one, so it cannot be told otherwise. The run stays
    interrupted unless the application runs the message again. Called in its run(), or from elsewhere (another request
    of the application) while the SDK is still at work on it."""
    span, trace = current_span(), getattr(result, "trace", None)
    if span is None and trace is not None:
        span = next(iter(processor.recorded_in_progress(trace.trace_id).values()), None)
    if span is not None:
        span.run.interrupted = True
