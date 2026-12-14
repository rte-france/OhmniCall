#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The functions the application calls, each in its own configuration."""

import functools
import inspect
from collections.abc import Callable
from typing import Any, cast

from agents import Agent, ModelSettings, MultiProvider
from agents.mcp import MCPServer
from agents.models.interface import Model, ModelProvider
from pydantic import InstanceOf, validate_call

from ..core.api.runs import Run, mark_run_interrupted
from ..core.api.tools import annotate_current_tool, record_tool_arguments
from ..core.conventions import ERROR_TYPE, ErrorType
from ..core.errors.classification import classify
from ..core.setup import is_telemetry_started
from ..core.util.guard import telemetry_guard
from ..core.util.wrapping import is_instrumented, wrap_instance_method
from . import processor
from .model import instrument, instrument_provider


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
def instrument_agents[F: Callable[..., Any]](factory: F) -> F:
    """An agent factory (sync or async) whose agent carries the application's own Model object:
    instrument_model() is applied to the agent's model at each call, so whether the package is set up is
    read then, not at import. Nothing else of the agent changes; an agent built outside a decorated factory
    is not covered."""
    if inspect.isgeneratorfunction(factory) or inspect.isasyncgenfunction(factory):
        raise TypeError("instrument_agents decorates a function returning an agent, not a generator")

    def instrumented(agent: Any) -> Any:
        if isinstance(agent, Agent):
            agent.model = instrument_model(agent.model)
        return agent

    if inspect.iscoroutinefunction(factory):

        @functools.wraps(factory)
        async def async_factory(*args: Any, **kwargs: Any) -> Any:
            return instrumented(await factory(*args, **kwargs))

        return cast(F, async_factory)

    @functools.wraps(factory)
    def sync_factory(*args: Any, **kwargs: Any) -> Any:
        return instrumented(factory(*args, **kwargs))

    return cast(F, sync_factory)


@validate_call
def instrument_mcp_server[S: InstanceOf[MCPServer]](server: S) -> S:
    """Every openai-agents MCP server, once built: fingerprints its tool calls, through its result
    hook, and flags its isError results as tool_call errors, which openai-agents does not do (a
    workaround, core/recording/mcp_compat.py). A call the MCP client fails (connection lost, time limit, a JSON-RPC
    error) gets the type of its exception, which openai-agents turns into a text for the model before ending the
    tool call's span. Chains any custom_data_extractor the application already set; idempotent."""
    if not is_telemetry_started() or is_instrumented(server, "call_tool"):
        return server
    previous = getattr(server, "custom_data_extractor", None)

    async def extractor(context: Any) -> Any:
        record_tool_arguments(context.arguments or {}, server=context.server_name)
        if context.is_error:
            annotate_current_tool({ERROR_TYPE: ErrorType.TOOL})
        if previous is None:
            return None
        result = previous(context)
        return await result if inspect.isawaitable(result) else result

    server.custom_data_extractor = extractor
    wrap_instance_method(server, "call_tool", _typed_call_tool)
    return server


async def _typed_call_tool(wrapped: Callable, instance: Any, args: tuple, kwargs: dict) -> Any:
    """The MCP client's call: its exception, unchanged, after its type is put on the running tool call."""
    try:
        return await wrapped(*args, **kwargs)
    except Exception as error:
        with telemetry_guard("MCP tool call error type"):
            annotate_current_tool({ERROR_TYPE: classify(error, ErrorType.TOOL)})
        raise


def mark_interrupted(result: Any) -> None:
    """The application cut a streamed run short (the user stopped the answer), right after cancelling it
    itself: the SDK ends a cancelled run like a finished one, so it cannot be told otherwise. In run() too, where
    the run stays interrupted unless the application runs the message again."""
    if getattr(result, "trace", None) is None:
        return
    run_key = processor.run_key(result.trace.trace_id)
    if run_key is not None:
        mark_run_interrupted(run_key)
