#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The functions the application calls: instrument_client() on each client it builds, run() around its code."""

import functools
from collections.abc import Awaitable, Callable

from openai import AsyncOpenAI, OpenAI
from pydantic import InstanceOf, validate_call

from .._core.api.runs import Run
from .._core.recording import Recorder
from .._core.state import get_recorder
from .._core.util.iterators import generators_to_lists
from .._core.util.wrapping import wrap_instance_method
from .client import Api, Call, finish


def run(name: str) -> Run:
    """The run of one message: the application's code that handles it, from the question to the answer. With the
    OpenAI SDK alone, no library reports runs: the application marks them.

    `name`: the agent that code plays, as the dashboards show it (gen_ai.agent.name of the run and its summary):
    the application has no agent object to name it. A fixed, short name ("chat", "classify"), never an
    identifier, a date or user text.

    As a decorator, above any @retry: `@run("chat")`; inside a generator: `with run("chat"):`."""
    return Run(name)


async def _async_call(
    api: Api,
    recorder: Recorder,
    wrapped: Callable[..., Awaitable[object]],
    instance: object,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    kwargs = generators_to_lists(kwargs)  # read by the package, then sent by the client
    call = Call.start(recorder, api, kwargs)
    if call is None:
        return await wrapped(*args, **kwargs)
    try:
        with call.activated():
            result = await wrapped(*args, **call.request(kwargs))
    except BaseException as exc:
        call.end(exc)
        raise
    return finish(call, result)


def _call(
    api: Api,
    recorder: Recorder,
    wrapped: Callable[..., object],
    instance: object,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    kwargs = generators_to_lists(kwargs)  # read by the package, then sent by the client
    call = Call.start(recorder, api, kwargs)
    if call is None:
        return wrapped(*args, **kwargs)
    try:
        with call.activated():
            result = wrapped(*args, **call.request(kwargs))
    except BaseException as exc:
        call.end(exc)
        raise
    return finish(call, result)


@validate_call
def instrument_client[C: InstanceOf[OpenAI] | InstanceOf[AsyncOpenAI]](client: C) -> C:
    """An OpenAI or AsyncOpenAI client, once built: every model call it makes is measured. Returns the client itself,
    its create() and parse() wrapped in place; idempotent; changes nothing without the package set up."""
    recorder = get_recorder()
    if recorder is None:
        return client
    # The client's type tells: an async client's create() may be a plain function returning a coroutine.
    call = _async_call if isinstance(client, AsyncOpenAI) else _call
    for api, resource in ((Api.CHAT, client.chat.completions), (Api.RESPONSES, client.responses)):
        for name in ("create", "parse"):
            wrap_instance_method(resource, name, functools.partial(call, api, recorder))
    return client
