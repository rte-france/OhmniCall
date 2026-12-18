#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The tool calls: the application's tool functions (@traced_tool: the fingerprint of their arguments and their error
type), the failures a tool handles itself (tool_failed), and what the adapters put on the SDK's tool calls.

Each function hands the call to the package's state (AbstractToolTelemetry, interfaces.py): NoOpToolTelemetry
(no_op.py), which does nothing, until setup() puts ToolTelemetry in its place.

The fingerprint is computed where the arguments are known: inside a function tool (@traced_tool), or in an adapter's
tool hook. The span each call belongs to is the current span (_core/current_span.py). Outside any agent SDK's run, in
the run the application marks itself (run(), runs.py), @traced_tool reports the tool call itself.

Repeated calls are not detected here: Tempo groups the tool calls of a trace by fingerprint
(`{ name = "tool_call" } | by(span.tool.args_hash) | count() > 1`).
"""

import functools
import inspect
from collections.abc import Callable, Mapping
from typing import cast, override

from pydantic import validate_call

from ..analysis import content
from ..analysis.fingerprint import args_hash
from ..conventions import ErrorType, SpanName
from ..current_span import current_span
from ..errors.classification import classify, given_error_type
from ..interfaces import AbstractToolTelemetry
from ..logger import logger
from ..recording import OpenSpan, RaisedError, Recorder, SpanEnd
from ..state import get_global_state

BOUND_PARAMETERS = ("self", "cls")  # what Python binds a method to: not arguments of the call


class ToolTelemetry(AbstractToolTelemetry):
    """The package set up: each call is recorded through the recorder."""

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def tool_failed(self, error_type: ErrorType) -> None:
        error_type = given_error_type("tool_failed", error_type, ErrorType.TOOL)
        found = current_span()
        if found is None or not self._recorder.fail_tool_call(found, error_type):
            logger.issue("tool_failed() outside a tool call: nothing recorded")

    @override
    def record_exception(self, error: BaseException | None) -> None:
        found = current_span()
        if found is not None:
            raised = RaisedError(classify(error, ErrorType.TOOL), type(error)) if isinstance(error, Exception) else None
            self._recorder.record_raised_error(found, raised)

    @override
    def retry_current(self) -> None:
        found = current_span()
        if found is not None:
            self._recorder.retry_tool_call(found)

    @override
    def record_arguments(self, arguments: Mapping[str, object], server: str | None = None) -> None:
        found = current_span()
        if found is None:
            return
        try:
            fingerprint = args_hash(found.tool_name or "", arguments, server)
        except (TypeError, ValueError):  # keys of mixed types, a structure that contains itself
            logger.issue("tool %s: arguments that cannot be fingerprinted: no tool.args_hash", found.tool_name)
            return
        self._recorder.record_args_hash(found, fingerprint)

    @override
    def start_own_call(self, name: str) -> OpenSpan | None:
        """In a run the application marks itself, outside any agent SDK's run, the tool call is reported here (an SDK
        reports its own). Outside any run, a telemetry issue."""
        parent = current_span()
        if parent is None:
            logger.issue("tool %s called outside any run: not recorded", name)
            return None
        if parent.is_sdk_span:
            return None
        return self._recorder.start_span(parent, SpanName.TOOL_CALL, tool_name=name)

    @override
    def end_own_call(
        self, started: OpenSpan, arguments: Mapping[str, object], result: object, error: BaseException | None
    ) -> None:
        end = SpanEnd()
        if self._recorder.sinks.capture_message_content:
            try:
                end.content = content.tool_call(content.json_text(arguments), result)
            except (TypeError, ValueError):  # a dict key JSON does not have, a structure that contains itself
                logger.issue("tool %s: arguments or result that cannot be written as content", started.tool_name)
        if isinstance(error, Exception):
            end.exception_class, end.error_type = type(error), classify(error, ErrorType.TOOL)
        self._recorder.end_span(started, end)


def register_run_context_types(context_types: tuple[type, ...]) -> None:
    """An adapter tells which tool arguments are its SDK's run context: never in the fingerprint."""
    state = get_global_state()
    state.run_context_types = tuple(dict.fromkeys(state.run_context_types + context_types))


def record_tool_exception(error: BaseException | None) -> None:
    """What the function of the running tool call raised, None when it returned: the call's error if its SDK fails it
    without giving its exception (openai-agents keeps a text), and never fails it. The last function to end decides."""
    get_global_state().tools.record_exception(error)


def record_tool_arguments(arguments: Mapping[str, object], server: str | None = None) -> None:
    """Put the fingerprint of the running tool call on its span (never the arguments)."""
    get_global_state().tools.record_arguments(arguments, server)


def tool_failed(error_type: ErrorType = ErrorType.TOOL) -> None:
    """Report that the running tool call failed without raising: a tool that catches its error and answers
    the model with a text. `error_type`: a value of ErrorType (else tool_error, a telemetry issue). Outside a
    tool call, nothing is recorded: a telemetry issue."""
    get_global_state().tools.tool_failed(error_type)


@validate_call
def traced_tool[F: Callable[..., object]](func: F) -> F:
    """Decorate a tool function (below the SDK's tool decorator, if any) to record tool.args_hash,
    error.type and exception.type. In a run(), outside any agent SDK's run, the call is also reported as a
    tool_call. In an agent SDK's run, outside a tool call, nothing is recorded.

    The error type of a failed call is the exception's, classified by _core/errors/ (the application's
    table first), else ErrorType.TOOL, unless the tool called tool_failed(...) before raising: its type wins. The
    exception is raised again, unchanged; an agent SDK decides whether it fails the call: caught by the tool, it
    does not. Called again in the same tool call (the application retries it, whatever retries it), the last attempt
    decides.

    A generator function is refused: it returns before any of its work, which the call would not cover."""
    if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
        raise TypeError(
            "@traced_tool decorates a function that returns its result, not a generator: decorate the function that "
            "reads it, or return a list"
        )
    signature = inspect.signature(func)
    name = func.__name__

    def _begin(args: tuple[object, ...], kwargs: dict[str, object]) -> tuple[OpenSpan | None, dict[str, object]]:
        state = get_global_state()
        arguments = {
            key: value
            for key, value in signature.bind(*args, **kwargs).arguments.items()
            if key not in BOUND_PARAMETERS and not isinstance(value, state.run_context_types)
        }
        tools = state.tools
        started = tools.start_own_call(name)
        if started is None:  # the SDK's tool call: an attempt after a failed one (a retry) clears its error
            tools.retry_current()
        tools.record_arguments(arguments)
        return started, arguments

    def _end(
        started: OpenSpan | None, arguments: dict[str, object], result: object, error: BaseException | None
    ) -> None:
        if started is None:
            record_tool_exception(error)
        else:
            get_global_state().tools.end_own_call(started, arguments, result, error)

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args: object, **kwargs: object) -> object:
            started, arguments = _begin(args, kwargs)
            result, error = None, None
            try:
                result = await func(*args, **kwargs)
                return result
            except BaseException as exc:
                error = exc
                raise
            finally:
                _end(started, arguments, result, error)

        return cast(F, async_wrapper)

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> object:
        started, arguments = _begin(args, kwargs)
        result, error = None, None
        try:
            result = func(*args, **kwargs)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            _end(started, arguments, result, error)

    return cast(F, wrapper)
