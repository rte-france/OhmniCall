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
tool hook. The span each call belongs to is the current span (current_span.py). Outside any agent SDK's run, in the
run the application marks itself (run(), runs.py), @traced_tool reports the tool call itself.

Repeated calls are not detected here: Tempo groups the tool calls of a trace by fingerprint
(`{ name = "tool_call" } | by(span.tool.args_hash) | count() > 1`).
"""

import dataclasses
import functools
import inspect
from collections.abc import Callable, Mapping
from contextvars import Token
from typing import Any, NamedTuple, override

from pydantic import validate_call

from ..analysis import content
from ..analysis.fingerprint import args_hash
from ..conventions import ERROR_TYPE, TOOL_ARGS_HASH, ErrorType, SpanName
from ..errors.classification import classify, given_error_type
from ..interfaces import AbstractToolTelemetry
from ..logger import logger
from ..recording import Recorder, SpanEnd, SpanKey, new_span_key
from ..state import get_global_state
from ..util.context_variables import reset_context_variable
from .current_span import OwnRun, current_span, own_run, run_context_types, sdk_current_span, stamp


class OwnToolCall(NamedTuple):
    """A tool call @traced_tool reports itself, in a run the application marks: what ends it."""

    marked_run: OwnRun
    span_key: SpanKey
    token: Token[OwnRun | None]


class ToolTelemetry(AbstractToolTelemetry):
    """The package set up: each call is recorded through the recorder."""

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def tool_failed(self, error_type: Any) -> None:
        error_type = given_error_type("tool_failed", error_type, ErrorType.TOOL)
        found = current_span()
        if found is None or found.span_key is None or not self._recorder.fail_tool_call(found.span_key, error_type):
            logger.issue("tool_failed() outside a tool call: nothing recorded")

    @override
    def annotate_current(self, attributes: dict[str, Any]) -> None:
        found = current_span()
        if found is not None and found.span_key is not None:
            self._recorder.annotate(found.span_key, attributes)

    @override
    def retry_current(self) -> None:
        found = current_span()
        if found is not None and found.span_key is not None:
            self._recorder.retry_tool_call(found.span_key)

    @override
    def record_arguments(self, arguments: Mapping[str, Any], server: str | None = None) -> None:
        found = current_span()
        if found is None or found.span_key is None:
            return
        self._recorder.annotate(found.span_key, {TOOL_ARGS_HASH: args_hash(found.tool_name or "", arguments, server)})

    @override
    def start_own_call(self, name: str) -> OwnToolCall | None:
        """In a run the application marks itself, outside any agent SDK's run, the tool call is reported here (an SDK
        reports its own). Outside any run, a telemetry issue."""
        if sdk_current_span() is not None:
            return None
        marked_run = own_run.get()
        if marked_run is None:
            logger.issue("tool %s called outside any run: not recorded", name)
            return None
        span_key = new_span_key()
        parent = marked_run.span_key or marked_run.root_key
        self._recorder.start_span(marked_run.run_key, span_key, parent, SpanName.TOOL_CALL, tool_name=name)
        token = own_run.set(dataclasses.replace(marked_run, span_key=span_key, tool_name=name, since=stamp()))
        return OwnToolCall(marked_run, span_key, token)

    @override
    def end_own_call(self, started: OwnToolCall, arguments: dict, result: Any, error: BaseException | None) -> None:
        reset_context_variable(own_run, started.token)
        end = SpanEnd(content=content.tool_call(content.json_text(arguments), result))
        if isinstance(error, Exception):
            end.error = str(error) or type(error).__name__
        self._recorder.end_span(started.marked_run.run_key, started.span_key, end)


def annotate_current_tool(attributes: dict[str, Any]) -> None:
    get_global_state().tools.annotate_current(attributes)


def record_tool_arguments(arguments: Mapping[str, Any], server: str | None = None) -> None:
    """Put the fingerprint of the running tool call on its span (never the arguments)."""
    get_global_state().tools.record_arguments(arguments, server)


def tool_failed(error_type: ErrorType = ErrorType.TOOL) -> None:
    """Report that the running tool call failed without raising: a tool that catches its error and answers
    the model with a text. `error_type`: a value of ErrorType (else tool_error, a telemetry issue). Outside a
    tool call, nothing is recorded: a telemetry issue."""
    get_global_state().tools.tool_failed(error_type)


@validate_call
def traced_tool(func: Callable) -> Callable:
    """Decorate a tool function (below the SDK's tool decorator, if any) to record tool.args_hash and
    error.type. In a run(), outside any agent SDK's run, the call is also reported as a
    tool_call.

    The error type of a failed call is the exception's, classified by core/errors/ (the application's
    table first), else ErrorType.TOOL, unless the tool called tool_failed(...) before raising: its type wins. The
    exception is raised again, unchanged. Called again in the same tool
    call (the application retries it, whatever retries it), the last attempt decides."""
    signature = inspect.signature(func)
    name = func.__name__

    def _begin(args: tuple, kwargs: dict) -> tuple[OwnToolCall | None, dict]:
        arguments = {
            key: value
            for key, value in signature.bind(*args, **kwargs).arguments.items()
            if not isinstance(value, run_context_types())
        }
        tools = get_global_state().tools
        started = tools.start_own_call(name)
        if started is None:  # the SDK's tool call: an attempt after a failed one (a retry) clears its error
            tools.retry_current()
        tools.record_arguments(arguments)
        return started, arguments

    def _record_error(exc: BaseException) -> None:
        if isinstance(exc, Exception):
            get_global_state().tools.annotate_current({ERROR_TYPE: classify(exc, ErrorType.TOOL)})

    def _end(started: OwnToolCall | None, arguments: dict, result: Any, error: BaseException | None) -> None:
        if started is not None:
            get_global_state().tools.end_own_call(started, arguments, result, error)

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            started, arguments = _begin(args, kwargs)
            result, error = None, None
            try:
                result = await func(*args, **kwargs)
                return result
            except BaseException as exc:
                error = exc
                _record_error(exc)
                raise
            finally:
                _end(started, arguments, result, error)

        return async_wrapper

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        started, arguments = _begin(args, kwargs)
        result, error = None, None
        try:
            result = func(*args, **kwargs)
            return result
        except BaseException as exc:
            error = exc
            _record_error(exc)
            raise
        finally:
            _end(started, arguments, result, error)

    return wrapper
