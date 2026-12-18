#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The runs: the run the application marks around its own code (run()), whose caller gets what the run records,
the failures the application handles itself (run_failed()), and the runs an adapter reports cut short.

Each adapter exposes it as `run`, imported from the module of the application's library:

- `ohmnicall.openai.run(name)`: with the OpenAI SDK alone, no library reports runs: the application marks the
  code that handles one message, and `name` is the run's agent;
- `ohmnicall.openai_agents.run()`, `ohmnicall.pydantic_ai.run()`: the library reports its runs; the application
  marks the code around them that changes what its caller gets (retries, a time limit, several runs in a row, an
  error after the agent): one run per call, whose agents are the library's.

As a decorator of a function (sync or async), above any @retry, or as a `with` block (inside a generator, which a
decorator cannot cover). The run is an agent_run span with its summary; the library's runs and the @traced_tool
functions inside are part of it. Inside a run already known, it does nothing.

Each function hands the call to the package's state (AbstractRunTelemetry, interfaces.py): NoOpRunTelemetry
(no_op.py), which does nothing, until setup() puts RunTelemetry in its place.
"""

import functools
import inspect
from collections.abc import Callable
from types import TracebackType
from typing import cast, override

from ..conventions import ErrorType
from ..current_span import current_span
from ..errors.classes import is_interruption
from ..errors.classification import classify, given_error_type
from ..interfaces import AbstractRunTelemetry
from ..logger import logger
from ..recording import OpenSpan, Recorder, SpanEnd
from ..state import get_global_state


class RunTelemetry(AbstractRunTelemetry):
    """The package set up: each run() is an agent_run span with its summary, unless a run is already known."""

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def enter(self, name: str | None) -> OpenSpan | None:
        """The root of the run entered; None inside a run already known, and when the telemetry fails to start it."""
        return None if current_span() is not None else self._recorder.start_run(name)

    @override
    def exit(self, root: OpenSpan | None, exc: BaseException | None) -> None:
        if root is None:
            return
        if root.run.entry_agent is None:
            logger.issue(
                "run() of an agent library around code that started no agent: with the OpenAI SDK alone, "
                "use ohmnicall.openai.run(name)"
            )
        end = SpanEnd()
        if exc is not None and is_interruption(exc):
            root.run.interrupted = True
        elif exc is not None:
            end.exception_class = type(exc)
            end.error_type = classify(exc, ErrorType.OTHER)
        self._recorder.end_run(root, end)

    @override
    def run_failed(self, error_type: ErrorType) -> None:
        error_type = given_error_type("run_failed", error_type, ErrorType.OTHER)
        found = current_span()
        if found is None:
            logger.issue("run_failed() outside a run: nothing recorded")
            return
        if found.run.reported_error_type is None:  # the first report gives its type
            found.run.reported_error_type = error_type


def run_failed(error_type: ErrorType = ErrorType.OTHER) -> None:
    """Report that the current run failed without raising: the application handles the failure itself (an answer it
    cannot use, returned as None). `error_type`: a value of ErrorType (else _OTHER, a telemetry issue). Called in the
    run() around the code, the run ends in error even though no exception leaves it. Outside a run, nothing is
    recorded: a telemetry issue."""
    get_global_state().runs.run_failed(error_type)


class Run:
    """One run per call of the decorated function, or per `with` block. What leaves it decides its status, never what
    failed inside: an exception fails it, with its own error type (_core/errors/, else ErrorType.OTHER), and is raised
    again; a cancellation (is_interruption()) interrupts it. Without either, it is interrupted when its latest SDK run
    was cut short (a stream left before its end), else ok. A failure the application reports (run_failed) comes first.

    `name`: the run's agent (gen_ai.agent.name of the run and its summary) when no library reports agents (the OpenAI
    SDK alone); None when the library's runs inside name the agents."""

    def __init__(self, name: str | None) -> None:
        self.name = name
        self._roots: list[OpenSpan | None] = []  # one per `with`: the root of the run entered

    def __call__[F: Callable[..., object]](self, func: F) -> F:
        if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            raise TypeError("run() decorates a function, not a generator: use it as a `with` block inside")
        name = self.name
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: object, **kwargs: object) -> object:
                with Run(name):
                    return await func(*args, **kwargs)

            return cast(F, async_wrapper)

        @functools.wraps(func)
        def wrapper(*args: object, **kwargs: object) -> object:
            with Run(name):
                return func(*args, **kwargs)

        return cast(F, wrapper)

    def __enter__(self) -> "Run":
        self._roots.append(get_global_state().runs.enter(self.name))
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        get_global_state().runs.exit(self._roots.pop(), exc)
