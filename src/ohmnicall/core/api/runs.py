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
from typing import Any, override

from ..conventions import ErrorType, SpanName
from ..errors.classification import classify, given_error_type
from ..interfaces import AbstractRunTelemetry, Entered
from ..logger import logger
from ..recording import Recorder, RunKey, SpanEnd, SpanKey, new_run_key
from ..state import get_global_state
from ..util.context_variables import reset_context_variable
from .current_span import OwnRun, current_span, own_run, stamp


class RunTelemetry(AbstractRunTelemetry):
    """The package set up: each run() is an agent_run span with its summary, unless a run is already known."""

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    @override
    def enter(self, name: str | None) -> Entered:
        if current_span() is not None:
            return None
        run_key = new_run_key()
        marked_run = OwnRun(run_key, SpanKey(f"run.{run_key}"), name, since=stamp())
        self._recorder.start_run(run_key)
        self._recorder.start_span(run_key, marked_run.root_key, None, SpanName.AGENT_RUN, agent_name=name)
        return marked_run, own_run.set(marked_run)

    @override
    def exit(self, entered: Entered, exc: BaseException | None) -> None:
        if entered is None:
            return
        marked_run, token = entered
        recorder = self._recorder
        reset_context_variable(own_run, token)
        if marked_run.agent_name is None and not recorder.has_agent(marked_run.run_key):
            logger.issue(
                "run() of an agent library around code that started no agent: with the OpenAI SDK alone, "
                "use ohmnicall.openai.run(name)"
            )
        end = SpanEnd()
        if isinstance(exc, Exception):
            end.error = str(exc) or type(exc).__name__
            end.error_type = classify(exc, ErrorType.OTHER)
        elif exc is not None:  # cancelled (asyncio.CancelledError, GeneratorExit...)
            recorder.mark_interrupted(marked_run.run_key)
        else:
            recorder.mark_ended_without_exception(marked_run.run_key)
        recorder.end_span(marked_run.run_key, marked_run.root_key, end)
        recorder.end_run(marked_run.run_key)

    @override
    def run_failed(self, error_type: Any) -> None:
        error_type = given_error_type("run_failed", error_type, ErrorType.OTHER)
        found = current_span()
        if found is None:
            logger.issue("run_failed() outside a run: nothing recorded")
            return
        self._recorder.fail_run(found.run_key, error_type)

    @override
    def mark_interrupted(self, run_key: RunKey) -> None:
        self._recorder.mark_interrupted(run_key)


def run_failed(error_type: ErrorType = ErrorType.OTHER) -> None:
    """Report that the current run failed without raising: the application handles the failure itself (an answer it
    cannot use, returned as None). `error_type`: a value of ErrorType (else _OTHER, a telemetry issue). Called in the
    run() around the code, the run ends in error even though no exception leaves it. Outside a run, nothing is
    recorded: a telemetry issue."""
    get_global_state().runs.run_failed(error_type)


def mark_run_interrupted(run_key: RunKey) -> None:
    """A run the application cut short, as an adapter reports it."""
    get_global_state().runs.mark_interrupted(run_key)


class Run:
    """One run per call of the decorated function, or per `with` block. An exception leaving it fails the run (the
    first precise error recorded in it, else the exception's, classified by core/errors/, else ErrorType.OTHER) and
    is raised again; a cancellation leaving it interrupts it. Without either, what failed inside was handled (caught,
    retried): the run fails only when the application reports it (run_failed), and is interrupted when its latest SDK
    run was cut short (a stream left before its end), else ok.

    `name`: the run's agent (gen_ai.agent.name of the run and its summary) when no library reports agents (the OpenAI
    SDK alone); None when the library's runs inside name the agents."""

    def __init__(self, name: str | None) -> None:
        self.name = name
        self._entered: list[Entered] = []  # one per `with`

    def __call__(self, func: Callable) -> Callable:
        if inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
            raise TypeError("run() decorates a function, not a generator: use it as a `with` block inside")
        name = self.name
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with Run(name):
                    return await func(*args, **kwargs)

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with Run(name):
                return func(*args, **kwargs)

        return wrapper

    def __enter__(self) -> "Run":
        self._entered.append(get_global_state().runs.enter(self.name))
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> None:
        get_global_state().runs.exit(self._entered.pop(), exc)
