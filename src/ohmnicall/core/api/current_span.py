#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0
"""Where the application's code is running when it calls the package: the run and the span in progress
(CurrentSpan), so that a call that names neither (tool_failed(), plan(), @traced_tool) is put on them.

Three sources know it: each agent SDK's adapter, for its runs (register_adapter), and the run the application marks
itself (run(), runs.py), kept in own_run. When runs are nested (an agent called from another run's tool), the one that
became current last is where the code runs: each carries its stamp (stamp())."""

import dataclasses
import itertools
from contextvars import ContextVar

from ..recording import CurrentSpan, RunKey, SpanKey
from ..state import CurrentSpanSource, get_global_state

_stamps = itertools.count(1)


@dataclasses.dataclass(frozen=True)
class OwnRun:
    """A run the application marks itself (run()), and the tool call in progress in it."""

    run_key: RunKey
    root_key: SpanKey  # its agent_run span
    agent_name: str | None = None  # the run's name
    span_key: SpanKey | None = None
    tool_name: str | None = None
    since: int = 0  # stamp() when it became current


own_run: ContextVar[OwnRun | None] = ContextVar("telemetry_own_run", default=None)


def stamp() -> int:
    """An increasing number: the later a span becomes current, the higher its stamp."""
    return next(_stamps)


def register_adapter(source: CurrentSpanSource, context_types: tuple[type, ...] = ()) -> None:
    """An adapter tells where the application's code is running, and which tool arguments are its
    SDK's run context."""
    state = get_global_state()
    if source not in state.current_span_sources:
        state.current_span_sources.append(source)
    state.run_context_types = tuple(dict.fromkeys(state.run_context_types + context_types))


def _latest(found: list[CurrentSpan]) -> CurrentSpan | None:
    return max(found, key=lambda span: span.since) if found else None


def _from_sources() -> list[CurrentSpan]:
    return [found for found in (source() for source in get_global_state().current_span_sources) if found is not None]


def sdk_current_span() -> CurrentSpan | None:
    """Where the application's code is running, as an agent SDK knows it (None outside its runs)."""
    return _latest(_from_sources())


def current_span() -> CurrentSpan | None:
    """Where the application's code is running: the latest of the agent SDKs' runs and of the run
    the application marks itself."""
    found = _from_sources()
    marked_run = own_run.get()
    if marked_run is not None:
        found.append(
            CurrentSpan(
                marked_run.run_key, marked_run.span_key or marked_run.root_key, marked_run.tool_name, marked_run.since
            )
        )
    return _latest(found)


def run_context_types() -> tuple[type, ...]:
    """The tool arguments that are an agent SDK's run context: never hashed."""
    return get_global_state().run_context_types
