#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""How the spans of one kind are recorded: what a span gets when it starts and when it ends.

One subclass per span kind of the convention (agent_run.py, agent.py, llm_call.py, tool_call.py,
mcp_list_tools.py, guardrail.py). This base class records what every span gets, and is the handler of
the spans an adapter names itself: the run's correlation, the parent, the error status.
"""

import threading
from dataclasses import dataclass
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry.trace import Status, StatusCode, set_span_in_context

from ..conventions import ERROR_TYPE, ErrorType, Provenance
from .state import OpenSpan, RunState, Sinks, SpanEnd


@dataclass(frozen=True)
class SpanStart:
    """What an adapter knows when a span starts, besides its kind."""

    parent: OpenSpan | None
    agent_name: str | None = None
    turn_index: int | None = None
    tool_name: str | None = None
    activate: bool = True  # the current OTel span until it ends


class SpanHandler:
    # An error ending the span is the run's error.
    fails_the_run = True

    def __init__(self, sinks: Sinks, lock: threading.Lock) -> None:
        self.sinks = sinks
        self.lock = lock  # the recorder's: what other threads read (plans) is changed under it

    def provenance(self, start: SpanStart, state: RunState) -> Provenance:
        """Whose work the span is: its parent's, the main agents' right under the run's root."""
        if start.parent is None or start.parent.provenance == Provenance.ROOT:
            return Provenance.MAIN
        return start.parent.provenance

    def parent_context(self, start: SpanStart, state: RunState) -> otel_context.Context:
        """The OTel context the span hangs under: its parent, else the run's root."""
        if start.parent is not None:
            return set_span_in_context(start.parent.otel)
        if state.root is None:
            return otel_context.get_current()
        return set_span_in_context(state.root.otel)

    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, Any]:
        """The span's own attributes when it starts, besides the run's correlation."""
        return {}

    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        """The started span in its run's state."""

    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        """The ending span's attributes, and its run's state."""


def end_status(span: OpenSpan, end: SpanEnd) -> ErrorType | None:
    """An ending span's error status; returns its error type, if any."""
    otel_span = span.otel
    error_type = span.error_type
    if end.error is not None:
        error_type = error_type or end.error_type
        otel_span.set_status(Status(StatusCode.ERROR, end.error))
    if error_type:
        otel_span.set_attribute(ERROR_TYPE, error_type)
        if end.error is None:
            otel_span.set_status(Status(StatusCode.ERROR, error_type))
    return error_type


class AdapterSpan(SpanHandler):
    """A span an adapter names itself (custom.*: a library's own operation, a sandbox's file read or command).
    A library may fail one and go on (a command's exit code goes back to the model): the run fails when the error
    leaves the library, on the spans of the convention that end with it."""

    fails_the_run = False
