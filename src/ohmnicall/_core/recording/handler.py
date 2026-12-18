#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""How the spans of one kind are recorded: what a span gets when it starts and when it ends.

One subclass per span kind with a logic of its own (agent_run.py, agent.py, llm_call.py, tool_call.py). This base
class gives what every span gets: its parent, its provenance, its error status. It is the handler of the other kinds
(mcp_list_tools, guardrail) and of the spans an adapter names itself.
"""

import builtins
import threading
from dataclasses import dataclass

from opentelemetry import context as otel_context
from opentelemetry.trace import Span, Status, StatusCode, set_span_in_context
from opentelemetry.util.types import AttributeValue

from ..conventions import ERROR_TYPE, EXCEPTION_TYPE, ErrorType, Provenance
from .state import OpenSpan, RunState, Sinks, SpanEnd, clean


@dataclass(frozen=True)
class SpanStart:
    """What an adapter knows when a span starts, besides its kind."""

    parent: OpenSpan | None = None  # the open span it hangs under; none: the run's root
    agent_name: str | None = None
    turn_index: int | None = None
    tool_name: str | None = None
    activate: bool = True  # the current OTel span until it ends
    is_sdk_span: bool = False  # as on the span (OpenSpan)
    ended_by_adapter: bool = False  # idem


class SpanHandler:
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

    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, AttributeValue]:
        """The span's own attributes when it starts, besides the run's correlation."""
        return {}

    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        """The started span in its run's state."""

    def describe(self, end: SpanEnd, span: OpenSpan) -> None:
        """The ending span's own attributes, which it gets even when it ends after its run."""
        span.otel.set_attributes(clean(end.attributes))

    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        """The ending span in its run, still open: the run's state, what the span takes from it, its event."""


def set_error(otel_span: Span, error_type: ErrorType, description: str) -> None:
    """The span failed."""
    otel_span.set_attribute(ERROR_TYPE, error_type)
    otel_span.set_status(Status(StatusCode.ERROR, description))


def end_status(span: OpenSpan, end: SpanEnd) -> ErrorType | None:
    """An ending span's error status; returns its error type, None when it did not fail. It failed when its adapter
    gives an error type, or when the application reports one, which wins. An exception is described by its class name
    only: its text often holds what the user or the model wrote."""
    error_type, raised = end.error_type, end.exception_class
    if error_type is not None and raised is None and span.raised_error is not None:
        error_type, raised = span.raised_error  # the SDK does not give the exception: what the tool raised
    error_type = span.reported_error_type or error_type
    if error_type is not None:
        set_error(span.otel, error_type, raised.__name__ if raised is not None else end.error or error_type)
        if raised is not None:
            span.exception_type = _full_class_name(raised)
            span.otel.set_attribute(EXCEPTION_TYPE, span.exception_type)
    return error_type


def _full_class_name(exception_class: type[BaseException]) -> str:
    """The class's full name, as OpenTelemetry's SDK writes it: after its module's, except Python's own classes."""
    module, name = exception_class.__module__, exception_class.__qualname__
    return name if module == builtins.__name__ else f"{module}.{name}"
