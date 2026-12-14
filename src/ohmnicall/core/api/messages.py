#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The messages: the message being handled, as the application reports it.

user_turn_context() for a turn of a user's conversation, background_turn_context() for work no user is waiting
for. Called once at each entry point of a message, before the agent runs, or as a `with` block around the
message's handling. The values live in a context variable: they follow everything started afterwards for
that message (agents, model calls, tool calls, sub-tasks), never mix two messages handled at once, and end
with the `with` block. The package pseudonymizes the identifiers itself: the application passes them raw.

Both hand the call to the package's state (AbstractMessageTelemetry, interfaces.py): NoOpMessageTelemetry
(no_op.py), which records nothing, until setup() puts MessageTelemetry in its place.
"""

import itertools
from collections.abc import Iterator
from contextlib import AbstractContextManager
from contextvars import ContextVar, Token
from typing import Any, NamedTuple, override

from opentelemetry import context as otel_context
from opentelemetry.trace import INVALID_SPAN, SpanContext, get_current_span, set_span_in_context

from ..conventions import FIRST_TURN_INDEX, SESSION_ID, SESSION_TURN_INDEX, TRACE_ORIGIN, USER_ID, Origin
from ..correlation.pseudonymize import Pseudonymizer
from ..interfaces import AbstractMessageTelemetry
from ..logger import logger
from ..state import get_global_state
from ..util.context_variables import context_owner, reset_context_variable

_current: ContextVar[dict[str, Any] | None] = ContextVar("telemetry_context", default=None)
# The message's runs that end with a summary, counted: one is expected per message.
_runs: ContextVar[Iterator[int] | None] = ContextVar("telemetry_message_runs", default=None)
# The span background work was started from, which its runs' roots link to (None: a user's turn, or none open).
_started_from: ContextVar[SpanContext | None] = ContextVar("telemetry_started_from", default=None)


class _Detached(NamedTuple):
    """OpenTelemetry's context before background work left the caller's trace, and where it was left."""

    token: Token
    owner: tuple[int, int | None]


class _Tokens(NamedTuple):
    """What brings the previous message back."""

    values: Token  # its values
    runs: Token  # its run counter
    started_from: Token  # the span its background work was started from
    trace: _Detached | None  # OpenTelemetry's context, when background work left the caller's trace


class _Message:
    """The message reported; as a `with` block, the previous one is back at its end."""

    def __init__(self, tokens: _Tokens) -> None:
        self._tokens: _Tokens | None = tokens

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> None:
        if self._tokens is not None:
            reset_context_variable(_current, self._tokens.values)
            reset_context_variable(_runs, self._tokens.runs)
            reset_context_variable(_started_from, self._tokens.started_from)
            # Put back where it was left only: elsewhere (a generator closed by another task) the context it was
            # left in is not the current one, and ends with its task.
            if self._tokens.trace is not None and self._tokens.trace.owner == context_owner():
                otel_context.detach(self._tokens.trace.token)
            self._tokens = None


class MessageTelemetry(AbstractMessageTelemetry):
    """The package set up: the message's values, its identifiers pseudonymized, follow everything started for it."""

    def __init__(self, pseudonymizer: Pseudonymizer) -> None:
        self._pseudonymizer = pseudonymizer

    @override
    def user_turn(self, user_id: str, session_id: str, turn_index: int) -> _Message:
        if turn_index < FIRST_TURN_INDEX:
            logger.issue("a user's turn ranked %s: the first one of a session is %s", turn_index, FIRST_TURN_INDEX)
        values = self._values(user_id, session_id, {TRACE_ORIGIN: Origin.USER, SESSION_TURN_INDEX: turn_index})
        # The span open when the message arrives (the web request) carries them too: the trace's root.
        get_current_span().set_attributes(values)
        return _Message(self._set(values, started_from=None, trace=None))

    @override
    def background_turn(self, user_id: str | None, session_id: str | None) -> _Message:
        # Work no user is waiting for gets a trace of its own: only OpenTelemetry's current span is left (its
        # baggage and the application's own context variables stay); its runs' roots link to that span.
        caller = get_current_span().get_span_context()
        trace = _Detached(otel_context.attach(set_span_in_context(INVALID_SPAN)), context_owner())
        values = self._values(user_id, session_id, {TRACE_ORIGIN: Origin.BACKGROUND})
        return _Message(self._set(values, started_from=caller if caller.is_valid else None, trace=trace))

    def _values(self, user_id: str | None, session_id: str | None, values: dict[str, Any]) -> dict[str, Any]:
        identifiers = {
            USER_ID: self._pseudonymizer.user(user_id) if user_id else None,
            SESSION_ID: self._pseudonymizer.session(session_id) if session_id else None,
        }
        return {key: value for key, value in {**identifiers, **values}.items() if value is not None}

    @staticmethod
    def _set(values: dict[str, Any], started_from: SpanContext | None, trace: _Detached | None) -> _Tokens:
        return _Tokens(
            values=_current.set(values),
            runs=_runs.set(itertools.count(1)),
            started_from=_started_from.set(started_from),
            trace=trace,
        )


def user_turn_context(user_id: str, session_id: str, turn_index: int) -> AbstractContextManager[None]:
    """Report a turn of a user's conversation: the user and the session (raw ids), and the message's rank in
    the session (1 for the first one). Called alone, or as `with telemetry.user_turn_context(...):` around the
    message's handling."""
    return get_global_state().messages.user_turn(user_id, session_id, turn_index)


def background_turn_context(user_id: str | None, session_id: str | None = None) -> AbstractContextManager[None]:
    """Report work no user is waiting for (a suggestion, a summary, a scheduled job): the user it is done for,
    if any, and the session it follows, if any (raw ids); it has no rank. Its runs start a trace of their own,
    linked to the span open when it is called (the turn that started it). Called alone, or as
    `with telemetry.background_turn_context(...):` around the work."""
    return get_global_state().messages.background_turn(user_id, session_id)


def run_counter() -> Iterator[int] | None:
    """Counts the runs of the message being handled (None outside one)."""
    return _runs.get()


def current() -> dict[str, Any]:
    """The message being handled (empty outside one)."""
    return dict(_current.get() or {})


def started_from() -> SpanContext | None:
    """The span the background work being handled was started from (None: a user's turn, or none open)."""
    return _started_from.get()
