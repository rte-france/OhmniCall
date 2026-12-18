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

import dataclasses
from contextlib import AbstractContextManager, ExitStack
from contextvars import ContextVar, Token
from typing import override

from opentelemetry import context as otel_context
from opentelemetry.context import Context
from opentelemetry.trace import INVALID_SPAN, SpanContext, get_current_span, set_span_in_context
from opentelemetry.util.types import AttributeValue

from ..conventions import FIRST_TURN_INDEX, SESSION_ID, SESSION_TURN_INDEX, TRACE_ORIGIN, USER_ID, Origin
from ..correlation.pseudonymize import Pseudonymizer
from ..current_span import with_current_span
from ..interfaces import AbstractMessageTelemetry
from ..logger import logger
from ..state import get_global_state
from ..util.context_variables import context_owner, reset_context_variable


@dataclasses.dataclass(frozen=True)
class _Turn:
    """The message being handled."""

    values: dict[str, AttributeValue]  # its identifiers, pseudonymized, its origin and its rank
    # The span background work was started from, which its runs' roots link to (None: a user's turn, or none open).
    started_from: SpanContext | None


_OUTSIDE_A_MESSAGE = _Turn(values={}, started_from=None)
_turn: ContextVar[_Turn] = ContextVar("telemetry_turn", default=_OUTSIDE_A_MESSAGE)


class _TurnContext:
    """The turn reported; as a `with` block, the previous one is back at its end."""

    def __init__(self, undo: ExitStack) -> None:
        self._undo = undo  # what puts the previous turn back, the last set first

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> None:
        self._undo.close()


def _detach_trace(token: Token[Context], owner: tuple[int, int | None]) -> None:
    """Put OpenTelemetry's context back where it was left only: elsewhere (a generator closed by another task) the
    context it was left in is not the current one, and ends with its task."""
    if owner == context_owner():
        otel_context.detach(token)


class MessageTelemetry(AbstractMessageTelemetry):
    """The package set up: the message's values, its identifiers pseudonymized, follow everything started for it."""

    def __init__(self, pseudonymizer: Pseudonymizer) -> None:
        self._pseudonymizer = pseudonymizer

    @override
    def user_turn(self, user_id: str, session_id: str, turn_index: int) -> _TurnContext:
        rank = turn_index if type(turn_index) is int else None
        if rank is None:
            logger.issue("user_turn_context(): the turn index is not an int: the message is recorded without its rank")
        elif rank < FIRST_TURN_INDEX:
            logger.issue("a user's turn ranked %s: the first one of a session is %s", rank, FIRST_TURN_INDEX)
        values = self._values(user_id, session_id, {TRACE_ORIGIN: Origin.USER, SESSION_TURN_INDEX: rank})
        # The span open when the message arrives (the web request) carries them too: the trace's root.
        get_current_span().set_attributes(values)
        with ExitStack() as undo:
            self._push_turn(undo, values, started_from=None)
            return _TurnContext(undo.pop_all())

    @override
    def background_turn(self, user_id: str | None, session_id: str | None) -> _TurnContext:
        # Work no user is waiting for gets a trace and runs of its own: only the current span is left, OpenTelemetry's
        # and the package's (the baggage and the application's own context variables stay); its runs' roots link to
        # that span.
        caller = get_current_span().get_span_context()
        started_from = caller if caller.is_valid else None
        values = self._values(user_id, session_id, {TRACE_ORIGIN: Origin.BACKGROUND})
        outside_any_run = with_current_span(None, set_span_in_context(INVALID_SPAN))
        with ExitStack() as undo:  # all or nothing: what is set is undone here if a step fails
            undo.callback(_detach_trace, otel_context.attach(outside_any_run), context_owner())
            self._push_turn(undo, values, started_from)
            return _TurnContext(undo.pop_all())

    def _values(
        self, user_id: str | None, session_id: str | None, values: dict[str, AttributeValue]
    ) -> dict[str, AttributeValue]:
        identifiers = {
            USER_ID: self._pseudonymizer.user(user_id) if user_id else None,
            SESSION_ID: self._pseudonymizer.session(session_id) if session_id else None,
        }
        return {key: value for key, value in {**identifiers, **values}.items() if value is not None}

    @staticmethod
    def _push_turn(undo: ExitStack, values: dict[str, AttributeValue], started_from: SpanContext | None) -> None:
        token = _turn.set(_Turn(values, started_from))
        undo.callback(reset_context_variable, _turn, token)


def user_turn_context(user_id: str, session_id: str, turn_index: int) -> AbstractContextManager[None]:
    """Report a turn of a user's conversation: the user and the session (raw ids), and the message's rank in
    the session (1 for the first one). Called alone, or as `with telemetry.user_turn_context(...):` around the
    message's handling."""
    return get_global_state().messages.user_turn(user_id, session_id, turn_index)


def background_turn_context(user_id: str | None, session_id: str | None = None) -> AbstractContextManager[None]:
    """Report work no user is waiting for (a suggestion, a summary, a scheduled job): the user it is done for,
    if any, and the session it follows, if any (raw ids); it has no rank. Its runs start a trace of their own,
    linked to the span open when it is called (the turn that started it), even when it is called in a run in progress
    (a task created in it, or in one of its tools). Called alone, or as
    `with telemetry.background_turn_context(...):` around the work."""
    return get_global_state().messages.background_turn(user_id, session_id)


def forget_message() -> None:
    """Forget the message being handled, in the current context: what follows is outside any message, as each test
    starts (pytest_fixtures.py)."""
    _turn.set(_OUTSIDE_A_MESSAGE)


def current() -> dict[str, AttributeValue]:
    """The message being handled (empty outside one)."""
    return dict(_turn.get().values)


def started_from() -> SpanContext | None:
    """The span the background work being handled was started from (None: a user's turn, or none open)."""
    return _turn.get().started_from
