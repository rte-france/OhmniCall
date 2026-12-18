#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The agents' spans: agent, agent_turn and handoff."""

from typing import override

from opentelemetry.util.types import AttributeValue

from ..conventions import (
    AGENT_HANDOFF_INDEX,
    AGENT_TURN_INDEX,
    GEN_AI_AGENT_NAME,
    GEN_AI_OPERATION_NAME,
    TRACE_PROVENANCE,
    ErrorType,
    Operation,
    Provenance,
    SpanName,
)
from .handler import SpanHandler, SpanStart
from .state import OpenSpan, RunState, SpanEnd


def enter_agent(span: OpenSpan, state: RunState, agent_name: str | None) -> None:
    """An agent starts working in the run: the span's agent, and the run's first and last agents."""
    span.agent_name = agent_name
    state.entry_agent = state.entry_agent or agent_name
    state.final_agent = agent_name


class Agent(SpanHandler):
    @override
    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, AttributeValue]:
        return {
            GEN_AI_OPERATION_NAME: Operation.INVOKE_AGENT,
            GEN_AI_AGENT_NAME: start.agent_name,
            TRACE_PROVENANCE: provenance,
        }

    @override
    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        enter_agent(span, state, start.agent_name)


class AgentTurn(SpanHandler):
    @override
    def attributes(self, start: SpanStart, state: RunState, provenance: Provenance) -> dict[str, AttributeValue]:
        return {GEN_AI_AGENT_NAME: start.agent_name, AGENT_TURN_INDEX: start.turn_index}

    @override
    def started(self, span: OpenSpan, start: SpanStart, state: RunState) -> None:
        span.agent_name = start.agent_name


class Handoff(SpanHandler):
    @override
    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        span.otel.set_attribute(AGENT_HANDOFF_INDEX, state.ended_spans[SpanName.HANDOFF])
