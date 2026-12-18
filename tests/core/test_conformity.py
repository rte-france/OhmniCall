#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The check of a trace against the convention: what it must report, and the attributes a span may rightly lack."""

from collections.abc import Mapping

import pytest

from ohmnicall._core.conformity import deviations
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_CONVERSATION_ID,
    GEN_AI_OPERATION_NAME,
    GEN_AI_TOOL_NAME,
    GEN_AI_TOOL_TYPE,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_TOOLS_SIZE,
    MESSAGE_CONTENT_CAPTURED,
    PLAN_NUMBER,
    RUN_STATUS,
    SESSION_ID,
    SESSION_TURN_INDEX,
    TOOL_ARGS_HASH,
    TOOL_QUALIFIED_NAME,
    TRACE_ORIGIN,
    TRACE_PROVENANCE,
    USER_ID,
    Operation,
    Origin,
    Provenance,
    RunStatus,
    SpanName,
    ToolType,
)
from ohmnicall._core.span_attributes import SPAN_ATTRIBUTES, RecordedSpan, Trace

USER, SESSION = "u_0123456789abcdef", "s_0123456789abcdef"
RUN_END = 1_000  # when the run of a trace ends, in nanoseconds
USER_TURN = {USER_ID: USER, SESSION_ID: SESSION, TRACE_ORIGIN: Origin.USER, MESSAGE_CONTENT_CAPTURED: False}
RUN = {GEN_AI_OPERATION_NAME: Operation.INVOKE_WORKFLOW, GEN_AI_CONVERSATION_ID: SESSION, SESSION_TURN_INDEX: 1}
LLM_CALL = {
    GEN_AI_OPERATION_NAME: Operation.CHAT,
    LLM_REQUEST_INSTRUCTIONS_SIZE: 10,
    LLM_REQUEST_TOOLS_SIZE: 0,
    LLM_REQUEST_MESSAGES_SIZE: 20,
}
TOKENS = {GEN_AI_USAGE_INPUT_TOKENS: 12, GEN_AI_USAGE_OUTPUT_TOKENS: 3, GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: 0}
TOOL_CALL = {
    GEN_AI_OPERATION_NAME: Operation.EXECUTE_TOOL,
    GEN_AI_TOOL_TYPE: ToolType.FUNCTION,
    GEN_AI_TOOL_NAME: "get_weather",
    TOOL_QUALIFIED_NAME: "tool.get_weather",
    GEN_AI_AGENT_NAME: "expert",
    PLAN_NUMBER: 0,
}


def recorded(
    name: str,
    attributes: Mapping[str, object],
    *,
    span_id: str = "span",
    parent_id: str | None = None,
    end_ns: int = RUN_END - 1,
    is_failed: bool = False,
) -> RecordedSpan:
    return RecordedSpan(name, span_id, parent_id, end_ns, is_failed, attributes)


def root(**attributes: object) -> RecordedSpan:
    return recorded(SpanName.AGENT_RUN, {TRACE_PROVENANCE: Provenance.ROOT, **attributes}, span_id="r", end_ns=RUN_END)


def found(span: RecordedSpan, *others: RecordedSpan) -> list[str]:
    """The deviations of a span, in the trace it makes with the others."""
    return deviations(span, Trace([span, *others]))


def test_every_span_of_the_convention_has_its_attributes():
    assert set(SPAN_ATTRIBUTES) == set(SpanName)


def test_a_span_as_the_convention_wants_it_has_no_deviation():
    assert found(recorded(SpanName.LLM_CALL, USER_TURN | LLM_CALL | TOKENS), root()) == []
    assert found(recorded("custom.sandbox.start", USER_TURN)) == []


def test_every_missing_attribute_is_reported():
    span = recorded(SpanName.GUARDRAIL, USER_TURN)
    assert found(span) == ["missing guardrail.name", "missing guardrail.triggered"]


@pytest.mark.parametrize(
    ("name", "value", "deviation"),
    [
        pytest.param(
            USER_ID,
            "alice@example.org",
            "user.id: String should match pattern '^u_[0-9a-f]{16}$'",
            id="a raw identifier, which the message does not repeat",
        ),
        pytest.param(TRACE_ORIGIN, "batch", "trace.origin: Input should be 'user' or 'background'", id="unknown value"),
        pytest.param(
            GEN_AI_OPERATION_NAME,
            "invoke_agent",
            "gen_ai.operation.name: Input should be <Operation.CHAT: 'chat'>",
            id="another span's value",
        ),
        pytest.param(
            GEN_AI_USAGE_INPUT_TOKENS,
            "12",
            "gen_ai.usage.input_tokens: Input should be a valid integer",
            id="a number sent as text",
        ),
        pytest.param(
            MESSAGE_CONTENT_CAPTURED,
            "false",
            "message_content.captured: Input should be a valid boolean",
            id="a boolean sent as text",
        ),
    ],
)
def test_a_value_the_convention_does_not_allow_is_reported(name, value, deviation):
    assert found(recorded(SpanName.LLM_CALL, USER_TURN | LLM_CALL | TOKENS | {name: value})) == [deviation]


def test_only_background_work_may_have_no_user_and_no_session():
    turn = {TRACE_ORIGIN: Origin.USER, MESSAGE_CONTENT_CAPTURED: False}
    assert found(recorded("custom.work", turn)) == ["missing user.id", "missing session.id"]
    assert found(recorded("custom.work", turn | {TRACE_ORIGIN: Origin.BACKGROUND})) == []


def test_only_a_failed_span_must_have_an_error_type():
    assert found(recorded("custom.work", USER_TURN, is_failed=True)) == ["missing error.type"]
    assert found(recorded("custom.work", USER_TURN | {ERROR_TYPE: "timeout"}, is_failed=True)) == []


def test_only_the_root_run_must_have_the_status_and_the_totals():
    inner_run = recorded(SpanName.AGENT_RUN, USER_TURN | RUN | {TRACE_PROVENANCE: Provenance.MAIN})
    assert found(inner_run) == []
    assert "missing run.status" in found(root())
    assert "missing run.status" not in found(root(**{RUN_STATUS: RunStatus.OK}))


def test_only_a_model_call_cut_short_may_have_no_tokens():
    in_its_run = recorded(SpanName.LLM_CALL, USER_TURN | LLM_CALL)
    assert found(in_its_run, root()) == [f"missing {name}" for name in TOKENS]
    assert found(in_its_run) == [f"missing {name}" for name in TOKENS]  # a trace without its root tells nothing
    assert found(in_its_run._replace(end_ns=RUN_END + 1), root()) == []


def test_only_a_tool_call_that_runs_an_agent_may_have_no_fingerprint():
    tool_call = recorded(SpanName.TOOL_CALL, USER_TURN | TOOL_CALL, span_id="tool")
    agent = recorded(SpanName.AGENT_RUN, {TRACE_PROVENANCE: Provenance.SUBAGENT}, parent_id="tool")
    assert found(tool_call) == [f"missing {TOOL_ARGS_HASH}"]
    assert found(tool_call, agent) == []
