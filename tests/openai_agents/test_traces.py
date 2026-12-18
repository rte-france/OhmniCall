#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The application's run() decides which run an openai-agents span belongs to, whatever SDK trace it is in: a trace
resumed after an approval, opened around run(), shared by two runs, or left by background work started in a tool."""

import asyncio
from collections import Counter

import pytest
from agents import Agent, Runner, RunResultStreaming, function_tool, trace

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    RUN_LLM_CALLS,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    TRACE_ORIGIN,
    Origin,
    RunStatus,
    SpanName,
)
from ohmnicall.openai_agents import mark_interrupted, run
from tests.fake_openai import FakeOpenAI, answer_message, tool_call_message
from tests.openai_agents.served import run_config

USER, SESSION = "alice", "session-1"
QUESTION = "What is the weather in Lyon?"
OUTSIDE_RUN = "run outside run(), not recorded"
ONE_ANSWER = {
    SpanName.AGENT_RUN: 2,  # the application's run() and the SDK's run in it
    SpanName.AGENT: 1,
    SpanName.AGENT_TURN: 1,
    SpanName.LLM_CALL: 1,
}


@function_tool(needs_approval=True)
def pay() -> str:
    """Pay."""
    return "paid"


async def ask(agent: Agent) -> None:
    await Runner.run(agent, QUESTION, run_config=run_config(FakeOpenAI(answer_message("sunny"))))


def names_by_trace(ohmnicall_telemetry) -> list[Counter]:
    """The spans of each OpenTelemetry trace, counted by name, the first trace ended first."""
    traces: dict[int, Counter] = {}
    for span in ohmnicall_telemetry.span_list():
        traces.setdefault(span.context.trace_id, Counter())[span.name] += 1
    return list(traces.values())


def calls_by_run(ohmnicall_telemetry) -> list[tuple[int, int]]:
    """The model and tool calls of each run, from its summary."""
    return [
        (summary.attributes[RUN_LLM_CALLS], summary.attributes[RUN_TOOL_CALLS])
        for summary in ohmnicall_telemetry.summaries()
    ]


async def test_a_run_resumed_after_an_approval_has_its_approved_call_and_its_answer(ohmnicall_telemetry):
    """The SDK resumes the trace without starting it again: the second run() tells where its spans go. It opens a span
    for the call that waits, and another one for the call approved."""
    agent = Agent(name="cashier", tools=[pay])
    config = run_config(FakeOpenAI(tool_call_message("pay"), answer_message("done")))
    with telemetry.user_turn_context(USER, SESSION, 1), run():
        result = await Runner.run(agent, "Pay", run_config=config)
    state = result.to_state()
    state.approve(result.interruptions[0])
    with telemetry.user_turn_context(USER, SESSION, 2), run():
        resumed = await Runner.run(agent, state, run_config=config)
    assert resumed.final_output == "done"
    assert calls_by_run(ohmnicall_telemetry) == [(1, 1), (1, 1)]
    _, resumed_spans = names_by_trace(ohmnicall_telemetry)
    assert (resumed_spans[SpanName.TOOL_CALL], resumed_spans[SpanName.LLM_CALL]) == (1, 1)
    assert ohmnicall_telemetry.check_all_closed()


async def test_a_run_resumed_for_the_same_message_is_a_run_of_its_own_without_a_warning(ohmnicall_telemetry, otlp_logs):
    agent = Agent(name="cashier", tools=[pay])
    config = run_config(FakeOpenAI(tool_call_message("pay"), answer_message("done")))
    with telemetry.user_turn_context(USER, SESSION, 1):
        with run():
            result = await Runner.run(agent, "Pay", run_config=config)
        state = result.to_state()
        state.approve(result.interruptions[0])
        with run():
            await Runner.run(agent, state, run_config=config)
    assert calls_by_run(ohmnicall_telemetry) == [(1, 1), (1, 1)]
    assert otlp_logs() == []


async def test_a_run_resumed_in_the_same_run_is_part_of_it(ohmnicall_telemetry):
    agent = Agent(name="cashier", tools=[pay])
    config = run_config(FakeOpenAI(tool_call_message("pay"), answer_message("done")))
    with telemetry.user_turn_context(USER, SESSION, 1), run():
        result = await Runner.run(agent, "Pay", run_config=config)
        state = result.to_state()
        state.approve(result.interruptions[0])
        await Runner.run(agent, state, run_config=config)
    assert calls_by_run(ohmnicall_telemetry) == [(2, 2)]
    assert ohmnicall_telemetry.check_all_closed()


async def test_a_trace_opened_around_run_loses_nothing(ohmnicall_telemetry, otlp_logs):
    with telemetry.user_turn_context(USER, SESSION, 1), trace("workflow"), run():
        await ask(Agent(name="assistant"))
    assert names_by_trace(ohmnicall_telemetry) == [ONE_ANSWER]
    assert otlp_logs() == []
    assert ohmnicall_telemetry.check_all_closed()


async def test_a_trace_opened_around_two_runs_gives_each_its_own_spans(ohmnicall_telemetry):
    with trace("workflow"):
        for rank, name in enumerate(("planner", "executor"), start=1):
            with telemetry.user_turn_context(USER, SESSION, rank), run():
                await ask(Agent(name=name))
    assert names_by_trace(ohmnicall_telemetry) == [ONE_ANSWER, ONE_ANSWER]
    assert [summary.attributes[GEN_AI_AGENT_NAME] for summary in ohmnicall_telemetry.summaries()] == [
        "planner",
        "executor",
    ]


async def test_an_sdk_run_outside_run_is_reported_once(ohmnicall_telemetry, otlp_logs):
    """Nothing is recorded, and one issue says why, not one per span."""
    with telemetry.user_turn_context(USER, SESSION, 1):
        await ask(Agent(name="assistant"))
    assert [OUTSIDE_RUN in str(record.body) for record in otlp_logs()] == [True]
    assert ohmnicall_telemetry.span_list() == []


async def test_an_sdk_run_that_outlives_the_run_it_was_started_in_is_reported_once(ohmnicall_telemetry, otlp_logs):
    """Background work started in a tool without a run() of its own: it has none once the message's has ended."""
    answered = asyncio.Event()
    suggestions: list[asyncio.Task[None]] = []

    async def suggest() -> None:
        await answered.wait()
        await ask(Agent(name="suggestion"))

    @function_tool
    async def start_suggestion() -> str:
        """Start a suggestion for later."""
        suggestions.append(asyncio.create_task(suggest()))
        return "started"

    server = FakeOpenAI(tool_call_message("start_suggestion"), answer_message("sunny"))
    with telemetry.user_turn_context(USER, SESSION, 1), run():
        agent = Agent(name="assistant", tools=[start_suggestion])
        await Runner.run(agent, QUESTION, run_config=run_config(server))
    answered.set()
    await asyncio.gather(*suggestions)
    assert [OUTSIDE_RUN in str(record.body) for record in otlp_logs()] == [True]
    assert calls_by_run(ohmnicall_telemetry) == [(2, 1)]
    assert ohmnicall_telemetry.check_all_closed()


@pytest.mark.parametrize("outlives_the_message", [False, True], ids=["ends first", "outlives the message"])
async def test_background_work_started_in_a_tool_is_a_run_of_its_own(ohmnicall_telemetry, outlives_the_message):
    """The task copies the SDK's current trace: its agent's spans are in it, and go on after the SDK ends it."""
    answered = asyncio.Event()
    suggestions: list[asyncio.Task[None]] = []

    @function_tool
    async def wait_for_the_answer() -> str:
        """A tool of the background agent, at work when the message's run ends."""
        if outlives_the_message:
            await answered.wait()
        return "ok"

    async def suggest() -> None:
        agent = Agent(name="suggestion", tools=[wait_for_the_answer])
        server = FakeOpenAI(tool_call_message("wait_for_the_answer"), answer_message("Ask about Paris."))
        with telemetry.background_turn_context(USER, SESSION), run():
            await Runner.run(agent, "Suggest", run_config=run_config(server))

    @function_tool
    async def start_suggestion() -> str:
        """Start a suggestion for later."""
        suggestions.append(asyncio.create_task(suggest()))
        if not outlives_the_message:
            await asyncio.gather(*suggestions)
        return "started"

    server = FakeOpenAI(tool_call_message("start_suggestion"), answer_message("sunny"))
    with telemetry.user_turn_context(USER, SESSION, 1), run():
        agent = Agent(name="assistant", tools=[start_suggestion])
        await Runner.run(agent, QUESTION, run_config=run_config(server))
    answered.set()
    await asyncio.gather(*suggestions)

    summaries = {summary.attributes[GEN_AI_AGENT_NAME]: summary for summary in ohmnicall_telemetry.summaries()}
    assert {name: summary.attributes[TRACE_ORIGIN] for name, summary in summaries.items()} == {
        "assistant": Origin.USER,
        "suggestion": Origin.BACKGROUND,
    }
    assert calls_by_run(ohmnicall_telemetry) == [(2, 1), (2, 1)]
    first, second = names_by_trace(ohmnicall_telemetry)
    assert first == second
    assert [span.name for span in ohmnicall_telemetry.span_list() if ERROR_TYPE in span.attributes] == []
    assert ohmnicall_telemetry.check_all_closed()


async def test_a_run_marked_interrupted_from_another_request_is_interrupted(ohmnicall_telemetry):
    """The Stop button's request is in no run: the spans the SDK has in progress tell which run it cut short."""
    at_work = asyncio.Event()
    results: list[RunResultStreaming] = []

    @function_tool
    async def wait_forever() -> str:
        """A tool at work when the user stops the answer."""
        at_work.set()
        await asyncio.Event().wait()
        return "ok"

    async def stream_answer() -> None:
        with telemetry.user_turn_context(USER, SESSION, 1), run():
            agent = Agent(name="assistant", tools=[wait_forever])
            config = run_config(FakeOpenAI(tool_call_message("wait_forever")))
            results.append(Runner.run_streamed(agent, QUESTION, run_config=config))
            async for _ in results[0].stream_events():
                pass

    answering = asyncio.create_task(stream_answer())
    await at_work.wait()
    results[0].cancel()
    mark_interrupted(results[0])
    await answering
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_a_run_marked_interrupted_once_its_stream_is_read_is_interrupted(ohmnicall_telemetry):
    """The SDK's trace has ended: the run() the application is in is the one it cut short."""
    with telemetry.user_turn_context(USER, SESSION, 1), run():
        config = run_config(FakeOpenAI(answer_message("sunny")))
        result = Runner.run_streamed(Agent(name="assistant"), QUESTION, run_config=config)
        async for _ in result.stream_events():
            pass
        mark_interrupted(result)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED
