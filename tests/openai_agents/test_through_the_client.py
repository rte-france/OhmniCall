#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""openai-agents through the OpenAI client and the in-memory server, run or streamed: a triage agent hands over to
an expert, which calls a tool and answers. The same telemetry in both modes, a cancelled stream, the headers and the
shape of each request sent, the model call as the current span, the messages' content when on and off; and a run
whose messages the SDK keeps to itself."""

import asyncio
import json
from collections import Counter
from collections.abc import Callable
from typing import override

import pytest
from agents import Agent, Runner, function_tool
from httpx2 import Request, Response
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import INVALID_SPAN, StatusCode, get_current_span

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_CALL_RESULT,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    LLM_REQUEST_INSTRUCTIONS_HASH,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_GROWTH,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_PREFIX_CHANGED,
    LLM_REQUEST_TOOLS_SIZE,
    PROXY_AGENT_HEADER,
    PROXY_TAGS_HEADER,
    REQUEST_INTENT,
    REQUEST_LANGUAGE,
    RUN_HANDOFFS,
    RUN_LLM_CALLS,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    TOOL_QUALIFIED_NAME,
    ErrorType,
    EventName,
    Origin,
    PrefixChange,
    RunStatus,
    SpanName,
)
from ohmnicall.openai_agents import mark_interrupted, run
from tests.conftest import package_recorder, run_root
from tests.fake_openai import FakeOpenAI, tool_call_message
from tests.openai_agents.served import MODEL, run_config

USER, SESSION = "alice", "session-1"
CITY = "Lyon"
QUESTION = f"What is the weather in {CITY}?"
CONTENT = (
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_CALL_RESULT,
)
SDK_CLEANUP_S = 1.0  # the time the SDK may take to end a cancelled run's spans in its own task
MODES = pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])


@function_tool
def get_weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"


def triage() -> Agent:
    expert = Agent(name="expert", instructions="Answer with your tools.", tools=[get_weather])
    return Agent(name="triage", instructions="Hand over to the expert.", handoffs=[expert])


def server() -> FakeOpenAI:
    """Hands over, calls the tool, then answers."""
    return FakeOpenAI(tool_call_message("transfer_to_expert"), tool_call_message("get_weather", city=CITY))


async def ask(
    fake: FakeOpenAI,
    streamed: bool = False,
    origin: Origin = Origin.USER,
    stop_after: int = 0,
    sensitive_data: bool = True,
):
    """One message; a stream the user stops after that many events (0: never), in the loop: no exception tells it, the
    application calls mark_interrupted, then reads the rest of the stream, as the SDK advises."""
    config = run_config(fake, sensitive_data)
    if origin is Origin.USER:
        telemetry.user_turn_context(USER, SESSION, 1)
    else:
        telemetry.background_turn_context(USER, SESSION)
    with run():
        if not streamed:
            return await Runner.run(triage(), QUESTION, run_config=config)
        result = Runner.run_streamed(triage(), QUESTION, run_config=config)
        seen = 0
        async for _ in result.stream_events():
            seen += 1
            if seen == stop_after:
                result.cancel()
                mark_interrupted(result)
                break
        if stop_after:
            async for _ in result.stream_events():
                pass
        return result


def by_name(spans, name):
    return [s for s in spans if s.name == name]


def shape(ohmnicall_telemetry):
    spans = ohmnicall_telemetry.span_list()
    tools = [s.attributes[TOOL_QUALIFIED_NAME] for s in by_name(spans, SpanName.TOOL_CALL)]
    (summary,) = ohmnicall_telemetry.summaries()
    counters = {key: summary.attributes[key] for key in (RUN_LLM_CALLS, RUN_TOOL_CALLS, RUN_HANDOFFS)}
    return Counter(s.name for s in spans), tools, counters


async def test_the_same_telemetry_run_or_streamed(ohmnicall_telemetry):
    result = await ask(server())
    run_shape = shape(ohmnicall_telemetry)
    ohmnicall_telemetry.clear()
    streamed = await ask(server(), streamed=True)
    assert streamed.final_output == result.final_output
    assert shape(ohmnicall_telemetry) == run_shape
    assert run_shape[1] == ["tool.get_weather"]
    assert run_shape[2] == {RUN_LLM_CALLS: 3, RUN_TOOL_CALLS: 1, RUN_HANDOFFS: 1}


async def test_a_stream_the_user_stops_is_interrupted(ohmnicall_telemetry):
    await ask(server(), streamed=True, stop_after=2)
    assert ohmnicall_telemetry.check_all_closed()  # every span ended, the run's state freed
    root = run_root(ohmnicall_telemetry.span_list())
    assert root.attributes[RUN_STATUS] == RunStatus.INTERRUPTED
    assert root.status.status_code is StatusCode.UNSET
    (summary,) = ohmnicall_telemetry.summaries()  # the exact counts still include the interrupted run
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_a_stream_the_user_stops_inside_run_is_interrupted(ohmnicall_telemetry):
    with run():
        await ask(server(), streamed=True, stop_after=2)
    assert ohmnicall_telemetry.check_all_closed()
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def until_all_closed(ohmnicall_telemetry) -> None:
    """Waits, within SDK_CLEANUP_S, for the SDK to end the spans of a cancelled run in its own task."""
    async with asyncio.timeout(SDK_CLEANUP_S):
        while not ohmnicall_telemetry.check_all_closed():
            await asyncio.sleep(0)


async def test_without_reading_the_rest_the_sdk_ends_the_spans_itself(ohmnicall_telemetry):
    telemetry.user_turn_context(USER, SESSION, 1)
    with run():
        result = Runner.run_streamed(triage(), QUESTION, run_config=run_config(server(), True))
        async for _ in result.stream_events():
            result.cancel()
            mark_interrupted(result)
            break
    await until_all_closed(ohmnicall_telemetry)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_a_model_call_the_user_stops_keeps_its_request(ohmnicall_telemetry):
    """The SDK ends the call after the run: its model and its sizes were known from its start, its tokens never are."""
    fake = server()
    telemetry.user_turn_context(USER, SESSION, 1)
    with run():
        result = Runner.run_streamed(triage(), QUESTION, run_config=run_config(fake, True))
        async for event in result.stream_events():
            if event.type == "raw_response_event":  # the model is answering
                result.cancel()
                mark_interrupted(result)
                break
    await until_all_closed(ohmnicall_telemetry)
    spans = ohmnicall_telemetry.span_list()
    (llm_call,) = by_name(spans, SpanName.LLM_CALL)
    assert llm_call.end_time >= run_root(spans).end_time
    assert llm_call.attributes[GEN_AI_REQUEST_MODEL] == MODEL
    (system,) = [message["content"] for message in fake.body()["messages"] if message["role"] == "system"]
    assert llm_call.attributes[LLM_REQUEST_INSTRUCTIONS_SIZE] == len(system)
    assert llm_call.attributes[LLM_REQUEST_TOOLS_SIZE] > 0
    assert llm_call.attributes[LLM_REQUEST_MESSAGES_SIZE] > 0
    assert GEN_AI_USAGE_INPUT_TOKENS not in llm_call.attributes
    assert GEN_AI_USAGE_OUTPUT_TOKENS not in llm_call.attributes


@pytest.mark.parametrize("reads_the_rest", [False, True])
async def test_a_tool_call_the_user_stops_is_cut_short_not_failed(ohmnicall_telemetry, reads_the_rest):
    """The SDK cancels the tool without waiting for it: its trace ends before the tool call's span."""
    at_work = asyncio.Event()

    @function_tool
    async def compute(city: str) -> str:
        """A long computation."""
        at_work.set()
        await asyncio.Event().wait()
        return "done"

    agent = Agent(name="expert", tools=[compute])
    telemetry.user_turn_context(USER, SESSION, 1)
    with run():
        fake = FakeOpenAI(tool_call_message("compute", city=CITY))
        result = Runner.run_streamed(agent, QUESTION, run_config=run_config(fake))
        await at_work.wait()
        result.cancel()
        mark_interrupted(result)
        if reads_the_rest:
            async for _ in result.stream_events():
                pass
    await until_all_closed(ohmnicall_telemetry)
    (tool_call,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    assert tool_call.status.status_code is StatusCode.UNSET
    assert tool_call.attributes[TOOL_QUALIFIED_NAME] == "tool.compute"
    assert ohmnicall_telemetry.deviations() == []
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def stream_in_run(stop: Callable[[], None]) -> None:
    """A streamed run in run(), as an application's generator reads it: `stop` is called at the first event; whatever
    exception leaves the loop cancels the run, then reaches run()."""
    telemetry.user_turn_context(USER, SESSION, 1)
    with run():
        result = Runner.run_streamed(triage(), QUESTION, run_config=run_config(server(), True))
        try:
            async for _ in result.stream_events():
                stop()
                await asyncio.sleep(0)
        except BaseException:
            result.cancel()
            raise


async def test_a_stream_whose_task_is_cancelled_inside_run_is_interrupted(ohmnicall_telemetry):
    """The user's Stop as an application receives it: the task reading the stream is cancelled."""

    def cancel_the_reader() -> None:
        reader = asyncio.current_task()
        assert reader is not None
        reader.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(stream_in_run(cancel_the_reader))
    await until_all_closed(ohmnicall_telemetry)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED


async def test_a_stream_past_its_time_limit_inside_run_is_a_timeout(ohmnicall_telemetry):
    def time_out() -> None:
        raise TimeoutError

    with pytest.raises(TimeoutError):
        await stream_in_run(time_out)
    await until_all_closed(ohmnicall_telemetry)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.ERROR
    assert summary.attributes[ERROR_TYPE] == ErrorType.TIMEOUT


@MODES
@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_each_request_names_the_agent_that_sends_it(streamed):
    fake = server()
    await ask(fake, streamed)
    assert [r.headers[PROXY_AGENT_HEADER] for r in fake.requests] == ["triage", "expert", "expert"]


@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_a_background_run_is_tagged_for_the_proxy():
    fake = FakeOpenAI()
    await ask(fake, origin=Origin.BACKGROUND)
    assert [r.headers[PROXY_TAGS_HEADER] for r in fake.requests] == ["origin:background"]


@MODES
async def test_each_model_call_measures_the_request_it_sends(ohmnicall_telemetry, streamed):
    fake = server()
    await ask(fake, streamed)
    events = [r.attributes for r in ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)]
    assert [e[GEN_AI_AGENT_NAME] for e in events] == ["triage", "expert", "expert"]
    for index, event in enumerate(events):
        (system,) = [m["content"] for m in fake.body(index)["messages"] if m["role"] == "system"]
        assert event[LLM_REQUEST_INSTRUCTIONS_SIZE] == len(system)
    assert LLM_REQUEST_MESSAGES_GROWTH not in events[0]
    assert events[0][LLM_REQUEST_INSTRUCTIONS_HASH] != events[1][LLM_REQUEST_INSTRUCTIONS_HASH]
    # Compared with the same agent's previous call: none on each agent's first call.
    assert [e.get(LLM_REQUEST_PREFIX_CHANGED) for e in events] == [None, None, PrefixChange.UNCHANGED]


@MODES
async def test_the_content_when_on(ohmnicall_telemetry, streamed):
    recorder = package_recorder()
    recorder.sinks.capture_message_content = True
    try:
        await ask(server(), streamed)
    finally:
        recorder.sinks.capture_message_content = False
    spans = ohmnicall_telemetry.span_list()
    llm_calls = by_name(spans, SpanName.LLM_CALL)
    first = json.loads(llm_calls[0].attributes[GEN_AI_INPUT_MESSAGES])
    assert first[-1] == {"role": "user", "parts": [{"type": "text", "content": QUESTION}]}
    assert json.loads(llm_calls[0].attributes[GEN_AI_SYSTEM_INSTRUCTIONS])[0]["type"] == "text"
    outputs = [json.loads(s.attributes[GEN_AI_OUTPUT_MESSAGES]) for s in llm_calls]
    assert {message["role"] for output in outputs for message in output} == {"assistant"}
    parts = [[part["type"] for message in output for part in message["parts"]] for output in outputs]
    assert parts == [["tool_call"], ["tool_call"], ["text"]]  # the handover, the tool, the answer
    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert json.loads(tool.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"city": CITY}
    assert GEN_AI_TOOL_CALL_RESULT in tool.attributes
    root = run_root(spans)  # the question and the answer, for the trace view
    assert json.loads(root.attributes[GEN_AI_INPUT_MESSAGES])[0]["parts"][0]["content"] == QUESTION
    assert json.loads(root.attributes[GEN_AI_OUTPUT_MESSAGES]) == outputs[-1]
    logs = " ".join(
        str(v) for r in ohmnicall_telemetry.logs.get_finished_logs() for v in r.log_record.attributes.values()
    )
    assert CITY not in logs  # never in the summaries


async def test_no_content_when_off(ohmnicall_telemetry):
    await ask(server())
    spans = ohmnicall_telemetry.span_list()
    assert not any(name in s.attributes for s in spans for name in CONTENT)
    assert CITY not in " ".join(str(v) for s in spans for v in s.attributes.values())


class SeeingServer(FakeOpenAI):
    """Keeps the name of the current span when each request reaches it."""

    def __init__(self, *answers: dict) -> None:
        super().__init__(*answers)
        self.current: list[str] = []

    @override
    def __call__(self, request: Request) -> Response:
        span = get_current_span()
        assert isinstance(span, ReadableSpan)
        self.current.append(span.name)
        return super().__call__(request)


@MODES
@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_the_model_call_is_the_current_span_while_it_runs(streamed):
    """The HTTP client span of a model call (hence the proxy's spans) hangs under llm_call."""
    fake = SeeingServer(tool_call_message("transfer_to_expert"), tool_call_message("get_weather", city=CITY))
    await ask(fake, streamed)
    assert fake.current == [SpanName.LLM_CALL] * 3
    assert get_current_span() is INVALID_SPAN  # detached afterwards


async def test_without_the_messages_the_run_goes_on_unlabelled(ohmnicall_telemetry):
    """The application keeps the messages from the SDK's tracing: no language nor intent, nothing breaks."""
    await ask(server(), sensitive_data=False)
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.OK
    assert REQUEST_LANGUAGE not in summary.attributes and REQUEST_INTENT not in summary.attributes


class StoppingServer(FakeOpenAI):
    """Cancels the task running the message when the first request reaches it: the user's Stop during a model call."""

    def __init__(self, *answers: dict) -> None:
        super().__init__(*answers)
        self.runner: asyncio.Task | None = None

    @override
    def __call__(self, request: Request) -> Response:
        assert self.runner is not None
        self.runner.cancel()
        return super().__call__(request)


async def test_a_run_whose_task_is_cancelled(ohmnicall_telemetry):
    """Without streaming, the user's Stop cancels the task awaiting Runner.run: nothing to drain, the SDK ends its
    spans; run() marks the run interrupted."""
    fake = StoppingServer()

    async def ask_in_run() -> None:
        with run():
            await ask(fake)

    fake.runner = asyncio.create_task(ask_in_run())
    with pytest.raises(asyncio.CancelledError):
        await fake.runner
    assert ohmnicall_telemetry.check_all_closed()
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == RunStatus.INTERRUPTED
