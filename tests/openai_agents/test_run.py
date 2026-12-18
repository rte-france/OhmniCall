#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""One agent run through the package, on the in-memory OpenAI server: spans, events and the request's shape."""

from collections.abc import AsyncGenerator, AsyncIterator
from typing import override

import pytest
from agents import (
    Agent,
    Model,
    ModelProvider,
    ModelResponse,
    ModelSettings,
    ModelTracing,
    MultiProvider,
    OpenAIProvider,
    RunConfig,
    Runner,
    Usage,
    function_tool,
)
from agents.items import TResponseStreamEvent
from agents.models import get_default_model
from agents.tracing import custom_span, generation_span
from httpx2 import AsyncClient, MockTransport, Request, Response
from openai import AsyncOpenAI, InternalServerError
from openai.types.responses import ResponseOutputMessage, ResponseOutputText, ResponseTextDeltaEvent

import ohmnicall as telemetry
from ohmnicall import openai_agents
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    GEN_AI_REQUEST_MODEL,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_GROWTH,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_PREFIX_CHANGED,
    LLM_REQUEST_TOOLS_SIZE,
    REQUEST_LANGUAGE,
    RUN_STATUS,
    RUN_TOOL_CALLS,
    SESSION_ID,
    TOOL_ARGS_HASH,
    TOOL_QUALIFIED_NAME,
    USER_ID,
    ErrorType,
    EventName,
    PrefixChange,
    SpanName,
)
from ohmnicall.openai_agents import instrument_model, instrument_model_provider, processor, with_usage
from tests.conftest import package_recorder, run_root
from tests.fake_openai import FakeOpenAI, answer_message, async_client, tool_call_message
from tests.openai_agents.served import MODEL, run_config

USER, SESSION = "alice", "session-1"  # raw, as the application reports them


@function_tool
@telemetry.traced_tool
def get_weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"


@function_tool
def run_command(command: str) -> str:
    """Run a command; its failure goes back to the model, as the SDK's sandbox reports a command's exit code."""
    with custom_span("sandbox.exec") as span:
        span.set_error({"message": "Sandbox operation returned an unsuccessful result.", "data": {"exit_code": 1}})
    return "exit code 1"


@function_tool
def start_watch(command: str) -> str:
    """Start watching a command; its span is never ended, as a mistake in an application's code leaves one."""
    custom_span("sandbox.watch").start()
    return "watching"


@function_tool
def stop_application() -> str:
    """The application stops while one of its spans is open."""
    custom_span("sandbox.watch").start()
    package_recorder().shutdown()
    return "stopped"


@function_tool
def mark_step_done(step: int) -> str:
    """Mark a step of the plan done."""
    telemetry.step_done(step)
    return "ok"


async def run(answers, message: str = "What is the weather in Lyon?", tools=(get_weather,)):
    """One message; the server gives these answers in order."""
    agent = Agent(name="assistant", instructions="Answer briefly.", tools=list(tools))
    telemetry.user_turn_context(USER, SESSION, 1)
    with openai_agents.run():
        return await Runner.run(agent, message, run_config=run_config(FakeOpenAI(*answers)))


def by_name(spans, name):
    return [s for s in spans if s.name == name]


def server_error(request: Request) -> Response:
    return Response(500, json={"error": {"message": "down"}})


class OwnModel(Model):
    """A model class of the application's own, not an OpenAI one: it keeps the settings of each call and answers.
    Like every model of the SDK, it opens its generation span."""

    def __init__(self) -> None:
        self.settings: list = []

    @override
    async def get_response(self, system_instructions, input, model_settings, *args, **kwargs):
        self.settings.append(model_settings)
        with generation_span(model=MODEL):
            text = ResponseOutputText(type="output_text", text="It is sunny.", annotations=[])
            message = ResponseOutputMessage(
                id="m", role="assistant", status="completed", type="message", content=[text]
            )
            return ModelResponse(output=[message], usage=Usage(), response_id=None)

    @override
    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


EVENTS: list[TResponseStreamEvent] = [
    ResponseTextDeltaEvent(
        type="response.output_text.delta",
        delta=text,
        content_index=0,
        item_id="m",
        logprobs=[],
        output_index=0,
        sequence_number=sequence_number,
    )
    for sequence_number, text in enumerate(("It is ", "sunny."))
]


class StreamingModel(Model):
    """A model whose stream tells when it is closed: its HTTP response, for a real model."""

    def __init__(self) -> None:
        self.closed = False

    @override
    async def get_response(self, *args, **kwargs):
        raise NotImplementedError

    @override
    async def stream_response(self, *args, **kwargs) -> AsyncIterator[TResponseStreamEvent]:
        try:
            for event in EVENTS:
                yield event
        finally:
            self.closed = True


class EventIterator(AsyncIterator[TResponseStreamEvent]):
    """A stream without aclose(), which the SDK's Model interface does not ask for."""

    def __init__(self) -> None:
        self._events = iter(EVENTS)

    @override
    async def __anext__(self) -> TResponseStreamEvent:
        try:
            return next(self._events)
        except StopIteration:
            raise StopAsyncIteration from None


class IteratorModel(StreamingModel):
    """A model whose stream is a plain iterator."""

    @override
    def stream_response(self, *args, **kwargs):
        return EventIterator()


def streamed_call(model: Model) -> AsyncIterator[TResponseStreamEvent]:
    """A streamed call of the model, instrumented, as the SDK makes it."""
    return instrument_model(model).stream_response(
        None,
        "Hello",
        ModelSettings(),
        [],
        None,
        [],
        ModelTracing.DISABLED,
        previous_response_id=None,
        conversation_id=None,
        prompt=None,
    )


@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_a_stream_without_aclose_is_read_to_its_end():
    assert [event async for event in streamed_call(IteratorModel())] == EVENTS


async def test_a_stream_closed_early_closes_the_models_stream_at_once(ohmnicall_telemetry):
    # The SDK closes the model's stream when it leaves it (aclosing), rather than leave it to garbage collection.
    model = StreamingModel()
    stream = streamed_call(model)
    assert isinstance(stream, AsyncGenerator)  # what the SDK closes
    async for _ in stream:
        break
    await stream.aclose()
    assert model.closed


class OwnModelProvider(ModelProvider):
    def __init__(self, model: Model) -> None:
        self.model = model

    @override
    def get_model(self, model_name: str | None) -> Model:
        return self.model


class DelegatingModel(Model):
    """A model class of the application's own around another model: it does not tell its model's name."""

    def __init__(self, model: Model) -> None:
        self._model = model

    @override
    async def get_response(self, *args, **kwargs):
        return await self._model.get_response(*args, **kwargs)

    @override
    def stream_response(self, *args, **kwargs):
        return self._model.stream_response(*args, **kwargs)


class OwnProvider(ModelProvider):
    """A provider of the application's own: its default model is its own choice."""

    def __init__(self, provider: ModelProvider) -> None:
        self._provider = provider

    @override
    def get_model(self, model_name: str | None) -> Model:
        return self._provider.get_model(model_name)


def failing_client(failure=server_error) -> AsyncOpenAI:
    http = AsyncClient(transport=MockTransport(failure))
    return AsyncOpenAI(api_key="fake", base_url="http://fake/v1", max_retries=0, http_client=http)


async def failing_responses_call(agent_model: str | None, own_provider: bool = False, client=None):
    """A Responses call that fails before any response: the SDK's span names no model."""
    client = client or failing_client()
    sdk_provider = OpenAIProvider(openai_client=client, use_responses=True)
    provider = instrument_model_provider(OwnProvider(sdk_provider) if own_provider else sdk_provider)
    agent = Agent(name="assistant", instructions="Answer briefly.", model=agent_model)
    telemetry.user_turn_context(USER, SESSION, 1)
    with pytest.raises(InternalServerError):
        with openai_agents.run():
            await Runner.run(agent, "Hello", run_config=RunConfig(model_provider=provider))


async def test_a_failed_call_keeps_the_model_requested(ohmnicall_telemetry):
    await failing_responses_call("gpt-test")
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"


async def test_a_failed_call_of_an_own_model_class_keeps_the_model_requested(ohmnicall_telemetry):
    sdk_model = OpenAIProvider(openai_client=failing_client(), use_responses=True).get_model("gpt-test")
    provider = instrument_model_provider(OwnModelProvider(DelegatingModel(sdk_model)))
    telemetry.user_turn_context(USER, SESSION, 1)
    with pytest.raises(InternalServerError), openai_agents.run():
        await Runner.run(
            Agent(name="assistant", model="gpt-test"), "Hello", run_config=RunConfig(model_provider=provider)
        )
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"


async def test_the_name_the_sdk_gives_its_call_wins_over_the_one_requested(ohmnicall_telemetry):
    """An own model class does not tell its model's name: the SDK's Chat Completions span does."""
    sdk_model = OpenAIProvider(openai_client=async_client(FakeOpenAI()), use_responses=False).get_model("gpt-test")
    provider = instrument_model_provider(OwnModelProvider(DelegatingModel(sdk_model)))
    telemetry.user_turn_context(USER, SESSION, 1)
    with openai_agents.run():
        await Runner.run(Agent(name="assistant", model="fast"), "Hello", run_config=RunConfig(model_provider=provider))
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"


async def test_an_agent_without_a_model_requests_the_sdk_default(ohmnicall_telemetry):
    await failing_responses_call(None)
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == get_default_model()


async def test_the_default_of_an_own_provider_is_read_on_its_model(ohmnicall_telemetry):
    await failing_responses_call(None, own_provider=True)
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == get_default_model()


async def test_a_name_neither_requested_nor_told_by_the_model_is_left_out(ohmnicall_telemetry):
    sdk_model = OpenAIProvider(openai_client=failing_client(), use_responses=True).get_model("gpt-test")
    model = instrument_model(DelegatingModel(sdk_model))
    telemetry.user_turn_context(USER, SESSION, 1)
    with pytest.raises(InternalServerError), openai_agents.run():
        await Runner.run(Agent(name="assistant", model=model), "Hello")
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert GEN_AI_REQUEST_MODEL not in llm.attributes


@pytest.mark.parametrize("use_responses", [False, True])
async def test_the_model_recorded_is_the_one_sent_whatever_name_the_application_requested(
    ohmnicall_telemetry, use_responses
):
    """The application's provider gives one model object for its own names; the SDK's takes the name's prefix off."""
    server = FakeOpenAI()
    client = async_client(server)
    shared = OpenAIProvider(openai_client=client, use_responses=use_responses).get_model("gpt-test")
    own_names = instrument_model_provider(OwnModelProvider(shared))
    prefixed = instrument_model_provider(MultiProvider(openai_client=client, openai_use_responses=use_responses))
    telemetry.user_turn_context(USER, SESSION, 1)
    with openai_agents.run():
        for requested, provider in (("fast", own_names), ("smart", own_names), ("openai/gpt-test", prefixed)):
            await Runner.run(
                Agent(name="assistant", model=requested), "Hello", run_config=RunConfig(model_provider=provider)
            )
    calls = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert [llm.attributes[GEN_AI_REQUEST_MODEL] for llm in calls] == ["gpt-test"] * 3
    assert [server.body(index)["model"] for index in range(3)] == ["gpt-test"] * 3


async def test_a_model_object_on_the_agent_gives_its_name(ohmnicall_telemetry):
    model = OpenAIProvider(openai_client=async_client(FakeOpenAI()), use_responses=True).get_model("gpt-test")
    telemetry.user_turn_context(USER, SESSION, 1)
    with openai_agents.run():
        await Runner.run(Agent(name="assistant", model=instrument_model(model)), "Hello")
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"


async def test_a_failed_sdk_operation_the_model_gets_back_leaves_the_run_ok(ohmnicall_telemetry):
    """A span of the SDK's own (custom.*) ends in error while the run goes on: the span keeps its error, the run
    stays ok."""
    await run(
        [tool_call_message("run_command", command="ls"), answer_message("The command failed.")],
        tools=(run_command,),
    )
    spans = ohmnicall_telemetry.span_list()
    (operation,) = by_name(spans, "custom.sandbox.exec")
    assert not operation.status.is_ok
    for span in by_name(spans, SpanName.AGENT_RUN) + by_name(spans, SpanName.AGENT):  # the run's root and the SDK's run
        assert span.status.is_ok and ERROR_TYPE not in span.attributes
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == "ok"


async def test_a_span_left_open_is_ended_abandoned_with_its_trace(ohmnicall_telemetry):
    """An openai-agents span its code never ends is ended in error when its SDK trace ends, as OpenTelemetry's
    openai-agents instrumentation does; the run, already summed up, stays ok."""
    await run(
        [tool_call_message("start_watch", command="tail"), answer_message("Watching.")],
        tools=(start_watch,),
    )
    (watch,) = by_name(ohmnicall_telemetry.span_list(), "custom.sandbox.watch")
    assert watch.attributes[ERROR_TYPE] == ErrorType.ABANDONED
    assert watch.status.description == "trace ended before span completion"
    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_STATUS] == "ok"
    assert not ohmnicall_telemetry.check_all_closed()  # an abandoned span is a mistake the tests see


async def test_the_spans_open_when_the_application_stops_are_ended_abandoned(ohmnicall_telemetry):
    await run(
        [tool_call_message("stop_application"), answer_message("Stopped.")],
        tools=(stop_application,),
    )
    (watch,) = by_name(ohmnicall_telemetry.span_list(), "custom.sandbox.watch")
    assert watch.attributes[ERROR_TYPE] == ErrorType.ABANDONED
    assert watch.status.description == "application shutdown"


async def test_a_run_with_a_tool_call(ohmnicall_telemetry):
    result = await run([tool_call_message("get_weather", city="Lyon"), answer_message("It is sunny.")])
    assert result.final_output == "It is sunny."
    spans = ohmnicall_telemetry.span_list()

    root = run_root(spans)
    assert root.parent is None and root.attributes[RUN_STATUS] == "ok"
    for span in spans:  # correlation on every span, pseudonymized at the source
        assert span.attributes[USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
        assert span.attributes[SESSION_ID] == ohmnicall_telemetry.session_pseudonym(SESSION)

    (tool,) = by_name(spans, SpanName.TOOL_CALL)
    assert tool.attributes[TOOL_QUALIFIED_NAME] == "tool.get_weather"
    assert len(tool.attributes[TOOL_ARGS_HASH]) == 16

    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_TOOL_CALLS] == 1
    assert summary.attributes[REQUEST_LANGUAGE] == "en"
    records = [item.log_record for item in ohmnicall_telemetry.logs.get_finished_logs()]
    assert {r.event_name for r in records} >= {
        EventName.AGENT_RUN_SUMMARY,
        EventName.TOOL_CALL_SUMMARY,
        EventName.LLM_CALL_SUMMARY,
    }
    assert not any("event.name" in (r.attributes or {}) for r in records)  # the name in the field only


async def test_each_model_call_carries_the_request_shape(ohmnicall_telemetry):
    await run([tool_call_message("get_weather", city="Lyon"), answer_message("It is sunny.")])
    first, second = [r.attributes for r in ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)]
    assert first[LLM_REQUEST_INSTRUCTIONS_SIZE] == len("Answer briefly.")
    assert first[LLM_REQUEST_TOOLS_SIZE] > 0
    # The second call also sends the tool call and its result: the messages grow.
    assert LLM_REQUEST_MESSAGES_GROWTH not in first
    assert (
        second[LLM_REQUEST_MESSAGES_GROWTH]
        == (second[LLM_REQUEST_MESSAGES_SIZE] - first[LLM_REQUEST_MESSAGES_SIZE])
        > 0
    )
    assert second[LLM_REQUEST_PREFIX_CHANGED] == PrefixChange.UNCHANGED


async def test_a_model_class_of_the_application_gets_the_proxy_headers(ohmnicall_telemetry):
    # A model class of the application's own (here not an OpenAI one), handed over by its provider.
    model = OwnModel()
    agent = Agent(name="assistant", instructions="Answer briefly.")
    config = RunConfig(model_provider=instrument_model_provider(OwnModelProvider(model)), model_settings=with_usage())
    telemetry.user_turn_context(USER, SESSION, 1)
    with openai_agents.run():
        await Runner.run(agent, "What is the weather in Lyon?", run_config=config)
    (settings,) = model.settings
    assert settings.extra_headers["x-litellm-end-user-id"] == ohmnicall_telemetry.user_pseudonym(USER)
    assert settings.extra_headers["x-litellm-session-id"] == ohmnicall_telemetry.session_pseudonym(SESSION)
    assert settings.extra_headers["x-litellm-agent-id"] == "assistant"
    (summary,) = ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)
    assert summary.attributes[LLM_REQUEST_INSTRUCTIONS_SIZE] == len("Answer briefly.")


async def test_a_plan_and_its_steps(ohmnicall_telemetry):
    @function_tool
    def make_plan() -> str:
        """Plan the study."""
        telemetry.plan(["load the network", "compute"], "assistant")
        return "planned"

    await run(
        [
            tool_call_message("make_plan"),
            tool_call_message("mark_step_done", step=1),
            tool_call_message("mark_step_done", step=2),
            answer_message("Study done."),
        ],
        tools=(make_plan, mark_step_done),
    )
    root = run_root(ohmnicall_telemetry.span_list())
    (plan,) = root.attributes["plan.plans"]
    assert plan["steps"] == 2
    assert [m["step"] for m in root.attributes["plan.marks"]] == [1, 2]


class UnknownFailure(Exception):
    """An exception no table of error classes knows."""


def unknown_failure(request: Request) -> Response:
    raise UnknownFailure


FAILURES = {
    # failure: (the transport's, the exception the application gets, the model call's error type, the agent's and run's)
    "unavailable": (server_error, InternalServerError, ErrorType.UNAVAILABLE, ErrorType.UNAVAILABLE),
    "unknown exception": (unknown_failure, UnknownFailure, ErrorType.MODEL, ErrorType.OTHER),
}


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "run_streamed"])
@pytest.mark.parametrize("use_responses", [False, True], ids=["chat completions", "responses"])
@pytest.mark.parametrize("failure", FAILURES)
async def test_a_failed_call_has_its_error_type_everywhere(ohmnicall_telemetry, failure, use_responses, streamed):
    """The SDK ends the model call's span while the client's exception leaves it, and keeps no text of it without
    sensitive data: each span takes the type of the exception leaving it."""
    transport, raised, call_error_type, run_error_type = FAILURES[failure]
    client = failing_client(transport)
    provider = instrument_model_provider(OpenAIProvider(openai_client=client, use_responses=use_responses))
    agent = Agent(name="assistant", instructions="Answer briefly.", model="gpt-test")
    config = RunConfig(model_provider=provider, trace_include_sensitive_data=False)
    telemetry.user_turn_context(USER, SESSION, 1)
    with pytest.raises(raised):
        with openai_agents.run():
            if streamed:
                async for _ in Runner.run_streamed(agent, "Hello", run_config=config).stream_events():
                    pass
            else:
                await Runner.run(agent, "Hello", run_config=config)
    spans = ohmnicall_telemetry.span_list()
    failed = {span.name: (span.attributes or {}).get(ERROR_TYPE) for span in spans if not span.status.is_ok}
    assert failed == {
        SpanName.LLM_CALL: call_error_type,
        SpanName.AGENT: run_error_type,
        SpanName.AGENT_RUN: run_error_type,
    }


async def test_a_telemetry_failure_on_a_failed_call_never_replaces_the_applications_exception(
    ohmnicall_telemetry, otlp_logs, monkeypatch
):
    def broken(error: BaseException, fallback: ErrorType) -> ErrorType:
        raise RuntimeError("telemetry bug")

    monkeypatch.setattr(processor, "classify", broken)
    await failing_responses_call("gpt-test")  # raises the client's InternalServerError
    assert any("telemetry failure" in str(record.body) for record in otlp_logs())
    assert ohmnicall_telemetry.check_all_closed()  # each span still ended, described as far as it could be
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert not llm.status.is_ok  # the failed call is still a failure
