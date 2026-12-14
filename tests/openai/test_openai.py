#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The OpenAI SDK adapter (instrument_client), against an in-memory OpenAI server: Chat Completions and
Responses, sync and async, streamed or not, in a run or alone, behind a proxy or not."""

import contextvars
import gc
import json
import logging

import pytest
from httpx2 import AsyncClient, Client, MockTransport
from openai import AsyncOpenAI, AsyncStream, InternalServerError, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam
from pydantic import ValidationError

import ohmnicall as telemetry
from ohmnicall.core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_SYSTEM_INSTRUCTIONS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_TOOLS_SIZE,
    PROXY_AGENT_HEADER,
    PROXY_SESSION_HEADER,
    PROXY_TAGS_HEADER,
    PROXY_USER_HEADER,
    RUN_LLM_CALLS,
    USER_ID,
    EventName,
    SpanName,
)
from ohmnicall.openai import instrument_client, run
from tests.conftest import package_recorder, run_root
from tests.fake_openai import ANSWER, FakeOpenAI

USER, SESSION = "alice", "session-1"
MESSAGES: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "You are a meteorologist."},
    {"role": "user", "content": "Weather?"},
]
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture
def server() -> FakeOpenAI:
    return FakeOpenAI()


@pytest.fixture
def client(server) -> OpenAI:
    http = Client(transport=MockTransport(server))
    return instrument_client(OpenAI(api_key="fake", base_url="http://fake/v1", max_retries=0, http_client=http))


@pytest.fixture
def async_client(server) -> AsyncOpenAI:
    http = AsyncClient(transport=MockTransport(server))
    return instrument_client(AsyncOpenAI(api_key="fake", base_url="http://fake/v1", max_retries=0, http_client=http))


def by_name(spans, name):
    return [s for s in spans if s.name == name]


def assert_tokens(span) -> None:
    assert span.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"
    assert span.attributes[GEN_AI_USAGE_INPUT_TOKENS] == 120
    assert span.attributes[GEN_AI_USAGE_OUTPUT_TOKENS] == 15
    assert span.attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 100
    assert span.attributes[GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] == 3


def test_a_chat_call_in_a_run(ohmnicall_telemetry, client):
    with telemetry.user_turn_context(USER, SESSION, 1), run("chat"):
        completion = client.chat.completions.create(model="gpt-test", messages=MESSAGES, tools=TOOLS)
    assert isinstance(completion, ChatCompletion)
    spans = ohmnicall_telemetry.span_list()

    root = run_root(spans)
    (llm,) = by_name(spans, SpanName.LLM_CALL)
    assert llm.parent.span_id == root.context.span_id
    assert llm.attributes[USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
    assert_tokens(llm)
    for size in (LLM_REQUEST_INSTRUCTIONS_SIZE, LLM_REQUEST_TOOLS_SIZE, LLM_REQUEST_MESSAGES_SIZE):
        assert llm.attributes[size] > 0
    assert GEN_AI_INPUT_MESSAGES not in llm.attributes  # content off

    (summary,) = ohmnicall_telemetry.summaries()
    assert summary.attributes[RUN_LLM_CALLS] == 1
    assert summary.attributes[GEN_AI_USAGE_INPUT_TOKENS] == 120
    (event,) = ohmnicall_telemetry.summaries(EventName.LLM_CALL_SUMMARY)
    assert event.attributes[GEN_AI_AGENT_NAME] == "chat"


async def test_a_streamed_responses_call(ohmnicall_telemetry, async_client):
    with run("chat"):
        stream = await async_client.responses.create(
            model="gpt-test", instructions="You are a meteorologist.", input="Weather?", stream=True
        )
        assert isinstance(stream, AsyncStream)  # the SDK's stream, for the application
        types = [event.type async for event in stream]
    assert types[0] == "response.created" and types[-1] == "response.completed"
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert_tokens(llm)
    assert llm.attributes[LLM_REQUEST_INSTRUCTIONS_SIZE] == len("You are a meteorologist.")


async def test_an_async_call_not_streamed(ohmnicall_telemetry, async_client):
    # AsyncOpenAI's chat create() is a plain function returning a coroutine: still measured once awaited.
    with run("chat"):
        await async_client.chat.completions.create(model="gpt-test", messages=MESSAGES)
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert_tokens(llm)


def test_the_stream_helpers_and_parse(ohmnicall_telemetry, client):
    with run("chat"):
        with client.chat.completions.stream(
            model="gpt-test", messages=MESSAGES, stream_options={"include_usage": True}
        ) as stream:
            for _ in stream:
                pass
        with client.responses.stream(model="gpt-test", input="Weather?") as stream:
            for _ in stream:
                pass
        client.chat.completions.parse(model="gpt-test", messages=MESSAGES)
        client.responses.parse(model="gpt-test", input="Weather?")
    calls = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert len(calls) == 4
    for llm in calls:
        assert_tokens(llm)


def test_a_stream_left_before_its_end(ohmnicall_telemetry, client):
    with run("chat"):
        with client.chat.completions.stream(model="gpt-test", messages=MESSAGES) as stream:
            next(iter(stream))
        del stream
        gc.collect()
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[GEN_AI_REQUEST_MODEL] == "gpt-test"


def test_a_call_outside_any_run_is_not_recorded_and_a_telemetry_issue(ohmnicall_telemetry, client, caplog):
    with caplog.at_level(logging.WARNING):
        answer = client.responses.create(model="gpt-test", input="Weather?")
    assert answer.output_text  # the call itself goes on
    assert "a model call outside run(name), not recorded" in caplog.text
    assert ohmnicall_telemetry.span_list() == []


def test_the_proxy_context_in_the_headers(ohmnicall_telemetry, client, server):
    with telemetry.user_turn_context(USER, SESSION, 1), run("chat"):
        client.chat.completions.create(
            model="gpt-test", messages=MESSAGES, metadata={"app": "kept"}, extra_headers={"x-app": "kept"}
        )
    headers = server.requests[-1].headers
    assert headers[PROXY_USER_HEADER] == ohmnicall_telemetry.user_pseudonym(USER)
    assert headers[PROXY_SESSION_HEADER] == ohmnicall_telemetry.session_pseudonym(SESSION)
    assert headers[PROXY_AGENT_HEADER] == "chat"
    assert headers[PROXY_TAGS_HEADER] == "origin:user"
    assert headers["x-app"] == "kept"
    assert server.body()["metadata"] == {"app": "kept"}  # the body is the application's, untouched


@pytest.mark.usefixtures("ohmnicall_telemetry")
def test_the_proxy_context_without_a_message(client, server):
    # A fresh context: no message reported (another test may have left one in this thread).
    def call_in_run() -> None:
        with run("chat"):
            client.chat.completions.create(model="gpt-test", messages=MESSAGES)

    contextvars.Context().run(call_in_run)
    headers = server.requests[-1].headers
    assert headers[PROXY_TAGS_HEADER] == "origin:user" and headers[PROXY_AGENT_HEADER] == "chat"
    assert PROXY_USER_HEADER not in headers
    assert "metadata" not in server.body()


def test_a_failed_call(ohmnicall_telemetry, client):
    with run("chat"), pytest.raises(InternalServerError):
        client.chat.completions.create(model="broken", messages=MESSAGES)
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert llm.attributes[ERROR_TYPE] == "unavailable"  # a 500: the OpenAI client's InternalServerError


def test_raw_responses_are_not_measured(ohmnicall_telemetry, client):
    raw = client.chat.completions.with_raw_response.create(model="gpt-test", messages=MESSAGES)
    assert raw.parse().usage.prompt_tokens == 120
    assert ohmnicall_telemetry.span_list() == []


def test_a_wrong_client_stops_the_start_even_without_setup():
    with pytest.raises(ValidationError):
        instrument_client("http://litellm:4000")  # pyright: ignore[reportArgumentType]


def test_one_client_instrumented_once(ohmnicall_telemetry, client, server):
    assert instrument_client(client) is client
    other = OpenAI(
        api_key="fake",
        base_url="http://fake/v1",
        http_client=Client(transport=MockTransport(server)),
    )
    with run("chat"):
        client.chat.completions.create(model="gpt-test", messages=MESSAGES)
        other.chat.completions.create(model="gpt-test", messages=MESSAGES)
    assert len(by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)) == 1


def test_content_when_content_is_on(ohmnicall_telemetry, client):
    recorder = package_recorder()
    recorder.sinks.capture_message_content = True
    try:
        with run("chat"):
            client.chat.completions.create(model="gpt-test", messages=MESSAGES)
    finally:
        recorder.sinks.capture_message_content = False
    (llm,) = by_name(ohmnicall_telemetry.span_list(), SpanName.LLM_CALL)
    assert json.loads(llm.attributes[GEN_AI_SYSTEM_INSTRUCTIONS])[0]["content"] == "You are a meteorologist."
    output = json.loads(llm.attributes[GEN_AI_OUTPUT_MESSAGES])
    assert output[0]["parts"][0]["content"] == ANSWER["content"]


def test_the_client_is_left_as_is_without_setup(ohmnicall_without_setup, server):
    client = OpenAI(api_key="fake", http_client=Client(transport=MockTransport(server)))
    create = client.chat.completions.create
    assert instrument_client(client) is client
    assert client.chat.completions.create == create
