#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Answers the application cannot use: the OpenAI client's errors that only parse() raises, for an answer cut short,
whose type the run's summary carries; and the answers the client hands back without raising, though failed or cut
short with nothing in them, which end their llm_call span in error as the OpenAI Agents SDK does."""

import json
from collections.abc import Callable

import pytest
from httpx2 import AsyncClient, Client, MockTransport, Request, Response
from openai import AsyncOpenAI, ContentFilterFinishReasonError, LengthFinishReasonError, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

import ohmnicall as telemetry
from ohmnicall._core.conventions import ERROR_TYPE, RUN_STATUS, ErrorType, RunStatus, SpanName
from ohmnicall.openai import instrument_client, run
from tests.fake_openai import SSE

MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "The weather in Lyon?"}]
FAILED = {"status": "failed", "error": {"code": "server_error", "message": "The model failed."}}
INCOMPLETE = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}


class Forecast(BaseModel):
    city: str
    temperature: float


def cut_short(finish_reason: str):
    """A server whose answer stops for that reason, before the structured output is complete."""

    def answer(request: Request) -> Response:
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": '{"city": "Ly'},
            "finish_reason": finish_reason,
        }
        return Response(
            200,
            json={"id": "c", "object": "chat.completion", "created": 1, "model": "gpt-test", "choices": [choice]},
        )

    return answer


@pytest.mark.parametrize(
    ("finish_reason", "error", "error_type"),
    [
        ("content_filter", ContentFilterFinishReasonError, ErrorType.CONTENT_FILTERED),
        ("length", LengthFinishReasonError, ErrorType.MODEL_BEHAVIOR),
    ],
)
async def test_an_answer_cut_short_gives_the_run_its_type(ohmnicall_telemetry, finish_reason, error, error_type):
    http = AsyncClient(transport=MockTransport(cut_short(finish_reason)))
    client = instrument_client(AsyncOpenAI(api_key="fake", base_url="http://fake/v1", max_retries=0, http_client=http))
    with pytest.raises(error), telemetry.user_turn_context("alice", "session-1", 1), run("chat"):
        await client.chat.completions.parse(model="gpt-test", messages=MESSAGES, response_format=Forecast)
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes[ERROR_TYPE]) == (RunStatus.ERROR, error_type)


def events(*streamed: dict) -> Response:
    """A streamed answer: these events, in order."""
    text = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in streamed)
    return Response(200, text=text, headers=SSE)


def responses_ending(ending: dict) -> Callable[[Request], Response]:
    """A Responses server whose answer ends so (failed, incomplete), streamed or not, with nothing in it."""

    def answer(request: Request) -> Response:
        response = {
            "id": "r",
            "object": "response",
            "created_at": 1,
            "model": "gpt-test",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            **ending,
        }
        if not json.loads(request.content).get("stream"):
            return Response(200, json=response)
        return events({"type": f"response.{ending['status']}", "sequence_number": 0, "response": response})

    return answer


def chat_cut_short_empty(request: Request) -> Response:
    """A Chat Completions server whose answer stops at the token limit before any text, streamed or not."""
    completion = {"id": "c", "created": 1, "model": "gpt-test"}
    if not json.loads(request.content).get("stream"):
        choice = {"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "length"}
        return Response(200, json={**completion, "object": "chat.completion", "choices": [choice]})
    choice = {"index": 0, "delta": {"role": "assistant"}, "finish_reason": "length"}
    chunk = {**completion, "object": "chat.completion.chunk", "choices": [choice]}
    return Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", headers=SSE)


def client_of(server: Callable[[Request], Response]) -> OpenAI:
    http = Client(transport=MockTransport(server))
    return instrument_client(OpenAI(api_key="fake", base_url="http://fake/v1", max_retries=0, http_client=http))


def model_call(spans):
    (llm,) = [span for span in spans if span.name == SpanName.LLM_CALL]
    return llm


def assert_unusable(llm) -> None:
    assert llm.status.status_code == StatusCode.ERROR
    assert llm.attributes[ERROR_TYPE] == ErrorType.MODEL_BEHAVIOR


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", [FAILED, INCOMPLETE], ids=["failed", "incomplete"])
def test_a_responses_answer_failed_or_incomplete_is_an_error(ohmnicall_telemetry, ending, stream):
    client = client_of(responses_ending(ending))
    with run("chat"):
        answer = client.responses.create(model="gpt-test", input="The weather in Lyon?", stream=stream)
        if stream:
            list(answer)
    assert_unusable(model_call(ohmnicall_telemetry.span_list()))


@pytest.mark.parametrize("event_type", ["error", "response.error"])
def test_a_responses_stream_ending_on_an_error_event_is_an_error(ohmnicall_telemetry, event_type):
    error = {"type": event_type, "sequence_number": 0, "code": "server_error", "message": "The model failed."}
    client = client_of(lambda request: events(error))
    with run("chat"):
        list(client.responses.create(model="gpt-test", input="The weather in Lyon?", stream=True))
    assert_unusable(model_call(ohmnicall_telemetry.span_list()))


@pytest.mark.parametrize("stream", [False, True])
def test_a_chat_answer_cut_short_before_any_text_is_an_error(ohmnicall_telemetry, stream):
    client = client_of(chat_cut_short_empty)
    with run("chat"):
        answer = client.chat.completions.create(model="gpt-test", messages=MESSAGES, stream=stream)
        if stream:
            list(answer)
    assert_unusable(model_call(ohmnicall_telemetry.span_list()))


def test_a_chat_answer_cut_short_with_text_is_a_success(ohmnicall_telemetry):
    client = client_of(cut_short("length"))
    with run("chat"):
        client.chat.completions.create(model="gpt-test", messages=MESSAGES)
    llm = model_call(ohmnicall_telemetry.span_list())
    assert llm.status.status_code == StatusCode.UNSET
    assert ERROR_TYPE not in llm.attributes
