#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A run's error, whatever the SDK: only an exception leaving the run fails it, and its error.type comes from the
application's table (conftest), then the package's classification, else _OTHER. An error the application catches
inside the run() around it leaves the run as it is."""

import asyncio
import contextlib
from typing import override

import openai
import pytest
from httpx2 import ConnectError, ReadTimeout, Request, Response, TransportError
from pydantic_ai.exceptions import AgentRunError

import ohmnicall as telemetry
from ohmnicall.core.conventions import ERROR_TYPE, RUN_STATUS, ErrorType, RunStatus, SpanName
from tests.application_errors import GridDown, Unavailable
from tests.cross_sdk.scenarios import APPLICATION_RUNS, RUNNERS
from tests.fake_openai import FakeOpenAI

SLOW_ANSWER_S = 5.0  # the model's answer, much later than the limit
TIME_LIMIT_S = 0.05
# LiteLLM's proxy's errors (ProxyException.to_dict): the HTTP status as the code, LiteLLM's exception named in the
# message only.
LITELLM_CONTEXT_WINDOW = {
    "message": "litellm.ContextWindowExceededError: litellm.BadRequestError: the prompt is over the model's limit",
    "type": "invalid_request_error",
    "param": None,
    "code": "400",
}
LITELLM_CONTENT_POLICY = {
    "message": "litellm.ContentPolicyViolationError: litellm.BadRequestError: the provider's filter blocked the prompt",
    "type": "invalid_request_error",
    "param": None,
    "code": "400",
}
LITELLM_BUDGET = {"message": "Budget has been exceeded!", "type": "budget_exceeded", "param": None, "code": "422"}
LITELLM_TIMEOUT = {
    "message": "litellm.Timeout: the provider did not answer",
    "type": "timeout",
    "param": None,
    "code": "408",
}


class SlowOpenAI(FakeOpenAI):
    """The in-memory server, answering after SLOW_ANSWER_S."""

    @override
    async def __call__(self, request: Request) -> Response:  # type: ignore[override]
        await asyncio.sleep(SLOW_ANSWER_S)
        return super().__call__(request)


class FailingOpenAI(FakeOpenAI):
    """The in-memory server, failing every model call with an HTTP status."""

    def __init__(self, status: int, error: dict | None = None) -> None:
        super().__init__()
        self.status, self.error = status, error or {"message": "failure", "type": "server_error"}

    @override
    def __call__(self, request: Request) -> Response:
        self.requests.append(request)
        return Response(self.status, json={"error": self.error})


class UnreachableOpenAI(FakeOpenAI):
    """The in-memory server's transport failing before any answer: no connection, or its time limit."""

    def __init__(self, error: type[TransportError]) -> None:
        super().__init__()
        self.error = error

    @override
    def __call__(self, request: Request) -> Response:
        self.requests.append(request)
        raise self.error("transport failure", request=request)


def summary_of(ohmnicall_telemetry):
    (summary,) = ohmnicall_telemetry.summaries()
    return summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_run_cut_by_a_time_limit_is_a_timeout_error(ohmnicall_telemetry, sdk):
    with pytest.raises(TimeoutError):
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            await asyncio.wait_for(RUNNERS[sdk](SlowOpenAI()), timeout=TIME_LIMIT_S)
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, ErrorType.TIMEOUT)


@pytest.mark.parametrize(
    ("error", "error_type"),
    [
        (KeyError("no answer"), ErrorType.OTHER),  # nothing classifies it
        (Unavailable(), ErrorType.UNAVAILABLE),  # the application's table
        (GridDown(), ErrorType.UNAVAILABLE),  # a subclass of a class in the table
    ],
)
@pytest.mark.parametrize("sdk", sorted(RUNNERS))
@pytest.mark.usefixtures("application_error_classes")
async def test_an_exception_leaving_the_run_fails_it(ohmnicall_telemetry, sdk, error, error_type):
    with pytest.raises(type(error)):
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            await RUNNERS[sdk](FakeOpenAI())
            raise error
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, error_type)


# Each failure of a model call, as LiteLLM's proxy answers it (checked against a real proxy), with its error type.
MODEL_CALL_FAILURES = pytest.mark.parametrize(
    ("server", "error_type"),
    [
        (FailingOpenAI(429), ErrorType.RATE_LIMITED),
        (FailingOpenAI(500), ErrorType.UNAVAILABLE),
        (FailingOpenAI(503), ErrorType.UNAVAILABLE),
        (FailingOpenAI(400), ErrorType.REQUEST_REJECTED),
        (FailingOpenAI(401), ErrorType.REQUEST_REJECTED),
        (FailingOpenAI(403), ErrorType.REQUEST_REJECTED),
        (FailingOpenAI(404), ErrorType.REQUEST_REJECTED),
        (FailingOpenAI(422), ErrorType.REQUEST_REJECTED),
        (FailingOpenAI(400, LITELLM_CONTEXT_WINDOW), ErrorType.CONTEXT_LENGTH_EXCEEDED),
        (FailingOpenAI(400, LITELLM_CONTENT_POLICY), ErrorType.CONTENT_FILTERED),
        (FailingOpenAI(422, LITELLM_BUDGET), ErrorType.RATE_LIMITED),
        (FailingOpenAI(408, LITELLM_TIMEOUT), ErrorType.TIMEOUT),
        (UnreachableOpenAI(ReadTimeout), ErrorType.TIMEOUT),
        (UnreachableOpenAI(ConnectError), ErrorType.UNAVAILABLE),
    ],
    ids=[
        "429",
        "500",
        "503",
        "400",
        "401",
        "403",
        "404",
        "422",
        "context window through LiteLLM's proxy",
        "content policy through LiteLLM's proxy",
        "budget spent on LiteLLM's proxy",
        "LiteLLM's proxy time limit",
        "client time limit",
        "no connection",
    ],
)


async def fail_a_run(sdk: str, server: FakeOpenAI) -> None:
    with pytest.raises((openai.APIError, AgentRunError)), telemetry.user_turn_context("alice", "session-1", 1):
        await RUNNERS[sdk](server)


@MODEL_CALL_FAILURES
@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_failed_model_call_gives_the_run_its_error_type(ohmnicall_telemetry, sdk, server, error_type):
    await fail_a_run(sdk, server)
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, error_type)


@MODEL_CALL_FAILURES
@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_every_span_a_failed_model_call_fails_has_its_error_type(ohmnicall_telemetry, sdk, server, error_type):
    """One failure, one error type: on the model call, on the agent that made it, on the run."""
    await fail_a_run(sdk, server)
    failed = {
        span.name: (span.attributes or {}).get(ERROR_TYPE)
        for span in ohmnicall_telemetry.span_list()
        if not span.status.is_ok
    }
    assert SpanName.LLM_CALL in failed and SpanName.AGENT_RUN in failed
    assert failed == dict.fromkeys(failed, error_type)


@pytest.mark.parametrize("first_attempt", ["time limit", "model failure"])
@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_an_error_caught_inside_the_run_and_retried_leaves_it_ok(ohmnicall_telemetry, sdk, first_attempt):
    with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
        try:
            if first_attempt == "time limit":
                await asyncio.wait_for(RUNNERS[sdk](SlowOpenAI()), timeout=TIME_LIMIT_S)
            else:
                await RUNNERS[sdk](FailingOpenAI(503))
        except Exception:
            await RUNNERS[sdk](FakeOpenAI())
    assert summary_of(ohmnicall_telemetry) == (RunStatus.OK, None)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_run_cancelled_inside_the_run_then_run_again_leaves_it_ok(ohmnicall_telemetry, sdk):
    """The application cancels an attempt itself (its task), then runs the message again, with success."""
    with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
        attempt = asyncio.create_task(RUNNERS[sdk](SlowOpenAI()))
        await asyncio.sleep(TIME_LIMIT_S)
        attempt.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await attempt
        await RUNNERS[sdk](FakeOpenAI())
    assert summary_of(ohmnicall_telemetry) == (RunStatus.OK, None)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_generic_exception_leaving_the_run_takes_the_precise_error_recorded_inside(ohmnicall_telemetry, sdk):
    """The application raises its own exception, unclassified and without the model's error in its chain: the run
    takes the precise type its failed model call recorded."""
    with pytest.raises(RuntimeError):
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            try:
                await RUNNERS[sdk](FailingOpenAI(400, LITELLM_CONTEXT_WINDOW))
            except Exception:
                raise RuntimeError("no answer") from None
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, ErrorType.CONTEXT_LENGTH_EXCEEDED)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_task_cancelled_through_the_run_interrupts_it(ohmnicall_telemetry, sdk):
    """The user's Stop as an application receives it: the task running the message is cancelled."""

    async def answer() -> None:
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            await RUNNERS[sdk](SlowOpenAI())

    task = asyncio.create_task(answer())
    await asyncio.sleep(TIME_LIMIT_S)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert summary_of(ohmnicall_telemetry) == (RunStatus.INTERRUPTED, None)
