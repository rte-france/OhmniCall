#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The run() of openai-agents and Pydantic AI, around the application's code that changes what its caller gets:
one run per call, its status what the caller gets, its agents the library's. As a decorator and as a `with`
block."""

import asyncio
import functools
import logging

import pytest

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    ERROR_TYPE,
    GEN_AI_AGENT_NAME,
    RUN_LLM_CALLS,
    RUN_STATUS,
    TRACE_PROVENANCE,
    ErrorType,
    Provenance,
    RunStatus,
    SpanName,
)
from tests.cross_sdk.scenarios import AGENT, APPLICATION_RUNS, RUNNERS
from tests.cross_sdk.test_run_errors import TIME_LIMIT_S, FailingOpenAI, SlowOpenAI
from tests.fake_openai import FakeOpenAI

LIBRARIES = ["openai-agents", "pydantic-ai"]
ATTEMPTS = 3
CALLS_PER_RUN = 1  # the fake server answers at once: one model call per run of the scenario's agent


def retry(func):
    """The application's own retry decorator: a new attempt on any error."""

    @functools.wraps(func)
    async def attempts(*args, **kwargs):
        for attempt in range(ATTEMPTS):
            try:
                return await func(*args, **kwargs)
            except Exception:
                if attempt == ATTEMPTS - 1:
                    raise

    return attempts


class AnswerRejected(Exception):
    """The application's check of the agent's answer fails."""


def the_run(ohmnicall_telemetry):
    """The call's single run: its root span, the library's runs inside, its summary."""
    runs = [s for s in ohmnicall_telemetry.span_list() if s.name == SpanName.AGENT_RUN]
    (root,) = [s for s in runs if s.parent is None]
    (summary,) = ohmnicall_telemetry.summaries()
    return root, [s for s in runs if s.parent is not None], summary.attributes


@pytest.mark.parametrize("library", LIBRARIES)
async def test_retries_are_one_run_with_the_last_attempts_result(ohmnicall_telemetry, library):
    servers = iter([FailingOpenAI(503), FakeOpenAI()])

    @APPLICATION_RUNS[library]()
    @retry
    async def call_ai():
        return await RUNNERS[library](next(servers))

    with telemetry.user_turn_context("alice", "session-1", 1):
        await call_ai()
    root, attempts, summary = the_run(ohmnicall_telemetry)
    assert (summary[RUN_STATUS], summary.get(ERROR_TYPE)) == (RunStatus.OK, None)
    assert summary[GEN_AI_AGENT_NAME] == root.attributes[GEN_AI_AGENT_NAME] == AGENT  # the library's agent
    assert len(attempts) == 2
    assert all(s.attributes[TRACE_PROVENANCE] == Provenance.MAIN for s in attempts)  # attempts, not subagents


@pytest.mark.parametrize("library", LIBRARIES)
async def test_a_time_limit_around_the_run_is_a_timeout(ohmnicall_telemetry, library):
    @APPLICATION_RUNS[library]()
    async def call_ai():
        return await asyncio.wait_for(RUNNERS[library](SlowOpenAI()), timeout=TIME_LIMIT_S)

    with pytest.raises(TimeoutError), telemetry.user_turn_context("alice", "session-1", 1):
        await call_ai()
    _, _, summary = the_run(ohmnicall_telemetry)
    assert (summary[RUN_STATUS], summary[ERROR_TYPE]) == (RunStatus.ERROR, ErrorType.TIMEOUT)


@pytest.mark.parametrize("library", LIBRARIES)
async def test_runs_in_a_row_are_one_run(ohmnicall_telemetry, library):
    with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[library]():
        await RUNNERS[library](FakeOpenAI())  # a planner
        await RUNNERS[library](FakeOpenAI())  # then an executor
    _, steps, summary = the_run(ohmnicall_telemetry)
    assert len(steps) == 2
    assert summary[RUN_LLM_CALLS] == 2 * CALLS_PER_RUN
    assert summary[GEN_AI_AGENT_NAME] == AGENT


@pytest.mark.parametrize("library", LIBRARIES)
async def test_an_error_after_the_agent_fails_the_run(ohmnicall_telemetry, library):
    with (
        pytest.raises(AnswerRejected),
        telemetry.user_turn_context("alice", "session-1", 1),
        APPLICATION_RUNS[library](),
    ):
        await RUNNERS[library](FakeOpenAI())
        raise AnswerRejected("the answer has no source")
    _, _, summary = the_run(ohmnicall_telemetry)
    assert (summary[RUN_STATUS], summary[ERROR_TYPE]) == (RunStatus.ERROR, ErrorType.OTHER)
    assert summary[GEN_AI_AGENT_NAME] == AGENT


@pytest.mark.parametrize("library", LIBRARIES)
async def test_the_last_failed_attempt_fails_the_run(ohmnicall_telemetry, library):
    @APPLICATION_RUNS[library]()
    @retry
    async def call_ai():
        return await RUNNERS[library](FailingOpenAI(503))

    with pytest.raises(Exception), telemetry.user_turn_context("alice", "session-1", 1):  # noqa: B017 (each library's own)
        await call_ai()
    _, attempts, summary = the_run(ohmnicall_telemetry)
    assert len(attempts) == ATTEMPTS
    assert (summary[RUN_STATUS], summary[ERROR_TYPE]) == (RunStatus.ERROR, ErrorType.UNAVAILABLE)


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_generator_cannot_be_decorated(library):
    with pytest.raises(TypeError, match="`with` block"):

        @APPLICATION_RUNS[library]()
        async def stream():
            yield "chunk"


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_a_run_around_no_agent_is_a_telemetry_issue(caplog, library):
    with (
        caplog.at_level(logging.WARNING),
        telemetry.user_turn_context("alice", "session-1", 1),
        APPLICATION_RUNS[library](),
    ):
        pass  # the application's code, no agent of the library
    assert "started no agent" in caplog.text
