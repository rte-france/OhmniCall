#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""An answer the application cannot use, handled without raising (a JSON of the wrong shape, returned as None),
whatever the SDK: telemetry.run_failed, in the run() around the code, fails the run with its error type."""

import asyncio
import logging

import pytest

import ohmnicall as telemetry
from ohmnicall._core.conventions import ERROR_TYPE, RUN_STATUS, ErrorType, RunStatus, SpanName
from tests.cross_sdk.scenarios import APPLICATION_RUNS, RUNNERS
from tests.fake_openai import FakeOpenAI


async def answer_or_none(sdk: str) -> str | None:
    """The application runs the agent, finds its answer unusable, reports it and returns None."""
    with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
        await RUNNERS[sdk](FakeOpenAI())
        telemetry.run_failed(ErrorType.MODEL_BEHAVIOR)
        return None


def summary_of(ohmnicall_telemetry):
    (summary,) = ohmnicall_telemetry.summaries()
    return summary.attributes[RUN_STATUS], summary.attributes.get(ERROR_TYPE)


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_run_the_application_reports_failed_is_an_error_without_an_exception(ohmnicall_telemetry, sdk):
    assert await answer_or_none(sdk) is None
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, ErrorType.MODEL_BEHAVIOR)
    (root,) = [
        span for span in ohmnicall_telemetry.span_list() if span.name == SpanName.AGENT_RUN and span.parent is None
    ]
    assert root.status.status_code.name == "ERROR"


@pytest.mark.parametrize("sdk", sorted(RUNNERS))
async def test_a_run_reported_failed_then_cancelled_keeps_the_applications_report(ohmnicall_telemetry, sdk):
    reported = asyncio.Event()

    async def answer() -> None:
        with telemetry.user_turn_context("alice", "session-1", 1), APPLICATION_RUNS[sdk]():
            await RUNNERS[sdk](FakeOpenAI())
            telemetry.run_failed(ErrorType.MODEL_BEHAVIOR)
            reported.set()
            await asyncio.Event().wait()  # until the task is cancelled

    task = asyncio.create_task(answer())
    await reported.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, ErrorType.MODEL_BEHAVIOR)


async def test_outside_a_run_nothing_is_recorded_and_it_is_a_telemetry_issue(ohmnicall_telemetry, caplog):
    with caplog.at_level(logging.WARNING), telemetry.user_turn_context("alice", "session-1", 1):
        telemetry.run_failed(ErrorType.MODEL_BEHAVIOR)
    assert "run_failed() outside a run" in caplog.text
    assert ohmnicall_telemetry.summaries() == []


async def test_a_value_outside_error_type_is_other_and_a_telemetry_issue(ohmnicall_telemetry, caplog):
    with (
        caplog.at_level(logging.WARNING),
        telemetry.user_turn_context("alice", "session-1", 1),
        APPLICATION_RUNS["openai"](),
    ):
        await RUNNERS["openai"](FakeOpenAI())
        telemetry.run_failed("not a list")  # pyright: ignore[reportArgumentType]: what is tested
    assert summary_of(ohmnicall_telemetry) == (RunStatus.ERROR, ErrorType.OTHER)
    assert "not an ErrorType" in caplog.text
