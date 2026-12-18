#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's functions called out of place, or a call it cannot measure: telemetry issues, sent as
telemetry.issue to the collector."""

import contextvars
import logging
from types import SimpleNamespace

import pytest
from agents import RunConfig, Runner
from agents.models.openai_provider import OpenAIProvider as AgentsOpenAIProvider
from opentelemetry.context import attach, detach, get_current
from opentelemetry.propagate import extract

import ohmnicall as telemetry
from ohmnicall._core.conventions import SpanName
from ohmnicall._core.state import get_recorder
from ohmnicall.openai import run
from ohmnicall.openai_agents import mark_interrupted
from tests.cross_sdk import scenarios
from tests.fake_openai import FakeOpenAI, async_client

NO_CONTEXT = "a run outside user_turn_context(...) and background_turn_context(...)"
NOT_MEASURED = "a model call not measured"
OUTSIDE_A_RUN = "called outside any run"
OUTSIDE_RUN = "run outside run(), not recorded"


def issues(otlp_logs) -> list[str]:
    return [str(record.body) for record in otlp_logs()]


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda: telemetry.plan(["answer"], "planner"), "plan()"),
        (lambda: telemetry.step_done(1), "step_done()"),
        (lambda: telemetry.step_cancelled(1), "step_cancelled()"),
    ],
    ids=["plan", "step_done", "step_cancelled"],
)
def test_a_plan_call_outside_a_run_is_a_telemetry_issue(ohmnicall_telemetry, caplog, call, name):
    with caplog.at_level(logging.WARNING):
        assert call() is None
    assert f"{name} outside a run" in caplog.text
    assert ohmnicall_telemetry.summaries() == []


def test_a_run_without_context_is_a_telemetry_issue(ohmnicall_telemetry, otlp_logs):
    def run_alone():
        with run(scenarios.AGENT):
            pass

    contextvars.Context().run(run_alone)  # no telemetry.user_turn_context(...) left by another test
    assert any(NO_CONTEXT in issue for issue in issues(otlp_logs))
    assert len(ohmnicall_telemetry.summaries()) == 1  # the run is still recorded


def test_a_traced_tool_outside_any_run_is_a_telemetry_issue(ohmnicall_telemetry, otlp_logs):
    assert scenarios.weather("Lyon") == "12 °C"  # the tool still answers
    assert any(f"tool weather {OUTSIDE_A_RUN}" in issue for issue in issues(otlp_logs))
    assert ohmnicall_telemetry.span_list() == []


@pytest.mark.parametrize("current_context_kept", [True, False], ids=["kept", "replaced"])
def test_a_traced_tool_called_once_the_opentelemetry_context_is_replaced(
    ohmnicall_telemetry, otlp_logs, current_context_kept
):
    """Headers extracted into an empty context leave the run, a telemetry issue; into the current one, they do not."""
    headers = {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}
    with telemetry.user_turn_context("alice", "session-1", 1), run(scenarios.AGENT):
        token = attach(extract(headers, context=get_current() if current_context_kept else None))
        scenarios.weather("Lyon")
        detach(token)
    tool_calls = [span for span in ohmnicall_telemetry.span_list() if span.name == SpanName.TOOL_CALL]
    assert len(tool_calls) == int(current_context_kept)
    assert any(OUTSIDE_A_RUN in issue for issue in issues(otlp_logs)) is not current_context_kept


@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_a_model_the_package_does_not_wrap_is_a_telemetry_issue(otlp_logs):
    client = async_client(FakeOpenAI())
    config = RunConfig(model="gpt-test", model_provider=AgentsOpenAIProvider(openai_client=client, use_responses=False))
    with telemetry.user_turn_context("alice", "session-1", 1), scenarios.APPLICATION_RUNS["openai-agents"]():
        await Runner.run(scenarios.openai_agents_agent(), scenarios.QUESTION, run_config=config)
    assert any(NOT_MEASURED in issue for issue in issues(otlp_logs))


@pytest.mark.parametrize("sdk", list(scenarios.RUNNERS))
@pytest.mark.usefixtures("ohmnicall_telemetry")
async def test_a_run_instrumented_as_the_guides_say_has_no_telemetry_issue(otlp_logs, sdk):
    with telemetry.user_turn_context("alice", "session-1", 1), scenarios.APPLICATION_RUNS[sdk]():
        await scenarios.RUNNERS[sdk](FakeOpenAI())
    assert issues(otlp_logs) == []


@pytest.mark.parametrize("sdk", ["openai-agents", "pydantic-ai"])
async def test_an_sdk_run_outside_run_is_not_recorded_and_a_telemetry_issue(ohmnicall_telemetry, otlp_logs, sdk):
    run_alone = {"openai-agents": scenarios.run_openai_agents_alone, "pydantic-ai": scenarios.run_pydantic_ai_alone}
    with telemetry.user_turn_context("alice", "session-1", 1):
        await run_alone[sdk](FakeOpenAI())
    assert any(OUTSIDE_RUN in issue for issue in issues(otlp_logs))
    assert ohmnicall_telemetry.span_list() == []  # the developer forgot run(): nothing is recorded


@pytest.fixture(params=["not set up", "telemetry off"])
def package_off(request, ohmnicall_without_setup, environment):
    """The package off: setup() never called, or called with the telemetry off."""
    if request.param == "telemetry off":
        environment(OTEL_SDK_DISABLED="true")
        telemetry.setup()


class Result:
    """A result whose run has an SDK trace, as openai-agents's streamed result has."""

    trace = SimpleNamespace(trace_id="trace-1")


@pytest.mark.usefixtures("package_off")
async def test_off_the_package_functions_do_nothing_and_say_nothing(caplog):
    with caplog.at_level(logging.DEBUG, logger="ohmnicall"):
        assert telemetry.plan(["answer"], "planner") is None
        assert telemetry.plan(["load the network", "run a load flow"], "planner") is None
        assert telemetry.plan(None, "planner") is None  # pyright: ignore[reportArgumentType]
        telemetry.step_done(1)
        telemetry.step_cancelled(1)
        telemetry.step_done("step 2")  # pyright: ignore[reportArgumentType]
        telemetry.tool_failed()
        telemetry.tool_failed("not an error type")  # pyright: ignore[reportArgumentType]
        telemetry.run_failed()
        telemetry.run_failed("not an error type")  # pyright: ignore[reportArgumentType]
        mark_interrupted(Result())  # pyright: ignore[reportArgumentType]
        with telemetry.user_turn_context("alice", "session-1", None):  # pyright: ignore[reportArgumentType]
            assert scenarios.weather("Lyon") == "12 °C"
        with telemetry.user_turn_context("alice", "session-1", 1), run(scenarios.AGENT):
            assert scenarios.weather("Lyon") == "12 °C"
        for sdk, sdk_run in scenarios.RUNNERS.items():
            with telemetry.user_turn_context("alice", "session-1", 1), scenarios.APPLICATION_RUNS[sdk]():
                await sdk_run(FakeOpenAI())
    assert caplog.records == []
    assert get_recorder() is None
