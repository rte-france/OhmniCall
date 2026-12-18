#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A message the application relaunches: the executor stops after the plan, the application runs it again with a
reminder of the plan. Inside run(), both SDK runs are one run: one summary, the plan and its steps together."""

from agents import Agent, Runner, function_tool

import ohmnicall as telemetry
from ohmnicall._core.conventions import (
    GEN_AI_AGENT_NAME,
    REQUEST_LANGUAGE,
    RUN_LLM_CALLS,
    RUN_STATUS,
    SESSION_ID,
    SESSION_TURN_INDEX,
    TRACE_PROVENANCE,
    SpanName,
)
from ohmnicall.openai_agents import run
from tests.fake_openai import FakeOpenAI, answer_message, tool_call_message
from tests.openai_agents.served import run_config
from tests.openai_agents.test_run import SESSION, USER, by_name, mark_step_done

QUESTION = "Load the network and compute the load flow."
REMINDER = "You stopped before the plan was done: carry it out now."


@function_tool
def make_plan() -> str:
    """Plan the study."""
    telemetry.plan(["load the network", "compute the load flow"], "executor")
    return "planned"


async def answer_with_one_relaunch(*answers: dict):
    agent = Agent(name="executor", instructions="Carry out the plan.", tools=[make_plan, mark_step_done])
    config = run_config(FakeOpenAI(*answers))
    telemetry.user_turn_context(USER, SESSION, 1)
    with run():
        first = await Runner.run(agent, QUESTION, run_config=config)
        # The application sees that nothing was done, and relaunches the executor in the same message.
        second = await Runner.run(
            agent, first.to_input_list() + [{"role": "user", "content": REMINDER}], run_config=config
        )
    return second.final_output


async def test_a_relaunch_in_a_run_of_its_own_has_its_own_summary_for_the_same_message(ohmnicall_telemetry, otlp_logs):
    """Each attempt in its own run(), instead of one run() around both: the session and the rank they share tell it."""
    agent = Agent(name="executor", instructions="Carry out the plan.")
    config = run_config(FakeOpenAI(answer_message("I will load the network."), answer_message("Done.")))
    telemetry.user_turn_context(USER, SESSION, 1)
    for question in (QUESTION, REMINDER):
        with run():
            await Runner.run(agent, question, run_config=config)
    messages = [
        (summary.attributes[SESSION_ID], summary.attributes[SESSION_TURN_INDEX])
        for summary in ohmnicall_telemetry.summaries()
    ]
    assert messages == [(ohmnicall_telemetry.session_pseudonym(SESSION), 1)] * 2
    assert not otlp_logs()


async def test_each_message_has_its_own_run(ohmnicall_telemetry, otlp_logs):
    agent = Agent(name="executor", instructions="Answer.")
    config = run_config(FakeOpenAI(answer_message("One."), answer_message("Two.")))
    for turn in (1, 2):
        telemetry.user_turn_context(USER, SESSION, turn)
        with run():
            await Runner.run(agent, QUESTION, run_config=config)
    assert not otlp_logs()


async def test_a_relaunched_message_is_one_run_with_its_plan_and_steps(ohmnicall_telemetry, otlp_logs):
    output = await answer_with_one_relaunch(
        tool_call_message("make_plan"),
        answer_message("I will load the network."),  # stops without doing anything
        tool_call_message("mark_step_done", step=1),
        tool_call_message("mark_step_done", step=2),
        answer_message("Load flow computed."),
    )
    assert output == "Load flow computed."

    (summary,) = ohmnicall_telemetry.summaries()  # one run for the message, not one per SDK run
    attributes = summary.attributes
    assert attributes[RUN_STATUS] == "ok"
    assert attributes[RUN_LLM_CALLS] == 5  # both SDK runs' model calls
    assert attributes[GEN_AI_AGENT_NAME] == "executor"
    assert attributes[REQUEST_LANGUAGE] == "en"  # the question, from the first model call

    runs = by_name(ohmnicall_telemetry.span_list(), SpanName.AGENT_RUN)
    main = [span for span in runs if span.parent is None]
    assert len(main) == 1 and all(span.attributes.get(TRACE_PROVENANCE) != "subagent" for span in runs)
    (plan,) = main[0].attributes["plan.plans"]  # declared in the first SDK run
    assert plan["steps"] == 2
    assert [mark["step"] for mark in main[0].attributes["plan.marks"]] == [1, 2]  # marked in the second
    assert not otlp_logs()
