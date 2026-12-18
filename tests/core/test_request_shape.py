#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The request's shape, SDK-neutral core: both OpenAI formats give the same three parts."""

from ohmnicall._core.analysis import request_shape
from ohmnicall._core.analysis.fingerprint import fingerprint
from ohmnicall._core.conventions import (
    LLM_REQUEST_INSTRUCTIONS_HASH,
    LLM_REQUEST_INSTRUCTIONS_SIZE,
    LLM_REQUEST_MESSAGES_SIZE,
    LLM_REQUEST_TOOLS_HASH,
    LLM_REQUEST_TOOLS_SIZE,
    PrefixChange,
)

TOOLS = [{"name": "run_loadflow", "description": "Run a load flow.", "parameters": {"type": "object"}}]


def test_responses_items():
    shape = request_shape.measure(
        "You are an expert.",
        TOOLS,
        [
            {"role": "user", "content": "Load IEEE14"},
            {"type": "function_call", "name": "run_loadflow", "arguments": "{}", "call_id": "1"},
            {"type": "function_call_output", "call_id": "1", "output": "converged"},
        ],
    )
    assert shape.instructions_size == len("You are an expert.")
    assert shape.tools_size > 0
    assert shape.messages_size > 0


def test_chat_completions_messages():
    """The SDK-less OpenAI format: the system message is the instructions, the rest the messages."""
    messages = [
        {"role": "user", "content": "Load IEEE14"},
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "run_loadflow"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "converged"},
    ]
    shape = request_shape.measure(None, TOOLS, [{"role": "system", "content": "You are an expert."}, *messages])
    assert shape.instructions_size > 0
    assert shape.messages_size == len(request_shape.json_text(messages))  # tool results included


def test_fingerprints_follow_the_prefix_only():
    first = request_shape.measure("Same prompt.", TOOLS, [{"role": "user", "content": "a"}])
    later = request_shape.measure("Same prompt.", TOOLS, [{"role": "user", "content": "a, then b"}])
    moved = request_shape.measure("Same prompt, /tmp/sandbox-x.", TOOLS, [])
    assert (first.instructions_hash, first.tools_hash) == (later.instructions_hash, later.tools_hash)
    assert moved.instructions_hash != first.instructions_hash and moved.tools_hash == first.tools_hash


def test_nothing_sent_nothing_measured():
    attributes = request_shape.measure(None, [], []).attributes()
    assert attributes == {
        LLM_REQUEST_INSTRUCTIONS_SIZE: 0,
        LLM_REQUEST_TOOLS_SIZE: 0,
        LLM_REQUEST_MESSAGES_SIZE: 0,
        LLM_REQUEST_INSTRUCTIONS_HASH: None,
        LLM_REQUEST_TOOLS_HASH: None,
    }


def test_what_changed_in_the_prefix():
    from ohmnicall._core.recording.llm_call import changed
    from ohmnicall._core.recording.state import Prefix

    instructions, other_instructions = fingerprint("Answer."), fingerprint("Answer briefly.")
    tools, other_tools = fingerprint("weather"), fingerprint("weather, news")
    before = Prefix(instructions, tools)
    assert changed(before, Prefix(instructions, tools)) == PrefixChange.UNCHANGED
    assert changed(before, Prefix(other_instructions, tools)) == PrefixChange.INSTRUCTIONS
    assert changed(before, Prefix(instructions, other_tools)) == PrefixChange.TOOLS
    assert changed(before, Prefix(other_instructions, other_tools)) == PrefixChange.BOTH


def test_a_system_message_counts_like_instructions_passed_apart():
    as_message = request_shape.measure(None, [], [{"role": "system", "content": "You are a weather forecaster."}])
    apart = request_shape.measure("You are a weather forecaster.", [], [])
    assert as_message.instructions_size == apart.instructions_size == len("You are a weather forecaster.")
    assert as_message.instructions_hash == apart.instructions_hash
