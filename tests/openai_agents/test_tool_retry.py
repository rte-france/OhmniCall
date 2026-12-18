#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A function tool the application retries itself: one call for the model, whose last attempt decides, whatever
the decorators' order."""

import functools

import pytest
from agents import function_tool

import ohmnicall as telemetry
from ohmnicall._core.conventions import ERROR_TYPE, ErrorType, SpanName
from tests.fake_openai import answer_message, tool_call_message
from tests.openai_agents.test_run import by_name, run

ATTEMPTS = 2


def retry(func):
    """The application's own retry: a failed attempt is tried again, up to ATTEMPTS."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return func(*args, **kwargs)
            except ConnectionError:
                if attempt == ATTEMPTS:
                    raise

    return wrapper


def failing(times: int):
    """A tool whose first `times` attempts fail."""
    failures = iter(range(times))

    def get_load(region: str) -> str:
        """The load of a region."""
        if next(failures, None) is not None:
            raise ConnectionError("database unreachable")
        return "42 MW"

    return get_load


def decorated(tool, retry_above_traced_tool: bool):
    return retry(telemetry.traced_tool(tool)) if retry_above_traced_tool else telemetry.traced_tool(retry(tool))


async def tool_span(ohmnicall_telemetry, tool):
    await run([tool_call_message("get_load", region="north"), answer_message("Done.")], tools=(function_tool(tool),))
    (call,) = by_name(ohmnicall_telemetry.span_list(), SpanName.TOOL_CALL)
    return call


@pytest.mark.parametrize("retry_above_traced_tool", [True, False])
async def test_a_tool_that_succeeds_on_a_retry_is_one_call_ok(ohmnicall_telemetry, retry_above_traced_tool):
    call = await tool_span(ohmnicall_telemetry, decorated(failing(1), retry_above_traced_tool))
    assert ERROR_TYPE not in call.attributes
    assert call.status.is_ok


@pytest.mark.parametrize("retry_above_traced_tool", [True, False])
async def test_a_tool_whose_every_attempt_fails_is_one_failed_call(ohmnicall_telemetry, retry_above_traced_tool):
    call = await tool_span(ohmnicall_telemetry, decorated(failing(ATTEMPTS), retry_above_traced_tool))
    assert call.attributes[ERROR_TYPE] == ErrorType.UNAVAILABLE  # a ConnectionError


async def test_the_last_attempt_may_report_its_failure_as_text(ohmnicall_telemetry):
    attempts = iter([ConnectionError("database unreachable"), None])

    def get_load(region: str) -> str:
        """The load of a region."""
        error = next(attempts)
        if error is not None:
            raise error
        telemetry.tool_failed(ErrorType.INVALID_PARAMETERS)
        return "unknown region"

    call = await tool_span(ohmnicall_telemetry, retry(telemetry.traced_tool(get_load)))
    assert call.attributes[ERROR_TYPE] == ErrorType.INVALID_PARAMETERS
