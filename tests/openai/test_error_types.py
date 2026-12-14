#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The OpenAI client's errors that only parse() raises, for an answer cut short: the run's summary carries their
type."""

import pytest
from httpx2 import AsyncClient, MockTransport, Request, Response
from openai import AsyncOpenAI, ContentFilterFinishReasonError, LengthFinishReasonError
from pydantic import BaseModel

import ohmnicall as telemetry
from ohmnicall.core.conventions import ERROR_TYPE, RUN_STATUS, ErrorType, RunStatus
from ohmnicall.openai import instrument_client, run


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
        await client.chat.completions.parse(
            model="gpt-test", messages=[{"role": "user", "content": "The weather in Lyon?"}], response_format=Forecast
        )
    (summary,) = ohmnicall_telemetry.summaries()
    assert (summary.attributes[RUN_STATUS], summary.attributes[ERROR_TYPE]) == (RunStatus.ERROR, error_type)
