#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""openai-agents on its own Chat Completions model and the real OpenAI client, against the in-memory OpenAI server:
only the network is simulated, the SDK runs as in production."""

from agents import OpenAIProvider, RunConfig
from agents.models.interface import ModelProvider

from ohmnicall.openai_agents import instrument_model_provider, with_usage
from tests.fake_openai import FakeOpenAI, async_client

MODEL = "gpt-test"


def provider(server: FakeOpenAI) -> ModelProvider:
    """The SDK's provider on the server, wrapped as an application wraps it."""
    return instrument_model_provider(OpenAIProvider(openai_client=async_client(server), use_responses=False))


def run_config(server: FakeOpenAI, sensitive_data: bool = True) -> RunConfig:
    """A run on the server, its messages handed over to the SDK's tracing unless told otherwise."""
    return RunConfig(
        model=MODEL,
        trace_include_sensitive_data=sensitive_data,
        model_provider=provider(server),
        model_settings=with_usage(),
    )
