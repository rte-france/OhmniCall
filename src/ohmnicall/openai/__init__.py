#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The OpenAI SDK adapter: instrument_client(client), for the model calls an application makes itself.

The application wraps each client it builds: `client = instrument_client(OpenAI(...))` (AsyncOpenAI too). The create()
and parse() methods of that client's chat.completions and responses are wrapped on the instance only (other clients
are untouched); stream() goes through create(). Each call becomes an llm_call span, with its llm_call.summary event
and the GenAI metrics (client.py), as one of the model calls of the run(name) around it; outside any run, it is not
recorded (a telemetry issue). A call an agent SDK makes through the same client is left to that SDK's adapter: never
counted twice. Not measured: calls through with_raw_response / with_streaming_response.
"""

from .api import instrument_client, run

__all__ = ["instrument_client", "run"]
