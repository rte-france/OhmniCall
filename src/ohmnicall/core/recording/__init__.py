#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What a run, its agents, its model calls and its tool calls become, whatever the SDK.

An adapter (one per SDK) reports what happens, with keys of its own for runs and spans: start_run /
end_run, start_span / end_span (kinds: the span names of the convention), and what the application
reports while a span is open (tool fingerprint, error type, plan). The recorder writes the convention:
- one OTel span per reported span, with the correlation attributes (user.id, session.id,
  trace.origin) of the message the application reported (its context, api/messages.py);
- the question of the first model call: its language and intent (the text never leaves); the
  conversation content in the GenAI names only when content is on (TelemetryConfig.capture_message_content);
- tokens and derived attributes, GenAI metrics with exemplars (cost: LiteLLM);
- one "agent_run.summary" log record per run (the source of exact counts);
- the plan the application reports (telemetry.plan / step_done / step_cancelled), as is, unchecked;
- one "tool_call.summary" log record per tool call (the event log of tool paths), with the previous
  tool and the last tools of the same message;
- one "llm_call.summary" log record per model call: its tokens and the request's shape (sizes of the
  instructions, tools and history, prefix fingerprints) measured by the adapter before the call.
"""

from .recorder import Recorder
from .state import CurrentSpan, RunKey, SpanEnd, SpanKey, Usage, new_run_key, new_span_key

__all__ = ["CurrentSpan", "Recorder", "RunKey", "SpanEnd", "SpanKey", "Usage", "new_run_key", "new_span_key"]
