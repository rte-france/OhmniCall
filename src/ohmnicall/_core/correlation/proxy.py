#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The caller's context for a LiteLLM proxy, the same whatever the SDK.

The proxy computes the cost of every call, streamed or not, with its price list, and stores it in its
database, one row per call. It knows the application from the virtual key; it cannot know the user,
the session, the agent or the origin: the package sends them with each model call, in HTTP headers
LiteLLM reads with no configuration: `x-litellm-end-user-id` -> end_user, `x-litellm-session-id` ->
session_id, `x-litellm-agent-id` -> agent_id, and `x-litellm-tags` with origin:<trace.origin>
(origin:user by default) -> request_tags and the daily totals by tag, which keep the cost by origin
once the detailed rows are purged. Grafana reads that database.

Always sent, in headers rather than in the request's body: a provider called directly ignores an
unknown header, whereas OpenAI refuses a `metadata` field without `store`. LiteLLM does not send these
headers on to the provider. The identifiers are pseudonyms (pseudonymize.py).
"""

from ..api import messages
from ..conventions import (
    PROXY_AGENT_HEADER,
    PROXY_SESSION_HEADER,
    PROXY_TAG_ORIGIN,
    PROXY_TAGS_HEADER,
    PROXY_USER_HEADER,
    SESSION_ID,
    TRACE_ORIGIN,
    USER_ID,
    Origin,
)
from ..util.text import to_ascii


def headers(agent: str | None = None) -> dict[str, str]:
    """The headers of one model call: the message being handled (its context, api/messages.py) and the calling
    agent."""
    values = messages.current()
    found = {
        PROXY_USER_HEADER: values.get(USER_ID),
        PROXY_SESSION_HEADER: values.get(SESSION_ID),
        PROXY_AGENT_HEADER: to_ascii(agent),
        PROXY_TAGS_HEADER: f"{PROXY_TAG_ORIGIN}{values.get(TRACE_ORIGIN) or Origin.USER}",
    }
    return {name: str(value) for name, value in found.items() if value}
