#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Whether the application captures the conversation content, on every span: the collector routes on it."""

from typing import override

from opentelemetry.context import Context
from opentelemetry.sdk.trace import Span, SpanProcessor

from ..conventions import MESSAGE_CONTENT_CAPTURED


class ContentMarkerSpanProcessor(SpanProcessor):
    """Sets message_content.captured, true or false, on every span at its start, the other instrumentations'
    included (HTTP, MCP): the content tool receives the application's traces whole, and false says the
    application chose not to capture, rather than forgot to set it."""

    def __init__(self, captured: bool) -> None:
        self._captured = captured

    @override
    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        span.set_attribute(MESSAGE_CONTENT_CAPTURED, self._captured)
