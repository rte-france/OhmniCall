#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Where the application's code is running when it calls the package: the span in progress, so that a call that names
none (tool_failed(), plan(), @traced_tool, a run started in another) is put on it, and in its run.

The recorder keeps it in OpenTelemetry's context, beside OpenTelemetry's own current span: both start and end
together, and follow the application's code in the tasks and threads it starts, whatever SDK reports the span."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from opentelemetry import context as otel_context

if TYPE_CHECKING:
    from opentelemetry.context import Context

    from .recording import OpenSpan

_CURRENT_SPAN = otel_context.create_key("ohmnicall-current-span")


def with_current_span(span: OpenSpan | None, context: Context) -> Context:
    """The context, with this span as the current one (None: a run started in it is a run of its own)."""
    return otel_context.set_value(_CURRENT_SPAN, span, context)


def current_span() -> OpenSpan | None:
    """The span the application's code is running in: an agent's, a model or tool call's, else its run's root. None
    outside a run, and where the run has ended: in a task that outlives it, or after a block ended in another task."""
    span = cast("OpenSpan | None", otel_context.get_value(_CURRENT_SPAN))
    return None if span is None or span.run.ended else span
