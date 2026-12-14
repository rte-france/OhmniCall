#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The guardrail span: a guardrail checked, and whether it was triggered."""

from typing import override

from ..conventions import GUARDRAIL_NAME, GUARDRAIL_TRIGGERED, ErrorType
from .handler import SpanHandler
from .state import OpenSpan, RunState, SpanEnd, clean


class Guardrail(SpanHandler):
    @override
    def end(self, end: SpanEnd, span: OpenSpan, state: RunState, now: int, error_type: ErrorType | None) -> None:
        span.otel.set_attributes(
            clean({GUARDRAIL_NAME: end.guardrail_name, GUARDRAIL_TRIGGERED: end.guardrail_triggered})
        )
