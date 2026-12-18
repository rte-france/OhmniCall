#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Whether a span received follows the convention: its attributes against the tables of span_attributes.py.

Public, as ohmnicall.conformity: for a program that reads traces. An application's tests call the
`ohmnicall_telemetry` fixture's deviations().
"""

from pydantic import ValidationError

from .span_attributes import EVERY_SPAN, SPAN_ATTRIBUTES, RecordedSpan, Trace

__all__ = ["RecordedSpan", "Trace", "deviations"]


def deviations(span: RecordedSpan, trace: Trace) -> list[str]:
    """Every deviation of a span of the trace from the convention: the attributes it lacks, and the values not allowed,
    which are not repeated (a raw identifier)."""
    found: list[str] = []
    for attribute in (*EVERY_SPAN, *SPAN_ATTRIBUTES.get(span.name, [])):
        if attribute.name in span.attributes:
            try:
                attribute.validator.validate_python(span.attributes[attribute.name])
            except ValidationError as error:
                found.append(f"{attribute.name}: {error.errors()[0]['msg']}")
        elif attribute.required(span, trace):
            found.append(f"missing {attribute.name}")
    return found
