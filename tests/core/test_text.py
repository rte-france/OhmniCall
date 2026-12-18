#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Text without its accents (_core/util/text.py), for an HTTP header's value."""

import pytest

from ohmnicall._core.util.text import to_ascii


@pytest.mark.parametrize(
    ("text", "ascii_text"),
    [
        ("Planner", "Planner"),  # ASCII: unchanged, punctuation and spaces included
        ("widget agent_B1 (v2)", "widget agent_B1 (v2)"),
        ("Rédacteur", "Redacteur"),  # accents removed
        ("Ça énerve", "Ca enerve"),
        ("Øre", "re"),  # no ASCII form: dropped
    ],
)
def test_to_ascii(text, ascii_text):
    assert to_ascii(text) == ascii_text


def test_none_stays_none():
    assert to_ascii(None) is None
