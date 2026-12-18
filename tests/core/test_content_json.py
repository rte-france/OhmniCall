#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Conversation content as JSON: the objects a tool returns stay structured."""

import dataclasses
import datetime
import json
from io import StringIO
from typing import override

from pydantic import BaseModel

from ohmnicall._core.analysis import content
from ohmnicall._core.conventions import GEN_AI_TOOL_CALL_ARGUMENTS, GEN_AI_TOOL_CALL_RESULT


class Forecast(BaseModel):
    region: str
    load_mw: int


@dataclasses.dataclass
class Outage:
    line: str
    hours: int


class Opaque:
    @override
    def __str__(self) -> str:
        return "opaque"


def test_models_and_dataclasses_are_structured_json():
    result = {"forecast": Forecast(region="Île-de-France", load_mw=12), "outage": Outage(line="L1", hours=2)}
    attributes = content.tool_call(content.json_text({"day": datetime.date(2026, 12, 7)}), result)
    assert json.loads(attributes[GEN_AI_TOOL_CALL_RESULT]) == {
        "forecast": {"region": "Île-de-France", "load_mw": 12},
        "outage": {"line": "L1", "hours": 2},
    }
    assert json.loads(attributes[GEN_AI_TOOL_CALL_ARGUMENTS]) == {"day": "2026-12-07"}


def test_an_object_json_does_not_know_is_its_str():
    assert json.loads(content.json_text({"value": Opaque()})) == {"value": "opaque"}


def test_an_iterator_is_its_class_name_unread():
    rows, lines, words = iter([1, 2]), StringIO("L1"), map(str, [3])
    written = content.json_text({"rows": rows, "pages": [{"lines": lines}, (words,)]})
    assert json.loads(written) == {"rows": "list_iterator", "pages": [{"lines": "StringIO"}, ["map"]]}
    assert (list(rows), list(lines), list(words)) == ([1, 2], ["L1"], ["3"])
