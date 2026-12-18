#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

from ohmnicall._core.util.iterators import generators_to_lists


def test_the_generators_become_lists():
    values = {"messages": (number for number in (1, 2)), "tools": iter(["weather"]), "model": "gpt-test"}
    assert generators_to_lists(values) == {"messages": [1, 2], "tools": ["weather"], "model": "gpt-test"}


def test_without_generators_the_values_are_left_as_they_are():
    values = {"messages": [1, 2], "tools": ("weather",), "model": "gpt-test"}
    assert generators_to_lists(values) is values
