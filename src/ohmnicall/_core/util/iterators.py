#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Iterators the package reads before the application's library does."""

from collections.abc import Iterator


def generators_to_lists(values: dict[str, object]) -> dict[str, object]:
    """The values, the generators (or other iterators) among them as lists: an iterator is read once, a list can be
    read again. The same dict when there is none."""
    lists = {key: list(value) for key, value in values.items() if isinstance(value, Iterator)}
    return {**values, **lists} if lists else values
