#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Every Python file of the package and its tests carries the license header (CONTRIBUTING.md)."""

from pathlib import Path

ROOT = Path(__file__).parents[1]
LICENSE_ID = "#  SPDX-License-Identifier: MPL-2.0"
HEADER_LINES = 5


def test_every_python_file_carries_the_license_header():
    missing = [
        str(path.relative_to(ROOT))
        for folder in ("src", "tests")
        for path in (ROOT / folder).rglob("*.py")
        if LICENSE_ID not in path.read_text(encoding="utf-8").splitlines()[:HEADER_LINES]
    ]
    assert missing == []
