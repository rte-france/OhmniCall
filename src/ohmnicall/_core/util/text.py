#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Text without its accents, for the places that carry ASCII only (an HTTP header's value).

Unicode's compatibility decomposition (NFKD) splits "é" into "e" and a combining accent; only the ASCII
characters are kept ("Rédacteur" -> "Redacteur"). A character with no ASCII form ("Ø", a non-Latin script) is
dropped.
"""

import unicodedata
from typing import overload

ASCII = "ascii"


@overload
def to_ascii(text: str) -> str: ...
@overload
def to_ascii(text: None) -> None: ...
def to_ascii(text: str | None) -> str | None:
    if text is None:
        return None
    return unicodedata.normalize("NFKD", text).encode(ASCII, "ignore").decode(ASCII)
