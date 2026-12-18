#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Pseudonymization of user and session identifiers at the source (keyed HMAC).

The same raw id and key always give the same pseudonym, so analyses per user or session stay
possible; without the key nobody can recompute it. The key is provided at deployment
(PSEUDONYMIZATION_KEY). A pseudonym is still personal data under GDPR as long as the key exists.
"""

import hashlib
import hmac
from enum import StrEnum
from typing import NewType

PSEUDONYM_HEX_LENGTH = 16  # 64 bits


# A user or session identifier once pseudonymized: the only form that leaves the application.
Pseudonym = NewType("Pseudonym", str)


class PseudonymDomain(StrEnum):
    """What a pseudonym stands for: part of what is hashed, so that equal raw values of different kinds never
    share a pseudonym. Never change a value: every pseudonym of that kind would change."""

    USER = "user"
    SESSION = "session"


class Pseudonymizer:
    def __init__(self, key: str) -> None:
        self._key = key.encode()

    def _digest(self, domain: PseudonymDomain, raw: str) -> str:
        # The domain separates user and session pseudonyms even for equal raw values. A lone surrogate, which JSON
        # lets through ("\ud800"), has a pseudonym too: UTF-8 alone raises on it.
        mac = hmac.new(self._key, f"{domain}:{raw}".encode(errors="surrogatepass"), hashlib.sha256)
        return mac.hexdigest()[:PSEUDONYM_HEX_LENGTH]

    def user(self, raw_user_id: str) -> Pseudonym:
        return Pseudonym("u_" + self._digest(PseudonymDomain.USER, raw_user_id))

    def session(self, raw_session_id: str) -> Pseudonym:
        return Pseudonym("s_" + self._digest(PseudonymDomain.SESSION, raw_session_id))
