#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Fingerprints: a truncated SHA-256 of a text, to tell whether what was sent is the same without keeping it."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, NewType

FINGERPRINT_HEX_LENGTH = 16  # 64 bits

Fingerprint = NewType("Fingerprint", str)


def fingerprint(text: str) -> Fingerprint:
    """The text's fingerprint. Never change how it is computed: every fingerprint already sent would change."""
    return Fingerprint(hashlib.sha256(text.encode()).hexdigest()[:FINGERPRINT_HEX_LENGTH])


def args_hash(tool: str, arguments: Mapping[str, Any], server: str | None = None) -> Fingerprint:
    """Fingerprint of one call: the tool (behind its MCP server's name, if any) and its arguments as received,
    keys sorted."""
    named = f"{server}.{tool}" if server else tool
    return fingerprint(
        json.dumps([named, arguments], sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    )


def plan_hash(steps: Sequence[str]) -> Fingerprint:
    """Fingerprint of a plan: its steps as given, in order (two identical plans share it)."""
    return fingerprint(json.dumps(list(steps), ensure_ascii=False, separators=(",", ":")))
