#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The rules that give a request its intent from its words: keywords, or a pattern. Add, change or remove a rule in the
list; in it, the first rule that matches wins."""

import re
from dataclasses import dataclass

from ..conventions import Intent


@dataclass(frozen=True)
class IntentRule:
    intent: Intent
    keywords: tuple[str, ...] = ()
    pattern: re.Pattern[str] | None = None

    def match_by_text(self, text: str) -> bool:
        """Whether the lowercased text holds one of the keywords, or matches the pattern."""
        if any(keyword in text for keyword in self.keywords):
            return True
        return self.pattern is not None and self.pattern.search(text) is not None


_INTENT_RULES = [
    IntentRule(
        Intent.ENERGY,
        (
            "consommation",
            "électri",
            "electri",
            "énergie",
            "energie",
            "réseau",
            "grid",
            "power",
            "mw",
            "production",
            "consumption",
        ),
    ),
    IntentRule(Intent.WEATHER, ("météo", "meteo", "temps", "weather", "température", "temperature")),
    IntentRule(
        Intent.DOCUMENTATION,
        (
            "définition",
            "definition",
            "glossaire",
            "glossary",
            "qu'est-ce",
            "what is",
            "c'est quoi",
            "explique",
            "explain",
        ),
    ),
    IntentRule(Intent.CALCULATION, ("calcul", "combien", "compute", "calculate", "+", "*")),
    IntentRule(Intent.CALCULATION, pattern=re.compile(r"\d+\s*[-+*/]\s*\d+")),
]


def match_intent_rules(text: str) -> Intent | None:
    """The intent the first rule matching the text gives, if any (case ignored)."""
    lowered = text.lower()
    return next((rule.intent for rule in _INTENT_RULES if rule.match_by_text(lowered)), None)
