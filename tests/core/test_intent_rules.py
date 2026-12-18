#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The intent rules: each looks for keywords or a pattern in the request, the first that matches wins."""

import re

from ohmnicall._core.analysis.intent_rules import IntentRule, match_intent_rules
from ohmnicall._core.conventions import Intent


def test_an_intent_rule_reads_keywords_or_a_pattern():
    assert IntentRule(Intent.WEATHER, ("pluie",)).match_by_text("de la pluie demain")
    assert IntentRule(Intent.CALCULATION, pattern=re.compile(r"\d+%")).match_by_text("augmente de 5%")
    assert not IntentRule(Intent.WEATHER, ("pluie",)).match_by_text("bonjour")


def test_the_first_intent_rule_that_matches_wins():
    assert match_intent_rules("Combien de MW en Bretagne ?") == Intent.ENERGY  # also a calculation's keyword


def test_no_intent_rule_matches():
    assert match_intent_rules("bonjour") is None
