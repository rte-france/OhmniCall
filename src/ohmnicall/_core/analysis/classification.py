#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Request classification: only labels reach telemetry, never the text.

- language: lingua, restricted to French and English, runs locally without any LLM;
- intent: rules on the words of the request, the first that matches wins;
- complexity: derived from the structure of the run, not from the text.
"""

import functools

from lingua import Language as LinguaLanguage
from lingua import LanguageDetector, LanguageDetectorBuilder

from ..conventions import Complexity, Intent, Language
from .intent_rules import match_intent_rules

_LANGUAGES = {LinguaLanguage.FRENCH: Language.FRENCH, LinguaLanguage.ENGLISH: Language.ENGLISH}


@functools.cache
def _language_detector() -> LanguageDetector:
    """Lingua's detector of the languages the package tells apart, built at the first request."""
    return LanguageDetectorBuilder.from_languages(*_LANGUAGES).with_minimum_relative_distance(0.1).build()


def detect_language(text: str) -> Language:
    language = _language_detector().detect_language_of(text)
    return _LANGUAGES[language] if language else Language.UNKNOWN


def classify_intent(text: str) -> Intent:
    return match_intent_rules(text) or Intent.OTHER


def complexity(tool_calls: int, handoffs: int) -> Complexity:
    if tool_calls > 1 or (tool_calls and handoffs):
        return Complexity.MULTI_STEP
    return Complexity.SINGLE_STEP
