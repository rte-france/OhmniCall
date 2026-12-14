#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The error.type of a failure, the same for every SDK: the application's classes first (setup(error_classes=...)),
then the rules on what an error response says (rules.py) and the classes the package knows (classes.py), else the
caller's fallback. An exception is looked up with its causes and the single exception of a group."""

from collections.abc import Iterator
from typing import Any

from ..conventions import ErrorType
from ..logger import logger
from ..util.guard import telemetry_guard
from .classes import match_application_classes, match_package_classes
from .rules import match_response_error_rules

MAX_CHAIN = 8  # exceptions followed through causes and groups


def given_error_type(caller: str, error_type: Any, fallback: ErrorType) -> ErrorType:
    """The ErrorType the application passed to `caller`, else the fallback: a telemetry issue."""
    try:
        return ErrorType(error_type)
    except ValueError:
        logger.issue("%s(%r): not an ErrorType, %s recorded", caller, error_type, fallback.value)
        return fallback


def classify(error: BaseException, fallback: ErrorType) -> ErrorType:
    """The error's type; a telemetry failure here is a telemetry issue and gives the fallback: it never replaces
    the application's exception."""
    error_type = None
    with telemetry_guard("error classification"):
        error_type = _classify(error)
    return error_type or fallback


def _classify(error: BaseException) -> ErrorType | None:
    """The first type a matcher gives for the exception or its chain; None when nothing knows it."""
    chain = list(_chain(error))
    for match in _MATCHERS:
        # The whole chain at each step: an SDK's own exception class may come before the OpenAI client's error it
        # wraps.
        for exception in chain:
            if error_type := match(exception):
                return error_type
    return None


# The steps of a classification, in order: the first that gives a type wins.
_MATCHERS = (match_application_classes, match_response_error_rules, match_package_classes)


def _chain(error: BaseException) -> Iterator[BaseException]:
    """The exception, then what it was raised from or while handling, and the single exception of a group."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen and len(seen) < MAX_CHAIN:
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup) and len(current.exceptions) == 1:
            current = current.exceptions[0]
        else:
            current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
