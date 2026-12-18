#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Exception classes of an imaginary application, typed by its table (APPLICATION_ERROR_CLASSES), not by the
classes: the tests that need it ask for the application_error_classes fixture (conftest). And the table the tests'
session starts with (SESSION_ERROR_CLASSES)."""

from ohmnicall._core.conventions import ErrorType


class Unavailable(Exception):
    """The service behind a tool is down."""


class InvalidParameters(ValueError):
    """The model passed wrong arguments to a tool."""


class GridDown(Unavailable):
    """A subclass the table does not list: it takes its parent's type."""


class QuotaExceeded(Exception):
    """The application's own quota is spent: the only class of the session's table."""


# The table the tests' session starts with, as an application's conftest.py gives its own (ohmnicall_error_classes).
SESSION_ERROR_CLASSES = {ErrorType.RATE_LIMITED: [QuotaExceeded]}

# The application's table, as it would give it to setup(error_classes=...).
APPLICATION_ERROR_CLASSES = {ErrorType.UNAVAILABLE: [Unavailable], ErrorType.INVALID_PARAMETERS: [InvalidParameters]}
