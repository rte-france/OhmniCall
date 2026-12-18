#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The guard around the package's own work: a telemetry failure never breaks the application."""

from collections.abc import Generator
from contextlib import contextmanager

from ..logger import logger


@contextmanager
def telemetry_guard(what: str) -> Generator[None]:
    """A failure in the block is logged as a telemetry issue, and goes no further. Used as a `with` only: as a
    decorator, the function would return None on a failure while its type says otherwise."""
    try:
        yield
    except Exception as error:
        logger.failure("telemetry failure in %s", what, error=error)
