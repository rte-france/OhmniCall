#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's logger: its problems (logger.issue, telemetry.issue) and its information (the adapters it activated).

Each log goes to the collector through OpenTelemetry's Logs API, with the logger setup() puts in the package's state:
Python's logging, which the application configures for the whole process (levels, logging.disable, dictConfig),
never stops it. Each is also written to Python's logging, logger "ohmnicall", for the console; the application
decides what it shows. Before setup(), and with the telemetry off, only the console gets them."""

import logging
import time

from opentelemetry.logs import SeverityNumber

from .conventions import INSTRUMENTATION_NAME, EventName
from .state import get_global_state

LOGGER_NAME = INSTRUMENTATION_NAME

SEVERITIES = {
    logging.DEBUG: SeverityNumber.DEBUG,
    logging.INFO: SeverityNumber.INFO,
    logging.WARNING: SeverityNumber.WARN,
    logging.ERROR: SeverityNumber.ERROR,
    logging.CRITICAL: SeverityNumber.FATAL,
}


class PackageLogger:
    """Logs to the collector, whatever the application does with Python's logging, and to the console."""

    def __init__(self, name: str) -> None:
        self.console = logging.getLogger(name)

    def debug(self, message: str, *args: object) -> None:
        self._log(logging.DEBUG, message, args, None, None)

    def info(self, message: str, *args: object) -> None:
        """An information of the package: what it started."""
        self._log(logging.INFO, message, args, None, None)

    def warning(self, message: str, *args: object) -> None:
        self._log(logging.WARNING, message, args, None, None)

    def issue(self, message: str, *args: object) -> None:
        """A problem of the application's integration (a call out of place, a value it cannot record):
        telemetry.issue, WARNING."""
        self._log(logging.WARNING, message, args, EventName.TELEMETRY_ISSUE, None)

    def failure(self, message: str, *args: object, error: BaseException) -> None:
        """A failure of the package's own work, with its exception: telemetry.issue, ERROR."""
        self._log(logging.ERROR, message, args, EventName.TELEMETRY_ISSUE, error)

    def critical(self, message: str, *args: object) -> None:
        """What stops the application at start-up (a missing setting, a forbidden destination): telemetry.issue,
        CRITICAL. setup() logs it before OpenTelemetry can send anything: in the console only."""
        self._log(logging.CRITICAL, message, args, EventName.TELEMETRY_ISSUE, None)

    def _log(
        self,
        level: int,
        message: str,
        args: tuple[object, ...],
        event_name: EventName | None,
        error: BaseException | None,
    ) -> None:
        self.console.log(level, message, *args, exc_info=error)
        collector = get_global_state().own_logger
        if collector is not None:
            collector.emit(
                timestamp=time.time_ns(),
                severity_number=SEVERITIES[level],
                severity_text=logging.getLevelName(level),
                body=message % args if args else message,
                event_name=event_name.value if event_name else None,
                exception=error,
            )


logger = PackageLogger(LOGGER_NAME)
