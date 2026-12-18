#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Which logs leave over OTLP: the package's own, whatever the application does with Python's logging, and
OpenTelemetry's; never the application's."""

import logging
import time
from collections.abc import Callable, Iterator

import pytest

import ohmnicall as telemetry
from ohmnicall._core.conventions import EventName
from ohmnicall._core.logger import LOGGER_NAME, logger

PLAN_OUTSIDE_A_RUN = "plan() outside a run: nothing recorded"  # a telemetry.issue of the package


def bodies(ohmnicall_telemetry) -> set:
    return {item.log_record.body for item in ohmnicall_telemetry.logs.get_finished_logs()}


@pytest.fixture
def application_logging() -> Iterator[None]:
    """Python's logging as the application leaves it: put back after the test."""
    root, package = logging.getLogger(), logging.getLogger(LOGGER_NAME)
    levels = (root.level, package.level)
    try:
        yield
    finally:
        logging.disable(logging.NOTSET)
        root.setLevel(levels[0])
        package.setLevel(levels[1])


def test_only_the_package_and_opentelemetry_logs_leave(ohmnicall_telemetry):
    logging.getLogger("app").warning("application line")
    logging.getLogger("httpx").warning("library line")
    logging.getLogger("opentelemetry.sdk.trace").warning("opentelemetry line")
    telemetry.plan(["answer"], "planner")
    assert bodies(ohmnicall_telemetry) == {PLAN_OUTSIDE_A_RUN, "opentelemetry line"}


def test_the_application_reconfiguring_its_logging_keeps_the_package_logs(ohmnicall_telemetry):
    logging.basicConfig(handlers=[logging.NullHandler()], force=True)
    telemetry.plan(["answer"], "planner")
    assert bodies(ohmnicall_telemetry) == {PLAN_OUTSIDE_A_RUN}


def quiet_root() -> None:
    logging.getLogger().setLevel(logging.ERROR)


def quiet_package() -> None:
    logging.getLogger(LOGGER_NAME).setLevel(logging.ERROR)


def disabled() -> None:
    logging.disable(logging.WARNING)


@pytest.mark.usefixtures("application_logging")
@pytest.mark.parametrize("application_setting", [quiet_root, quiet_package, disabled])
def test_the_package_issues_leave_whatever_the_application_does_with_logging(
    ohmnicall_telemetry, application_setting: Callable[[], None]
):
    application_setting()
    telemetry.plan(["answer"], "planner")
    assert bodies(ohmnicall_telemetry) == {PLAN_OUTSIDE_A_RUN}


@pytest.mark.usefixtures("application_logging")
def test_the_package_information_leaves_with_python_s_default_level(ohmnicall_telemetry):
    """An information of the package (the line listing the adapters), the root logger at Python's default."""
    logging.getLogger().setLevel(logging.WARNING)
    logger.info("package line")
    assert bodies(ohmnicall_telemetry) == {"package line"}


def test_a_package_log_carries_the_trace_it_is_emitted_in(ohmnicall_telemetry):
    with ohmnicall_telemetry.tracer_provider.get_tracer("test").start_as_current_span("request") as span:
        telemetry.plan(["answer"], "planner")
    (record,) = [item.log_record for item in ohmnicall_telemetry.logs.get_finished_logs()]
    assert (record.trace_id, record.span_id) == (span.get_span_context().trace_id, span.get_span_context().span_id)


def test_a_refused_start_is_a_telemetry_issue(ohmnicall_telemetry):
    """What stops the application at start-up reaches the package's health boards, as its other problems."""
    logger.critical("start refused")
    (record,) = [item.log_record for item in ohmnicall_telemetry.logs.get_finished_logs()]
    assert (record.severity_text, record.event_name) == ("CRITICAL", EventName.TELEMETRY_ISSUE.value)


def test_a_package_log_carries_the_time_it_is_emitted_at(ohmnicall_telemetry):
    before = time.time_ns()
    telemetry.plan(["answer"], "planner")
    (record,) = [item.log_record for item in ohmnicall_telemetry.logs.get_finished_logs()]
    assert record.timestamp is not None
    assert before <= record.timestamp <= time.time_ns()
