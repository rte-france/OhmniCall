#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's pytest fixtures, as an application's tests use them: these tests are an application's too
(pyproject.toml turns the plugin on, conftest.py gives the session's table). What a test leaves behind is checked by
two runs of one test, in whatever order pytest runs them: the second run starts from what the first one left."""

import re
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

import ohmnicall as telemetry
from ohmnicall._core.api import messages
from ohmnicall._core.conventions import ErrorType
from ohmnicall._core.errors import classes
from ohmnicall._core.errors.classification import classify
from ohmnicall._core.setup import is_telemetry_started
from ohmnicall._core.state import get_recorder
from tests.application_errors import QuotaExceeded

# A library's tracer, taken at import: before the session's setup().
LIBRARY = trace.get_tracer("a.library")
# A test patching a private name: the package's fixtures do it for them (pytest_fixtures.py).
PRIVATE_PATCH = re.compile(r"setattr\(\s*\w[\w.]*,\s*[\"']_")
TESTS = Path(__file__).parents[1]


def test_the_session_starts_with_the_table_the_conftest_gives():
    assert classify(QuotaExceeded(), ErrorType.MODEL) == ErrorType.RATE_LIMITED


@pytest.mark.parametrize("listed", [KeyError, IndexError])
def test_each_test_finds_the_table_the_session_started_with(listed):
    """Run once per class: the second run finds the table without the class the first one listed."""
    assert classify(KeyError(), ErrorType.MODEL) == classify(IndexError(), ErrorType.MODEL) == ErrorType.MODEL
    classes.configure({ErrorType.TIMEOUT: [listed]})
    assert classify(listed(), ErrorType.MODEL) == ErrorType.TIMEOUT


@pytest.mark.parametrize("user", ["alice", "bob"])
def test_each_test_starts_outside_any_message(user):
    """Run once per user: the second run starts outside the message the first one left reported."""
    assert messages.current() == {}
    telemetry.user_turn_context(user, "session-1", 1)  # called alone: still reported when the test ends
    assert messages.current()


@pytest.mark.usefixtures("ohmnicall_without_setup")
def test_without_setup_the_package_is_as_in_a_new_process():
    assert not is_telemetry_started()
    assert get_recorder() is None
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)


def test_a_library_tracer_taken_at_import_records_into_the_session(ohmnicall_telemetry):
    """Whatever ran before it, a test without setup included: the session's providers and state are back."""
    assert is_telemetry_started()
    assert trace.get_tracer_provider() is ohmnicall_telemetry.tracer_provider
    with LIBRARY.start_as_current_span("POST"):
        pass
    assert [span.name for span in ohmnicall_telemetry.span_list()] == ["POST"]


def test_no_test_patches_a_private_name():
    patches = [
        f"{path.relative_to(TESTS)}:{number}"
        for path in TESTS.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if PRIVATE_PATCH.search(line)
    ]
    assert patches == []
