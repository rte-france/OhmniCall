#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's pytest plugin, as an application's tests use it: each case runs a pytest of its own, in a process of
its own, its tests in their written order."""

import re
from pathlib import Path

import pytest

TURNED_ON = """
[tool.pytest.ini_options]
ohmnicall_setup = true
"""

TABLE_OF_THE_APPLICATION = """
import pytest
from ohmnicall.core.conventions import ErrorType

class QuotaExceeded(Exception):
    pass

@pytest.fixture(scope="session")
def ohmnicall_error_classes():
    return {ErrorType.RATE_LIMITED: [QuotaExceeded]}
"""

USES_THE_TABLE = """
from conftest import QuotaExceeded
from ohmnicall.core.conventions import ErrorType
from ohmnicall.core.errors.classification import classify

def test_the_session_has_the_application_table(ohmnicall_telemetry):
    assert classify(QuotaExceeded(), ErrorType.MODEL) == ErrorType.RATE_LIMITED
"""

# A test that changes the package's state, then another: the state is put back as setup() left it.
ONE_AFTER_THE_OTHER = """
from ohmnicall.core.conventions import ErrorType
from ohmnicall.core.errors import classes
from ohmnicall.core.errors.classification import classify
from ohmnicall.core.setup import is_telemetry_started

def test_changes_the_table():
    classes.configure({ErrorType.TIMEOUT: [KeyError]})
    assert classify(KeyError(), ErrorType.MODEL) == ErrorType.TIMEOUT

def test_the_next_has_the_table_setup_gave():
    assert is_telemetry_started()
    assert classify(KeyError(), ErrorType.MODEL) == ErrorType.MODEL
"""

# A library's tracer taken at import, a test without setup in between: it still records into the session's providers.
AROUND_A_TEST_WITHOUT_SETUP = """
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from ohmnicall.core.state import get_recorder
from ohmnicall.core.setup import is_telemetry_started

LIBRARY = trace.get_tracer("a.library")

def record(capture):
    with LIBRARY.start_as_current_span("POST"):
        pass
    return [span.name for span in capture.span_list()]

def test_before(ohmnicall_telemetry):
    assert record(ohmnicall_telemetry) == ["POST"]

def test_without_setup(ohmnicall_without_setup):
    assert not is_telemetry_started()
    assert get_recorder() is None
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)

def test_after(ohmnicall_telemetry):
    assert is_telemetry_started()
    assert trace.get_tracer_provider() is ohmnicall_telemetry.tracer_provider
    assert record(ohmnicall_telemetry) == ["POST"]
"""

USES_THE_FIXTURE = """
def test_recorded(ohmnicall_telemetry):
    assert ohmnicall_telemetry.span_list() == []
"""


# A test patching a private name: the package's fixtures do it for them (pytest_fixtures.py).
PRIVATE_PATCH = re.compile(r"setattr\(\s*\w[\w.]*,\s*[\"']_")
TESTS = Path(__file__).parents[1]


@pytest.fixture
def application(pytester, monkeypatch):
    """An application's test folder, run without the variable that turns the telemetry off."""
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    return pytester


def test_turned_on_the_session_starts_with_the_application_table(application):
    application.makepyprojecttoml(TURNED_ON)
    application.makeconftest(TABLE_OF_THE_APPLICATION)
    application.makepyfile(USES_THE_TABLE)

    result = application.runpytest_subprocess()

    result.assert_outcomes(passed=1)


def test_not_turned_on_the_fixtures_are_absent(application):
    application.makepyprojecttoml("[tool.pytest.ini_options]\n")
    application.makepyfile(USES_THE_FIXTURE)

    result = application.runpytest_subprocess()

    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*fixture 'ohmnicall_telemetry' not found*"])


def test_each_test_finds_the_state_setup_left(application):
    application.makepyprojecttoml(TURNED_ON)
    application.makepyfile(ONE_AFTER_THE_OTHER)

    result = application.runpytest_subprocess("-p", "no:randomly")

    result.assert_outcomes(passed=2)


def test_no_test_patches_a_private_name():
    patches = [
        f"{path.relative_to(TESTS)}:{number}"
        for path in TESTS.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if PRIVATE_PATCH.search(line)
    ]
    assert patches == []


def test_a_test_without_setup_leaves_the_session_as_it_was(application):
    application.makepyprojecttoml(TURNED_ON)
    application.makepyfile(AROUND_A_TEST_WITHOUT_SETUP)

    result = application.runpytest_subprocess("-p", "no:randomly")

    result.assert_outcomes(passed=3)
