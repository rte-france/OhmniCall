#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's state (core/state.py): everything setup() sets is in it, a copy of it is independent, and what the
application's calls go to implements the same interface, set up or not."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ohmnicall.core.api.messages import MessageTelemetry
from ohmnicall.core.api.plans import PlanTelemetry
from ohmnicall.core.api.runs import RunTelemetry
from ohmnicall.core.api.tools import ToolTelemetry
from ohmnicall.core.conventions import ErrorType
from ohmnicall.core.interfaces import (
    AbstractMessageTelemetry,
    AbstractPlanTelemetry,
    AbstractRunTelemetry,
    AbstractToolTelemetry,
)
from ohmnicall.core.no_op import NoOpMessageTelemetry, NoOpPlanTelemetry, NoOpRunTelemetry, NoOpToolTelemetry
from ohmnicall.core.state import PackageState
from tests.application_errors import Unavailable

# Run in a new process: setup() not yet called (the session's has already changed this process's variables).
SETUP_VARIABLES = Path(__file__).with_name("setup_variables.py")


def test_setup_changes_no_variable_of_the_package_but_its_state():
    completed = subprocess.run(
        [sys.executable, str(SETUP_VARIABLES)],
        capture_output=True,
        text=True,
        check=True,
        cwd=SETUP_VARIABLES.parents[2],
    )
    assert json.loads(completed.stdout) == []  # [module, name] of a variable setup() changes outside core/state.py


def test_a_copy_of_the_state_has_its_own_tables():
    state = PackageState()
    copied = state.copy()
    copied.application_error_classes[Unavailable] = ErrorType.UNAVAILABLE
    copied.current_span_sources.append(lambda: None)
    assert state.application_error_classes == {}
    assert state.current_span_sources == []


@pytest.mark.parametrize(
    ("interface", "no_op", "recording"),
    [
        (AbstractMessageTelemetry, NoOpMessageTelemetry, MessageTelemetry),
        (AbstractRunTelemetry, NoOpRunTelemetry, RunTelemetry),
        (AbstractPlanTelemetry, NoOpPlanTelemetry, PlanTelemetry),
        (AbstractToolTelemetry, NoOpToolTelemetry, ToolTelemetry),
    ],
)
def test_what_does_nothing_and_what_records_implement_the_same_interface(interface, no_op, recording):
    assert issubclass(no_op, interface)
    assert issubclass(recording, interface)
    assert not issubclass(recording, no_op)  # siblings: what records inherits nothing from what does nothing
