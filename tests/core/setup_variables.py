#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Run in a new process by test_state.py: prints, as JSON, each variable of the package's modules that setup() changes,
`[module, name]`. The package's state (_core/state.py) changes in place: setup() changes no variable."""

import copy
import inspect
import json
import os
import sys

from pydantic import SecretStr

import ohmnicall as telemetry
from ohmnicall._core.setup import TelemetryConfig
from ohmnicall.pytest_fixtures import NO_EXPORTER, PSEUDONYMIZATION_KEY, UNUSED_ENDPOINT

# What a module holds that is not a variable: its code.
CODE = (inspect.ismodule, inspect.isroutine, inspect.isclass)
MUTABLE = (list, dict, set)


def package_variables() -> dict[tuple[str, str], object]:
    """Each variable of the package's modules imported so far, (module, name) -> its value, a copy if mutable."""
    variables: dict[tuple[str, str], object] = {}
    for module_name, module in list(sys.modules.items()):
        if module_name.partition(".")[0] != "ohmnicall":
            continue
        for name, value in vars(module).items():
            if not name.startswith("__") and not any(is_code(value) for is_code in CODE):
                variables[module_name, name] = copy.copy(value) if isinstance(value, MUTABLE) else value
    return variables


def changed_by_setup() -> list[tuple[str, str]]:
    os.environ.update(NO_EXPORTER)
    before = package_variables()
    telemetry.setup(
        TelemetryConfig(
            otlp_endpoint=UNUSED_ENDPOINT,
            pseudonymization_key=SecretStr(PSEUDONYMIZATION_KEY),
            capture_message_content=False,
        )
    )
    return [
        variable
        for variable, value in package_variables().items()
        if variable in before and not (value is before[variable] or value == before[variable])
    ]


if __name__ == "__main__":
    print(json.dumps(changed_by_setup()))
