#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's pytest plugin, loaded by pytest through its `pytest11` entry point wherever the package is installed.
It does nothing until the application's pytest configuration turns it on:

    [tool.pytest.ini_options]
    ohmnicall_setup = true

It then registers the fixtures of pytest_fixtures.py: every test runs with the package set up."""

import pytest

INI_OPTION = "ohmnicall_setup"
FIXTURES_MODULE = "ohmnicall.pytest_fixtures"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(
        INI_OPTION,
        "Set the ohmnicall package up for the session, with in-memory exporters.",
        type="bool",
        default=False,
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getini(INI_OPTION):
        from . import pytest_fixtures

        config.pluginmanager.register(pytest_fixtures, FIXTURES_MODULE)
