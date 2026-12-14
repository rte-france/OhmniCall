#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""instrument_fastapi(): its options apply whether the app's class was imported before setup() or after it
(NiceGUI's, imported once the telemetry is set up)."""

import fastapi
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import ohmnicall as telemetry

EXCLUDED_PATH = "/healthz"
TRACED_PATH = "/answer"


def imported_before_setup() -> type[FastAPI]:
    """The class bound when this module was collected, before the session's setup()."""
    return FastAPI


def imported_after_setup() -> type[FastAPI]:
    """The class as the fastapi module holds it now, as a module imported after setup() gets it."""
    return fastapi.FastAPI


@pytest.mark.parametrize("app_class", [imported_before_setup, imported_after_setup])
def test_the_options_given_apply_whenever_the_app_class_is_imported(ohmnicall_telemetry, app_class):
    app = app_class()()

    @app.get(EXCLUDED_PATH)
    def healthz() -> str:
        return "ok"

    @app.get(TRACED_PATH)
    def answer() -> str:
        return "an answer"

    telemetry.instrument_fastapi(app, excluded_urls=EXCLUDED_PATH.strip("/"), exclude_spans=["send", "receive"])
    client = TestClient(app)
    client.get(EXCLUDED_PATH)
    client.get(TRACED_PATH)

    assert [span.name for span in ohmnicall_telemetry.span_list()] == [f"GET {TRACED_PATH}"]
