#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A name as the telemetry records it: lowercase (unless the case is kept), no Latin accents, _ between words, no dot;
the application's names checked against it."""

import pytest

from ohmnicall._core.names import UNNAMED, application_name_problems, normalize_name


@pytest.mark.parametrize(
    ("name", "recorded"),
    [
        ("grid", "grid"),
        ("PyPowsybl MCP Server", "pypowsybl_mcp_server"),
        ("Données RTE (prod)", "donnees_rte_prod"),
        ("my.server-v2", "my_server-v2"),  # a lone hyphen is kept
        ("poc-chat", "poc-chat"),
        ("a - b", "a_b"),
        ("pypowsybl__run_loadflow", "pypowsybl__run_loadflow"),  # an identifier unchanged
        ("Straße", "strasse"),
        ("Ｇｒｉｄ", "grid"),  # full-width letters
        ("émoji 🚀 srv", "emoji_srv"),
        ("电网 服务器", "电网_服务器"),  # the letters of other scripts are kept
        ("がいど サーバー", "がいど_サーバー"),  # with their marks
        ("  -- ", UNNAMED),
        (None, None),
    ],
)
def test_a_name_is_recorded_normalized(name, recorded):
    assert normalize_name(name) == recorded


def test_a_name_can_keep_its_case():
    assert normalize_name("getNetworkInfo", keep_case=True) == "getNetworkInfo"
    assert normalize_name("Run.Loadflow", keep_case=True) == "Run_Loadflow"


def test_the_application_names_are_checked_not_rewritten():
    assert application_name_problems({"service.name": "poc-chat", "service.namespace": "poc-chat"}) == []
    (problem,) = application_name_problems({"service.name": "poc-chat", "service.namespace": "POC Chat"})
    assert problem.startswith("service.namespace='POC Chat'") and "'poc_chat'" in problem


def test_the_service_name_may_join_its_parts_with_dots():
    assert application_name_problems({"service.name": "chat2grid.app", "service.namespace": "chat2grid"}) == []
    (problem,) = application_name_problems({"service.name": "Chat2Grid.app", "service.namespace": "chat2grid"})
    assert "'chat2grid.app'" in problem
    (problem,) = application_name_problems({"service.name": "chat2grid.app", "service.namespace": "chat2grid.app"})
    assert problem.startswith("service.namespace=") and "'chat2grid_app'" in problem  # the virtual key's alias
