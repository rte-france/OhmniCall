#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The names the telemetry records (MCP servers, tools) normalized for the dashboards' queries, and the check of the
application's own (service.name, service.namespace), which OpenTelemetry sets from its variables."""

import re
import unicodedata
from collections.abc import Mapping

UNNAMED = "unnamed"  # a name with no letter nor digit
HYPHEN = "-"
SEPARATOR = "_"
_NOT_A_LETTER_NOR_DIGIT = re.compile(r"[\W_]+")
SERVICE_NAME = "service.name"
SERVICE_NAMESPACE = "service.namespace"
APPLICATION_NAMES = (SERVICE_NAME, SERVICE_NAMESPACE)
COMPONENT_SEPARATOR = "."  # service.name: <application>.<component> (chat2grid.app)


def normalize_name(name: str | None, keep_case: bool = False) -> str | None:
    """A name as the telemetry records it, whatever the application or its user wrote: lowercase (unless keep_case),
    without the accents of Latin letters, each run of characters other than letters and digits (of any script)
    replaced by one _, a run of hyphens only or of underscores only kept. "PyPowsybl MCP Server" ->
    "pypowsybl_mcp_server", "poc-chat" unchanged: no space nor dot is left to split or quote in a query."""
    if name is None:
        return None
    # Compatibility forms (full-width letters, ligatures) become plain ones, and an accent its own character.
    decomposed = unicodedata.normalize("NFKD", name)
    kept: list[str] = []
    for char in decomposed:
        if unicodedata.combining(char) and kept and kept[-1].isascii():
            continue  # the accent of a Latin letter; the marks of other scripts are kept
        kept.append(char)
    words = unicodedata.normalize("NFC", "".join(kept))
    if not keep_case:
        words = words.casefold()
    return _NOT_A_LETTER_NOR_DIGIT.sub(_separator, words).strip(SEPARATOR + HYPHEN) or UNNAMED


def _separator(run: re.Match[str]) -> str:
    """A run of hyphens only, or of underscores only, kept as it is (pypowsybl__run_loadflow); any other as one _."""
    return run.group() if set(run.group()) in ({HYPHEN}, {SEPARATOR}) else SEPARATOR


def _suited_application_name(key: str, value: str) -> str:
    """The application's name as the rule would write it; service.name may hold dots between its parts."""
    if key == SERVICE_NAME:
        return COMPONENT_SEPARATOR.join(normalize_name(part) or UNNAMED for part in value.split(COMPONENT_SEPARATOR))
    return normalize_name(value) or UNNAMED


def application_name_problems(attributes: Mapping[str, object]) -> list[str]:
    """The application's names (the resource's) that the dashboards would read better normalized. They are not
    rewritten: service.namespace must stay the alias of the application's LiteLLM virtual key."""
    return [
        f"{key}={value!r} is recorded as is; {suited!r} would suit the dashboards' queries"
        f" (and the alias of the application's LiteLLM virtual key, for service.namespace)"
        for key in APPLICATION_NAMES
        if isinstance(value := attributes.get(key), str) and (suited := _suited_application_name(key, value)) != value
    ]
