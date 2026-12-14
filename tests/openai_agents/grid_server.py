#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""A stdio MCP server for the tests: python grid_server.py."""

import os
import time

from mcp.server.mcpserver import MCPServer

server = MCPServer("grid")
SLOW_S = 5.0  # far over the client's time limit in the tests


@server.tool()
def get_load(region: str) -> str:
    """The load of a region."""
    return "42 MW"


@server.tool()
def define(term: str) -> str:
    """The definition of a term: an unknown term is a failed call (isError)."""
    raise ValueError(f"Unknown term: {term}")


@server.tool()
def crash() -> str:
    """The server's process stops during the call: the client loses its connection."""
    os._exit(1)


@server.tool()
def slow() -> str:
    """An answer later than the client's time limit."""
    time.sleep(SLOW_S)
    return "late"


if __name__ == "__main__":
    server.run()
