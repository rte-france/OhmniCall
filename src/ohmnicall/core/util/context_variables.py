#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Context variables the package sets for a block of the application's code, and puts back at its end."""

import asyncio
import threading
from contextvars import ContextVar, Token
from typing import Any


def reset_context_variable[T](variable: ContextVar[T], token: Token[T] | Any) -> None:
    """Put a context variable back, unless the block ends in another context than it started in (a
    generator closed by another task): that context has nothing to put back."""
    try:
        variable.reset(token)
    except ValueError:
        pass


def context_owner() -> tuple[int, int | None]:
    """Where code runs, hence which context is current: its thread, and its asyncio task if any."""
    try:
        task = asyncio.current_task()
    except RuntimeError:  # no event loop in this thread
        task = None
    return threading.get_ident(), id(task) if task is not None else None
