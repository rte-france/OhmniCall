#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""How the package instruments an object of the application (a client, a model, a provider, an MCP server), as
OpenTelemetry's instrumentations do: a method of the object wrapped in place, on the instance (wrapt), the object
otherwise unchanged. A method the package already wrapped is left as it is, so instrumenting an object again changes
nothing: wrapt's is_wrapped_by finds the package's own wrapper by its type, never mistaking another's for it."""

from collections.abc import Callable
from typing import Any

from wrapt import FunctionWrapper, is_wrapped_by, wrap_object


class PackageWrapper(FunctionWrapper):
    """A wrapper the package put on a method: its type tells it from any other wrapper on the same method."""


def is_instrumented(target: object, name: str) -> bool:
    """Whether the package already wrapped the method `name` of `target`."""
    return is_wrapped_by(getattr(target, name), predicate=lambda entry: isinstance(entry, PackageWrapper))


def wrap_instance_method(target: object, name: str, wrapper: Callable[..., Any]) -> None:
    """The method `name` of `target` wrapped in place by `wrapper(wrapped, instance, args, kwargs)`, which passes the
    call on; unless the package already wrapped it."""
    if not is_instrumented(target, name):
        wrap_object(target, name, PackageWrapper, (wrapper,))
