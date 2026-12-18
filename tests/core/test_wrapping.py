#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""How the package instruments an object of the application: its method wrapped in place, once."""

from wrapt import wrap_function_wrapper

from ohmnicall._core.util.wrapping import is_instrumented, wrap_instance_method


class Client:
    """An object of the application."""

    def call(self, value: int) -> int:
        return value


def doubled(wrapped, instance, args, kwargs):
    return 2 * wrapped(*args, **kwargs)


def passed_on(wrapped, instance, args, kwargs):
    return wrapped(*args, **kwargs)


def test_the_method_is_wrapped_in_place_once():
    client = Client()
    wrap_instance_method(client, "call", doubled)
    wrap_instance_method(client, "call", doubled)
    assert isinstance(client, Client)
    assert is_instrumented(client, "call")
    assert client.call(1) == 2  # not doubled twice
    assert Client().call(1) == 1  # the instance only


def test_another_wrapper_is_not_the_packages():
    client = Client()
    wrap_function_wrapper(client, "call", passed_on)  # a library's own, with wrapt too
    assert not is_instrumented(client, "call")
    wrap_instance_method(client, "call", doubled)
    assert client.call(1) == 2
