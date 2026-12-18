#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The FastAPI instrumentation: instrument_fastapi() instruments the application's app with the options it gives,
and the instrumentation OpenTelemetry loads at start-up is disabled, as it would ignore them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

from ..dependencies import FASTAPI, FASTAPI_INSTRUMENTATION, dependency_status
from ..state import get_global_state
from .config import TelemetryConfigurationError

if TYPE_CHECKING:
    from fastapi import FastAPI
    from opentelemetry.instrumentation.asgi.types import ClientRequestHook, ClientResponseHook, ServerRequestHook


class FastAPIInstrumentationOptions(TypedDict, total=False):
    """The options of the OpenTelemetry FastAPI instrumentation an application may give."""

    server_request_hook: ServerRequestHook
    client_request_hook: ClientRequestHook
    client_response_hook: ClientResponseHook
    excluded_urls: str | None
    http_capture_headers_server_request: list[str] | None
    http_capture_headers_server_response: list[str] | None
    http_capture_headers_sanitize_fields: list[str] | None
    exclude_spans: list[Literal["receive", "send"]] | None


def disable_fastapi_auto_instrumentation() -> None:
    """Disable the FastAPI instrumentation OpenTelemetry loads with the others: it instruments every app created
    afterwards, without the options the application gives. instrument_fastapi() instruments the app, whenever its
    class was imported."""
    if dependency_status(FASTAPI).is_usable and dependency_status(FASTAPI_INSTRUMENTATION).is_usable:
        # Imported here: the fastapi extra's instrumentation imports FastAPI, the application's dependency.
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor().uninstrument()


def instrument_fastapi[A: FastAPI](app: A, **options: Unpack[FastAPIInstrumentationOptions]) -> A:
    """The application's FastAPI app (NiceGUI's included), right after it is built: every request
    becomes a server span, the root of its trace. `options`: those of the OpenTelemetry FastAPI
    instrumentation (excluded_urls, exclude_spans...). An app not given here has no server span.
    Raises TelemetryConfigurationError, telemetry on, when the package was installed without its fastapi extra."""
    started = get_global_state().started
    if started is None:
        return app
    if not dependency_status(FASTAPI_INSTRUMENTATION).is_usable:
        raise TelemetryConfigurationError(
            "instrument_fastapi() needs the package's fastapi extra: install ohmnicall[fastapi]"
        )
    # Imported here: the fastapi extra's instrumentation imports FastAPI, the application's dependency.
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=started.tracer_provider, meter_provider=started.meter_provider, **options
    )
    return app
