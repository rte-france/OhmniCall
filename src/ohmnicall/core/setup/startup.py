#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What runs at start-up: setup() starts the telemetry, once, and keeps its state; the destination check and
instrument_fastapi(), which need it."""

import importlib.util
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.instrumentation.auto_instrumentation import initialize
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.logs import get_logger_provider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from pydantic import validate_call

from ..api.messages import MessageTelemetry
from ..api.plans import PlanTelemetry
from ..api.runs import RunTelemetry
from ..api.tools import ToolTelemetry
from ..conventions import INSTRUMENTATION_NAME, ErrorType
from ..correlation.pseudonymize import Pseudonymizer
from ..errors import rules
from ..errors.classes import HTTP_CLIENTS, configure, http_client_error_classes, openai_error_classes, register
from ..logger import logger
from ..names import application_name_problems
from ..recording import Recorder
from ..recording.content_marker import ContentMarkerSpanProcessor
from ..recording.mcp_compat import McpClientSpanProcessor
from ..recording.metrics import GenAiMetrics
from ..state import Started, get_global_state
from .config import DISABLE_HINT, TelemetryConfig, TelemetryConfigurationError, sdk_disabled
from .egress import TelemetryDestinationError, check_destinations, host_of

# The OpenTelemetry FastAPI instrumentation, which the package's fastapi extra installs.
FASTAPI_INSTRUMENTATION = "opentelemetry.instrumentation.fastapi"

# The Python loggers sent over OTLP: OpenTelemetry's, never the application's. The package's own logs go through
# OpenTelemetry's Logs API (core/logger.py), whatever the application does with Python's logging.
FORWARDED_LOGGERS = ("opentelemetry",)


def is_telemetry_started() -> bool:
    """Whether setup() started the telemetry: false before it, and when the telemetry is off."""
    return get_global_state().started is not None


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def activate_adapters(recorder: Recorder) -> dict[str, Callable[[], list[str]]]:
    """The adapter of each supported SDK installed, activated: its name -> its destination check."""
    adapters: dict[str, Callable[[], list[str]]] = {}
    if _installed("agents"):
        from ...openai_agents.activation import activate

        adapters["openai-agents"] = activate(recorder)
    if _installed("pydantic_ai"):
        from ...pydantic_ai.activation import activate as activate_pydantic_ai

        adapters["pydantic-ai"] = activate_pydantic_ai()
    return adapters


def _remove_sdk_exports() -> None:
    """Telemetry off: the SDKs' default exports to their platforms are removed (openai-agents: OpenAI's)."""
    if _installed("agents"):
        from agents.tracing import set_trace_processors

        set_trace_processors([])


def check_destination(config: TelemetryConfig, checks=()) -> None:
    """Refuse to start rather than let telemetry leave for another host than the collector's:
    TelemetryDestinationError, logged first. `checks`: the active adapters' own checks."""
    try:
        endpoint = str(config.otlp_endpoint)
        check_destinations([endpoint], {host_of(endpoint)}, checks)
    except TelemetryDestinationError as error:
        logger.critical("%s", error)
        raise


def _sdk_providers() -> tuple[TracerProvider, MeterProvider, LoggerProvider]:
    """The global providers OpenTelemetry built; another tool's providers stop the application."""
    match trace.get_tracer_provider(), metrics.get_meter_provider(), get_logger_provider():
        case (
            TracerProvider() as tracer_provider,
            MeterProvider() as meter_provider,
            LoggerProvider() as logger_provider,
        ):
            return tracer_provider, meter_provider, logger_provider
        case _:
            raise TelemetryConfigurationError(
                "OpenTelemetry was not configured by setup(): another tool set its providers first."
            )


def _disable_fastapi_auto_instrumentation() -> None:
    """The FastAPI instrumentation, loaded with the others, instruments every app created afterwards, without the
    options the application gives: it is undone, and instrument_fastapi() instruments the app, whenever its class
    was imported."""
    if _installed("fastapi") and _installed(FASTAPI_INSTRUMENTATION):
        # Imported here: the fastapi extra's instrumentation imports FastAPI, the application's dependency.
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor().uninstrument()


def _send_opentelemetry_logs(logger_provider: LoggerProvider) -> None:
    """The logging instrumentation, loaded with the others, sends every Python log from the root logger: it is
    narrowed to OpenTelemetry's loggers. The application's logs stay where it puts them."""
    LoggingInstrumentor().uninstrument()
    handler = LoggingHandler(logger_provider=logger_provider)
    for name in FORWARDED_LOGGERS:
        logging.getLogger(name).addHandler(handler)


@validate_call
def setup(
    config: TelemetryConfig | None = None,
    *,
    error_classes: Mapping[ErrorType, Sequence[type[Exception]]] | None = None,
) -> None:
    """Start the telemetry, once, at start-up (later calls are ignored). The configuration comes from the
    environment unless given (tests and scripts, which then choose their exporters with OTEL_*_EXPORTER).
    `error_classes`: the application's exception classes by ErrorType (a member, or its value), looked up before
    the package's own classification (core/errors/).
    Raises pydantic's ValidationError on a wrong argument, telemetry on or off, and TelemetryConfigurationError
    (logged first) when telemetry is on but cannot run."""
    if get_global_state().started is not None:
        logger.debug("telemetry already set up: setup() ignored")
        return
    logger.console.setLevel(logging.INFO)  # the package's information is shown, as its problems
    configure(error_classes or {})
    for client in HTTP_CLIENTS:
        if _installed(client):
            register(http_client_error_classes(client))
    if _installed("openai"):
        register(openai_error_classes())
    if _installed("mcp_types"):  # the MCP SDK 2, whose error codes the rules know
        rules.register(rules.mcp_error_rules())
    try:
        if config is None:
            if sdk_disabled():
                # The console only: no logger provider is set up.
                logger.warning("Telemetry disabled (%s): nothing is recorded.", DISABLE_HINT)
                _remove_sdk_exports()
                return
            config = TelemetryConfig.from_env()
        initialize(swallow_exceptions=False)
        _disable_fastapi_auto_instrumentation()
        tracer_provider, meter_provider, logger_provider = _sdk_providers()
        _send_opentelemetry_logs(logger_provider)
        get_global_state().own_logger = logger_provider.get_logger(INSTRUMENTATION_NAME)
    except TelemetryConfigurationError as error:
        logger.critical("%s", error)
        raise

    for problem in application_name_problems(tracer_provider.resource.attributes):
        logger.issue("%s", problem)
    tracer_provider.add_span_processor(McpClientSpanProcessor())
    tracer_provider.add_span_processor(ContentMarkerSpanProcessor(config.capture_message_content))
    recorder = Recorder(
        tracer_provider.get_tracer(INSTRUMENTATION_NAME),
        logger_provider.get_logger(INSTRUMENTATION_NAME),
        GenAiMetrics(meter_provider.get_meter(INSTRUMENTATION_NAME)),
        capture_message_content=config.capture_message_content,
    )
    adapters = activate_adapters(recorder)
    logger.info("Telemetry adapters: %s", ", ".join(adapters) or "none")
    check_destination(config, adapters.values())
    state = get_global_state()
    state.messages = MessageTelemetry(Pseudonymizer(config.pseudonymization_key.get_secret_value()))
    state.runs = RunTelemetry(recorder)
    state.plans = PlanTelemetry(recorder)
    state.tools = ToolTelemetry(recorder)
    state.started = Started(config, tracer_provider, meter_provider, logger_provider, recorder, adapters)


def instrument_fastapi(app: Any, **options: Any) -> Any:
    """The application's FastAPI app (NiceGUI's included), right after it is built: every request
    becomes a server span, the root of its trace. `options`: those of the OpenTelemetry FastAPI
    instrumentation (excluded_urls, exclude_spans...). An app not given here has no server span.
    Raises TelemetryConfigurationError, telemetry on, when the package was installed without its fastapi extra."""
    started = get_global_state().started
    if started is None:
        return app
    if not _installed(FASTAPI_INSTRUMENTATION):
        raise TelemetryConfigurationError(
            "instrument_fastapi() needs the package's fastapi extra: install ohmnicall[fastapi]"
        )
    # Imported here: the fastapi extra's instrumentation imports FastAPI, the application's dependency.
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=started.tracer_provider, meter_provider=started.meter_provider, **options
    )
    return app
