#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""What runs at start-up: setup() checks where the telemetry may go, then starts it, once, and keeps its state."""

import atexit
import logging
from collections.abc import Mapping, Sequence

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
from ..dependencies import OPENAI_AGENTS, PYDANTIC_AI, dependency_status
from ..errors.classes import configure
from ..logger import logger
from ..names import application_name_problems
from ..recording import Recorder
from ..recording.content_marker import ContentMarkerSpanProcessor
from ..recording.mcp_compat import McpClientSpanProcessor
from ..recording.metrics import GenAiMetrics
from ..state import Started, get_global_state
from .config import DISABLE_HINT, TelemetryConfig, TelemetryConfigurationError, sdk_disabled
from .egress import TelemetryDestinationError, check_destinations, host_of
from .fastapi_instrumentation import disable_fastapi_auto_instrumentation
from .fastmcp_instrumentation import disable_fastmcp_spans

# The Python loggers sent over OTLP: OpenTelemetry's, never the application's. The package's own logs go through
# OpenTelemetry's Logs API (_core/logger.py), whatever the application does with Python's logging.
FORWARDED_LOGGERS = ("opentelemetry",)


def is_telemetry_started() -> bool:
    """Whether setup() started the telemetry: false before it, and when the telemetry is off."""
    return get_global_state().started is not None


def activate_adapters(recorder: Recorder) -> tuple[str, ...]:
    """The adapter of each usable SDK, activated: their names. An SDK installed but not usable (in a version its
    extra does not allow, or hidden by a module of its name) is a telemetry issue."""
    openai_agents, pydantic_ai = dependency_status(OPENAI_AGENTS), dependency_status(PYDANTIC_AI)
    for status in (openai_agents, pydantic_ai):
        if status.problem is not None:
            logger.issue("%s not instrumented: %s", status.dependency.extra, status.problem)
    adapters: list[str] = []
    if openai_agents.is_usable:
        from ...openai_agents.activation import activate

        activate(recorder)
        adapters.append("openai-agents")
    if pydantic_ai.is_usable:
        from ...pydantic_ai.activation import activate as activate_pydantic_ai

        activate_pydantic_ai()
        adapters.append("pydantic-ai")
    return tuple(adapters)


def remove_sdk_exports() -> None:
    """Remove the SDKs' default exports to their platforms (openai-agents: OpenAI's), whatever the SDK's version:
    with the telemetry off, and in tests."""
    if dependency_status(OPENAI_AGENTS).is_importable:
        from agents.tracing import set_trace_processors

        set_trace_processors([])


def check_destination(config: TelemetryConfig) -> None:
    """Refuse to start rather than let telemetry leave for another host than the collector's:
    TelemetryDestinationError, logged first. setup() calls it before OpenTelemetry builds its exporters."""
    try:
        endpoint = str(config.otlp_endpoint)
        check_destinations([endpoint], {host_of(endpoint)})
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
    the package's own classification (_core/errors/).
    Raises pydantic's ValidationError on a wrong argument, telemetry on or off, and TelemetryConfigurationError
    (logged first) when telemetry is on but cannot run."""
    if get_global_state().started is not None:
        logger.debug("telemetry already set up: setup() ignored")
        return
    logger.console.setLevel(logging.INFO)  # the package's information is shown, as its problems
    configure(error_classes or {})
    try:
        if config is None:
            if sdk_disabled():
                # The console only: no logger provider is set up.
                logger.warning("Telemetry disabled (%s): nothing is recorded.", DISABLE_HINT)
                remove_sdk_exports()
                return
            config = TelemetryConfig.from_env()
        # Before OpenTelemetry builds its exporters: a refused start leaves nothing queued for a forbidden host.
        check_destination(config)
        initialize(swallow_exceptions=False)
        disable_fastapi_auto_instrumentation()
        tracer_provider, meter_provider, logger_provider = _sdk_providers()
        _send_opentelemetry_logs(logger_provider)
        get_global_state().own_logger = logger_provider.get_logger(INSTRUMENTATION_NAME)
    except TelemetryConfigurationError as error:
        logger.critical("%s", error)
        raise

    for problem in application_name_problems(tracer_provider.resource.attributes):
        logger.issue("%s", problem)
    disable_fastmcp_spans()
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
    state = get_global_state()
    state.messages = MessageTelemetry(Pseudonymizer(config.pseudonymization_key.get_secret_value()))
    state.runs = RunTelemetry(recorder)
    state.plans = PlanTelemetry(recorder)
    state.tools = ToolTelemetry(recorder)
    state.started = Started(config, tracer_provider, meter_provider, logger_provider, recorder, adapters)
    # At exit, the spans still open are ended abandoned, whatever the SDK: registered after OpenTelemetry's
    # providers, it runs before their own shutdown (atexit's last in, first out), which exports them.
    atexit.register(recorder.shutdown)
