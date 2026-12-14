#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Pytest fixtures for the application's tests, registered by the package's pytest plugin (pytest_plugin.py) when the
application's pytest configuration turns them on (`ohmnicall_setup = true`).

The package is set up once, before the first test, as the application starts, with in-memory exporters in place of
OTLP; OpenTelemetry's providers are set once per process, as in production, so a library's tracer taken at import
(the MCP SDK's) records into them. After each test, the package's state is put back as setup() left it. The
`ohmnicall_telemetry` fixture gives what a test recorded; `ohmnicall_config` and `ohmnicall_error_classes` give what
setup() starts with: the application's conftest.py redefines them.

A test of the package not set up asks for `ohmnicall_without_setup`: as OpenTelemetry's TestBase does, its global
providers are unset around the test, and the package's state is the one before the session's setup(); afterwards,
the session's providers and state are put back.

This file is the only one that sets the package's state (core/state.py) outside setup(). It needs pytest and
opentelemetry-test-utils (the `testing` extra), development dependencies: it cannot be imported in production."""

# pyright: reportPrivateUsage=false

import importlib.util
import logging
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import pytest
from opentelemetry import metrics, trace
from opentelemetry.logs import LogRecord, get_logger_provider, set_logger_provider
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor, InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.test.globals_test import reset_logging_globals, reset_metrics_globals, reset_trace_globals
from pydantic import HttpUrl, SecretStr

from .core.conventions import ERROR_TYPE, ErrorType, EventName
from .core.correlation.pseudonymize import Pseudonym, Pseudonymizer
from .core.setup import TelemetryConfig, setup, startup
from .core.setup.config import DISABLE_HINT, sdk_disabled
from .core.state import PackageState, get_global_state, get_recorder, set_global_state

# The key of the tests' configuration (ohmnicall_config).
PSEUDONYMIZATION_KEY = "test-key"
# pytest's exit code for a test session it cannot run as configured.
USAGE = pytest.ExitCode.USAGE_ERROR
# Nothing leaves the tests: OpenTelemetry builds no exporter, the fixture adds its in-memory ones.
NO_EXPORTER = {"OTEL_TRACES_EXPORTER": "none", "OTEL_METRICS_EXPORTER": "none", "OTEL_LOGS_EXPORTER": "none"}
# Never contacted: OpenTelemetry builds no OTLP exporter.
UNUSED_ENDPOINT = HttpUrl("http://localhost:4318")


class TelemetryCapture:
    """What the package recorded during the test, kept in memory: the spans, the OTLP log records (the summary
    events, the package's own problems) and the metrics, with the providers setup() had OpenTelemetry build, and
    the pseudonyms the session's key gives."""

    def __init__(
        self,
        tracer_provider: TracerProvider,
        meter_provider: MeterProvider,
        logger_provider: LoggerProvider,
        pseudonymizer: Pseudonymizer,
    ) -> None:
        self._pseudonymizer = pseudonymizer
        self.tracer_provider = tracer_provider
        self.meter_provider = meter_provider
        self.logger_provider = logger_provider
        self.spans = InMemorySpanExporter()
        self.logs = InMemoryLogRecordExporter()
        self.metrics = InMemoryMetricReader()
        tracer_provider.add_span_processor(SimpleSpanProcessor(self.spans))
        logger_provider.add_log_record_processor(SimpleLogRecordProcessor(self.logs))
        meter_provider.add_metric_reader(self.metrics)

    def user_pseudonym(self, raw_user_id: str) -> Pseudonym:
        """The pseudonym the package records for that user (user.id, the proxy's user header)."""
        return self._pseudonymizer.user(raw_user_id)

    def session_pseudonym(self, raw_session_id: str) -> Pseudonym:
        """The pseudonym the package records for that session (session.id, the proxy's session header)."""
        return self._pseudonymizer.session(raw_session_id)

    def span_list(self) -> list[ReadableSpan]:
        """The finished spans, in the order they ended."""
        return list(self.spans.get_finished_spans())

    def summaries(self, event_name: str = EventName.AGENT_RUN_SUMMARY) -> list[LogRecord]:
        """The log records of one event: the run summaries unless another is named."""
        return [item.log_record for item in self.logs.get_finished_logs() if item.log_record.event_name == event_name]

    def exports_to_memory_only(self) -> bool:
        """Every exporter of the providers is in memory: a test run never reaches the collector. OpenTelemetry lists
        them in private attributes only; its metric readers, those of the process."""
        span_processors = self.tracer_provider._active_span_processor._span_processors
        log_processors = self.logger_provider._multi_log_record_processor._log_record_processors
        return (
            not any(isinstance(processor, BatchSpanProcessor) for processor in span_processors)
            and all(
                isinstance(processor.span_exporter, InMemorySpanExporter)
                for processor in span_processors
                if isinstance(processor, SimpleSpanProcessor)
            )
            and not any(isinstance(processor, BatchLogRecordProcessor) for processor in log_processors)
            and all(
                isinstance(processor._exporter, InMemoryLogRecordExporter)
                for processor in log_processors
                if isinstance(processor, SimpleLogRecordProcessor)
            )
            and all(isinstance(reader, InMemoryMetricReader) for reader in MeterProvider._all_metric_readers)
        )

    def check_all_closed(self) -> bool:
        """No span or run the package still holds, and none it had to end (abandoned): each one ended by its code and
        its state freed, a cancelled stream's too."""
        recorder = get_recorder()
        if recorder is not None and (recorder._open_spans or recorder._runs):
            return False
        if any(span.attributes.get(ERROR_TYPE) == ErrorType.ABANDONED for span in self.span_list() if span.attributes):
            return False
        if importlib.util.find_spec("agents") is not None:
            from .openai_agents import processor

            return not processor._stamps and not processor._span_stamps and not processor._joined
        return True

    def clear(self) -> None:
        """Forgets the spans and log records recorded so far (metrics add up over the session)."""
        self.spans.clear()
        self.logs.clear()


class PackageSnapshot(NamedTuple):
    """The package's state (core/state.py) and the handlers of its own loggers, which setup() changes."""

    state: PackageState
    handlers: dict[str, list[logging.Handler]]


def _snapshot() -> PackageSnapshot:
    """The package's state as it is now, a copy."""
    handlers = {name: list(logging.getLogger(name).handlers) for name in startup.FORWARDED_LOGGERS}
    return PackageSnapshot(get_global_state().copy(), handlers)


def _put(snapshot: PackageSnapshot) -> None:
    set_global_state(snapshot.state)
    for name, handlers in snapshot.handlers.items():
        logging.getLogger(name).handlers = handlers


@contextmanager
def _package_state_as(snapshot: PackageSnapshot) -> Generator[None]:
    """The package's state set to a copy of the snapshot's in the block, the current one put back after it."""
    current = PackageSnapshot(
        get_global_state(), {name: logging.getLogger(name).handlers for name in startup.FORWARDED_LOGGERS}
    )
    _put(PackageSnapshot(snapshot.state.copy(), {name: list(handlers) for name, handlers in snapshot.handlers.items()}))
    try:
        yield
    finally:
        _put(current)


def _reset_opentelemetry_globals() -> None:
    reset_trace_globals()
    reset_metrics_globals()
    reset_logging_globals()


def _remove_sdk_trace_processors() -> None:
    """openai-agents without trace processors, when it is installed: never its default export to OpenAI's platform."""
    if importlib.util.find_spec("agents") is not None:
        from agents.tracing import set_trace_processors

        set_trace_processors([])


@pytest.fixture(scope="session")
def ohmnicall_config() -> TelemetryConfig:
    """The configuration setup() starts the session with, without content. The application's
    conftest.py redefines this fixture, under the same name, for another one:
    `ohmnicall_config.model_copy(update={"capture_message_content": True})`."""
    return TelemetryConfig(
        otlp_endpoint=UNUSED_ENDPOINT,
        pseudonymization_key=SecretStr(PSEUDONYMIZATION_KEY),
        capture_message_content=False,
    )


@pytest.fixture(scope="session")
def ohmnicall_error_classes() -> Mapping[ErrorType, Sequence[type[Exception]]]:
    """The application's table setup() starts the session with (`setup(error_classes=...)`), empty.
    The application's conftest.py redefines this fixture, under the same name, with its own table."""
    return {}


@pytest.fixture(scope="session")
def _ohmnicall_state_before_setup() -> PackageSnapshot:
    """The package's state before the session's setup(), as in a new process."""
    return _snapshot()


@pytest.fixture(scope="session", autouse=True)
def _ohmnicall_session(
    _ohmnicall_state_before_setup: PackageSnapshot,
    ohmnicall_config: TelemetryConfig,
    ohmnicall_error_classes: Mapping[ErrorType, Sequence[type[Exception]]],
) -> Iterator[TelemetryCapture]:
    """setup() once, before the first test, as the application starts. The variables it sets are put back after
    the session."""
    if sdk_disabled():
        pytest.exit(f"ohmnicall.pytest_fixtures: {DISABLE_HINT} turns the telemetry off: its tests cannot run.", USAGE)
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        pytest.exit(
            "ohmnicall.pytest_fixtures: OpenTelemetry was set up before the tests: its exporters would send.", USAGE
        )
    with pytest.MonkeyPatch.context() as environment:
        for name, value in NO_EXPORTER.items():
            environment.setenv(name, value)
        setup(ohmnicall_config, error_classes=ohmnicall_error_classes)
        # The providers setup() had OpenTelemetry build, global.
        match trace.get_tracer_provider(), metrics.get_meter_provider(), get_logger_provider():
            case (
                TracerProvider() as tracer_provider,
                MeterProvider() as meter_provider,
                LoggerProvider() as logger_provider,
            ):
                pseudonymizer = Pseudonymizer(ohmnicall_config.pseudonymization_key.get_secret_value())
                yield TelemetryCapture(tracer_provider, meter_provider, logger_provider, pseudonymizer)
            case _:
                pytest.exit("ohmnicall.pytest_fixtures: the package did not start.", USAGE)


@pytest.fixture(autouse=True)
def _ohmnicall_set_up_state(_ohmnicall_session: TelemetryCapture) -> Iterator[None]:
    """Each test on a copy of the package's state as setup() left it, put back after the test."""
    with _package_state_as(_snapshot()):
        yield


@pytest.fixture
def ohmnicall_telemetry(_ohmnicall_session: TelemetryCapture) -> TelemetryCapture:
    """What this test recorded: the capture is cleared before it."""
    _ohmnicall_session.clear()
    return _ohmnicall_session


@pytest.fixture
def ohmnicall_without_setup(
    _ohmnicall_session: TelemetryCapture,
    _ohmnicall_state_before_setup: PackageSnapshot,
) -> Iterator[None]:
    """The package not set up, for this test, as in a new process: OpenTelemetry's global providers unset (its test
    utilities), the package's state the one before the session's setup(), openai-agents without trace processors (a
    test never sends to OpenAI's platform). The test may call setup() itself. Afterwards, the session's providers
    and state are put back. A library's tracer first used during the test stays on the test's providers."""
    recorder = get_recorder()
    with _package_state_as(_ohmnicall_state_before_setup):
        _reset_opentelemetry_globals()
        _remove_sdk_trace_processors()
        yield
        _reset_opentelemetry_globals()
    trace.set_tracer_provider(_ohmnicall_session.tracer_provider)
    metrics.set_meter_provider(_ohmnicall_session.meter_provider)
    set_logger_provider(_ohmnicall_session.logger_provider)
    if recorder is not None:
        startup.activate_adapters(recorder)
