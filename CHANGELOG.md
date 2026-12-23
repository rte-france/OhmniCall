# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.3] - 2026-12-23

### Added

- **`tool.result.size`: the characters of a tool's result**, on the `tool_call` span and in its summary event, to
  compare what the tools give the model to read. Measured with the content off too.
- **`tool.duration_s`: the seconds a tool call took**, in its summary event: the distribution of the durations per
  user or session, which the metrics never have as labels.

### Fixed

- **A Pydantic AI `ToolReturn`'s metadata are no longer in the content**: the model does not read them.

## [0.2.2] - 2026-12-22

### Fixed

- **A Pydantic AI MCP tool call is counted once.** Since FastMCP 4.2, Pydantic AI's MCP client marks spans of its
  own as tool calls, beside the package's: `setup()` disables them (FastMCP's `telemetry_mode` setting), unless the
  application chose a mode, with `FASTMCP_TELEMETRY_MODE` for example.

## [0.2.1] - 2026-12-18

### Changed

- **The README and the getting-started guide install the package from PyPI** (`uv add "ohmnicall[openai-agents]"`),
  and the README's links work on the package's PyPI page.

## [0.2.0] - 2026-12-18

### Added

- **`exception.type`: the Python class of the exception behind a failure**, on the failed span and in the summary
  events, beside `error.type`. It names the classes to list in `setup(error_classes=...)`.
- **A check of the spans against the convention**: `ohmnicall_telemetry.deviations()` in the application's tests,
  `ohmnicall.conformity` in a program that reads traces.

### Changed

- **A run's outcome follows one rule.** A failed run takes the type of the exception that leaves `run()`, never
  that of an error handled inside it; with openai-agents, a span fails only when the SDK fails it; an interrupted
  run no longer has an OpenTelemetry error status. More runs are `_OTHER`: list the application's exception
  classes in `setup(error_classes=...)`.
- **More errors have a precise type**: a provider's context-length and content-filter codes, HTTP 402, 409 and
  413, an answer the OpenAI client cannot read, Python's `ConnectionError`, a group of exceptions of one type.
- **What an application may have to change**: `ohmnicall.core` is now `ohmnicall._core`, as it never was a public
  interface (the convention's names still come from `from ohmnicall import conventions`); `plan()` takes the list
  of the steps' texts only; `@traced_tool` refuses a generator function; with openai-agents,
  `gen_ai.request.model` is the name sent to the API (`gpt-4.1` for `openai/gpt-4.1`); an agent's name is recorded
  in ASCII, accents removed; the fingerprint of a method's calls leaves `self` out; the package requires wrapt 2.4
  and packaging 24 or later.

### Fixed

- **Runs and spans that were lost are recorded**: an openai-agents run resumed after an approval or started inside
  the SDK's `trace()`, background work started from a run, a `run()` after one that another task closed, and the
  spans still open when the application stops.
- **What waits or is cut short is no longer an error**: a tool call the user stops, a Pydantic AI tool call that
  waits for an approval or is deferred, a Pydantic AI run the application cancels, an error a tool handles.
- **A failure is no longer a success**: a model call made with the OpenAI SDK alone that the client hands back
  without raising (a `failed` or `incomplete` answer, an `error` event, the token limit reached before any output).
- **Missing content and names are recorded**: the tool calls and the answers of a streamed Chat Completions call,
  the question of a failed Pydantic AI model call, the model name of each openai-agents call, the server of a
  failed MCP call, the model and the request sizes of a model call cut short.
- **No exception text reaches the backend**: a failed span's status description is the exception's class name, and
  a start refused for a forbidden destination no longer sends logs to it.
- **The package no longer disturbs the application**: it no longer empties an iterator or a generator it is given,
  no longer raises on a value it cannot record (a rank, a step index, arguments it cannot serialize), no longer
  blocks on a stream released unread, and starts beside an application's own `agents` package.
- **A message a test reports no longer follows the tests after it**, with the package's pytest fixtures.

## [0.1.0] - 2026-12-14

### Added

- **Shared OpenTelemetry instrumentation for LLM agent applications.** Traces, metrics and logs following a single
  [convention](docs/convention.md), sent over OTLP/HTTP to a collector, with OpenTelemetry configured from its standard `OTEL_*` variables: one summary event per run, model call and tool
  call, the shape of each model request, and the plan the application reports. Requires OpenTelemetry 1.46.1 (instrumentations 0.67b1), whose logs API is stable.
- **openai-agents, Pydantic AI and the OpenAI SDK alone**, one extra each. Each library's module has its `run`:
  `ohmnicall.openai.run(name)` marks each message of an application with the OpenAI SDK alone, its name being the
  run's agent; `ohmnicall.openai_agents.run()` and `ohmnicall.pydantic_ai.run()`, without a name, enclose every
  library run and the code around it (retries, a time limit, runs in a row, an error after the agent): one run per
  call, the library's agents kept. A library run, or with the OpenAI SDK alone a model call, outside `run()` is not recorded: a `telemetry.issue`
  warning says where to put it.
- **Error types, the same with every SDK.** `error.type` takes a value of `ErrorType`: the package classifies the
  exceptions it knows (timeouts, rate limits, unavailable services, context length, refused requests, filtered
  content), the application lists its own in `setup(error_classes=...)`, first; `_OTHER` when nothing classifies a
  run's error. openai-agents keeps its errors' texts on its spans, none without sensitive data: the package reads
  the exception the SDK is raising when it ends a failed span, then its fixed messages and exceptions' texts (time
  limits, refusals, guardrails, a tool not found); a model call it cancels at its time limit is a `timeout`. A Pydantic AI run cut by its own `timeout=` is a
  `timeout`, not an interruption; its model call failing before any output carries its type, streamed or not. What LiteLLM's proxy says comes before the exception's class, whatever the provider behind it:
  the exception its message names (context window, content policy; it sends the HTTP status as the code), a spent
  budget (`rate_limited`), its time limit (HTTP 408, `timeout`). LiteLLM's SDK's 502 and 503, which derive from the
  OpenAI client's unclassified `APIStatusError`, are `unavailable`. The transport errors of `httpx` and `httpx2`, which
  the MCP SDK, the OpenAI client and many tools use: a time limit is `timeout`, a network failure or a dropped
  connection `unavailable`. An HTTP error response kept on an exception (`HTTPStatusError`): 408 `timeout`, 429
  `rate_limited`, 500, 502, 503 and 504 `unavailable`. An MCP error's code (MCP SDK 2): the connection closed
  `unavailable`, its time limit `timeout`, arguments the server refuses `invalid_parameters`; with openai-agents, on the
  tool call too, though the SDK turns the error into a text for the model (`instrument_mcp_server`). These rules and openai-agents' words are lists in
  `core/errors/rules.py`, each with the version it was checked against. Only an exception leaving a run fails it, or the
  application's report: errors handled inside `run` leave the run `ok`. A span its code never ended is ended by the package, `abandoned`, in error, once what
  opened it is done: an openai-agents span when its SDK trace ends, as OpenTelemetry's openai-agents instrumentation
  does, the package's own spans when their run ends, any span when the application stops.
- **A run the user stops is `interrupted`.** The SDKs end a cancelled run like a finished one: in `run()`, the
  cancellation that leaves it tells it; without one, the last library run in it decides (a stream left before its
  end, or `mark_interrupted(result)` with openai-agents; a later run that succeeds clears it).
- **Names fit for queries.** The package records an MCP server's name lowercase, without Latin accents, each run of
  other characters than letters, digits, `_` and `-` as one `_` (`PyPowsybl MCP Server` -> `pypowsybl_mcp_server`),
  whatever the name a user gives a server; a tool's name in `tool.qualified_name` the same way, its case kept
  (`gen_ai.tool.name` keeps the raw name). `service.name` and `service.namespace`, which OpenTelemetry sets, are
  checked at start-up: a name the rule would change is a `telemetry.issue` warning (`service.name` may join its parts
  with dots, as in `chat2grid.app`).
- **`telemetry.tool_failed(error_type)`** for a tool that answers its failure to the model as text, without raising:
  the call is recorded failed, with its type; called just before raising a generic exception, its type wins over
  the exception's. **`telemetry.run_failed(error_type)`** for an answer the application
  cannot use, handled without raising: the run is recorded failed, with its type.
- **The verdict on a message's plan, computed once at the end of the run**: `plan.status` (`respected` or
  `anomalous`), `plan.anomalies`, `plan.count` and `plan.planner`, on `agent_run` and in its summary, so that
  dashboards count plans without judging them again; `plan.plans` and `plan.marks` stay for the detail.
- **`telemetry.plan(steps, agent_name)`**: the agent that created the plan is named by the application
  (`plan.planner`), wherever the plan is reported, the planner's run ended or not.
- **`telemetry.step_cancelled(i)`** for a plan step the agent gives up, beside `telemetry.step_done(i)`: each mark of
  a step has a status, `done` or `cancelled` (`plan.step_mark_status`, `status` in `plan.marks`), so that a step
  given up is not taken for a step forgotten.
- **`telemetry.instrument_fastapi(app, ...)`, the only way a FastAPI app (NiceGUI's included) is instrumented**: its
  options (`excluded_urls`, `exclude_spans`) apply whether the app's class was imported before `setup()` or after it.
  Its instrumentation comes with the `fastapi` extra, not the base install; without it, the call stops the start and
  names the extra.
- **Test fixture pseudonyms**: `ohmnicall_telemetry.user_pseudonym()` and `session_pseudonym()` give what the package
  records for a raw identifier, with the session's key; the application's tests need nothing from `ohmnicall.core`.
- **Two message contexts**: `telemetry.user_turn_context(user_id, session_id, turn_index)` for a turn of a user's
  conversation, every argument required and the rank starting at 1; `telemetry.background_turn_context(user_id,
  session_id=None)` for work no user is waiting for (`trace.origin = background`), without a rank, its session only
  if it follows one; its runs start a trace of their own, linked to the span open where it is called (the turn that
  started the work), the application's other context variables left as they are.
- **Misuses reported as `telemetry.issue` warnings**: a run outside a message's context, a user's turn ranked below 1, a library run or a model
  call outside `run()`, a second run for the same message (the agent run again outside `run()`), a model call the package does not measure, a traced tool outside
  any run, and `plan`, `step_done`, `step_cancelled`, `tool_failed` or `run_failed` out of place.
- **The package's own logs always reach the collector**: its `telemetry.issue` warnings and its start-up line
  (`Telemetry adapters: …`) leave through OpenTelemetry's Logs API, whatever the application does with Python's
  `logging` (levels, `logging.disable`, `dictConfig`); they are also written to the `ohmnicall` logger, at INFO, for the
  console. The application's logs never leave.
- **Everything in a run under its step.** The package's spans are the current OpenTelemetry span while they are
  open: a library's spans, a tool's HTTP calls and the MCP SDK's `tools/call` spans hang under their `tool_call`,
  guardrail or `mcp_list_tools`, in the run's trace, even with no web request around the run.
- **A tool the application retries is one call.** Whatever retries a `@traced_tool` function, above or below it, the
  tool call's last attempt decides its status: an attempt that succeeds after a failed one leaves it `ok`.
- **openai-agents: the SDK's own spans** (its sandbox's file reads and commands…) are kept as `custom.<name>`, with
  their status: one that fails while the run goes on (a command's exit code goes back to the model) leaves the run `ok`.
- **openai-agents: the application's own model objects on its agents.** `instrument_agents` on the
  functions that build agents, or `instrument_model(m)`, instruments a `Model` object put on an agent (`LitellmModel`…):
  its requests are measured and carry the call's context for a LiteLLM proxy, as with `instrument_model_provider`.
  The provider and the models stay the application's own objects, as OpenTelemetry's instrumentations leave them:
  their methods are wrapped in place, so their type, their attributes and their other methods are unchanged.
- **Private by default.** User and session identifiers pseudonymized at the source; conversation content written only
  when `TELEMETRY_CAPTURE_MESSAGE_CONTENT=true` (required, `true` or `false`), every span marked `message_content.captured`
  with that value, for the collector to send the application's traces to the content tool; the content in compact JSON
  (pydantic_core), the pydantic models and dataclasses a tool takes or returns structured, any other unknown object as
  its str; telemetry sent to the OTLP endpoint only, and never by an SDK to its own platform
  (openai-agents to OpenAI's), with telemetry on or off. The application's own logs never leave: only the package's and
  OpenTelemetry's.
- **A wrong configuration stops the start.** `setup()` (its `error_classes` table included), the `instrument_*`
  functions and `@traced_tool` validate their arguments with pydantic: a wrong one raises `ValidationError` at
  start-up, telemetry on or off. The functions called for each message never raise: they record what they are given.
  The package's settings are read with pydantic-settings: every missing or wrong one is named at once, the collector's
  endpoint must be an `http` or `https` URL; `TelemetryConfig`, which tests and scripts build, is validated the same way.
- **One error type per failure.** A failed model call, the agent that made it and its run carry the same `error.type`,
  read from the exception, whatever client the openai-agents model provider builds. A model call the SDK retries
  with success leaves its agent and its run ok: the failed attempt keeps its error on its own span. The agent's span
  fails with its run, with the same type: where the SDK fails only its turn, or wraps a tool's exception.
- **The model requested, always.** `gen_ai.request.model` is the model the application requested, read before the call,
  never the name a response gives (a dated version): a failed call keeps it, and an openai-agents agent without a
  model gets the SDK's default it is sent with. Omitted when unknown, as the GenAI convention requires.
- **Costs behind a LiteLLM proxy.** Each model call carries its context in HTTP headers, which LiteLLM stores with the
  call's cost.
- **Pytest fixtures for the application's tests.** A pytest plugin, turned on with `ohmnicall_setup = true` in the pytest
  configuration (the `testing` extra), sets the package up once, as at start-up, with in-memory exporters and the
  application's `ohmnicall_error_classes`, and puts its state back after each test; `ohmnicall_telemetry` gives the
  spans, summary events and metrics a test recorded, `ohmnicall_without_setup` the package not set up for a test. The guide lists the
  integration tests to write.
- **Integration guides** for developers and coding agents: [docs/guides/](docs/guides/getting-started.md) and
  [AGENTS.md](AGENTS.md).
