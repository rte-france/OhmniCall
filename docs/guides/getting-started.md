# Getting started

How to add ohmnicall to an LLM agent application. Read this page first, then the guide of the SDK the application uses:

| The application uses | Guide | Extra to install |
|---|---|---|
| openai-agents | [openai-agents.md](openai-agents.md) | `openai-agents` |
| Pydantic AI | [pydantic-ai.md](pydantic-ai.md) | `pydantic-ai` |
| the OpenAI SDK alone (`OpenAI` / `AsyncOpenAI`, no agent framework) | [openai.md](openai.md) | `openai` |

An application built on FastAPI (NiceGUI included) adds the `fastapi` extra, for `instrument_fastapi`: `ohmnicall[pydantic-ai,fastapi]`.

Use one of these SDKs per application. Combining two is not recommended: see [several-sdks.md](several-sdks.md).

The package never changes what the application does. Each function either records and returns nothing, or returns what it is given, enriched. Without `setup()`, or with `OTEL_SDK_DISABLED=true`, every function does nothing.

## Before you start

Check that the application works before adding anything, to tell later what the package changed:

1. Install it as its README says, run its tests and its linter, and note the result (what passes, what already fails).
2. When the application can run here (its README gives a way, the services it calls are reachable), start it and send it one real request that calls a model: this checks its environment. A coding agent starts it without opening its `.env`, and asks a person for any variable the application reports missing. When it cannot run here, say so: the tests are the reference, and a person checks the running application.
3. If a step fails, stop and report it: the package is added to an application that works.

At the end, the same tests pass, and with `OTEL_SDK_DISABLED=true` the application behaves as at the start.

## Requirements

An application instrumented with the package:

- **calls its models through the LiteLLM proxy only**, never a provider directly: the costs per user, session and agent come from the proxy;
- **uses a LiteLLM virtual key of its own**, never one shared with another application: the proxy keeps each application's costs apart by its key;
- **has no telemetry of its own**: remove its OpenTelemetry setup (tracer, meter or logger providers, exporters, span processors, instrumentations it calls itself) and any other tracing vendor (Logfire, LangSmith, the Langfuse SDK, openai-agents' default exporter…). `setup()` configures OpenTelemetry; providers set before it stop the application at startup (`another tool set its providers first`), a setup run after it takes the telemetry away from the package;
- sends its telemetry to the collector only, the OTLP endpoint of its settings, never to a vendor or an SDK's platform (OpenAI's…); `setup()` removes the SDKs' own exports, with telemetry on or off, so every entry point calls it, scripts included. An entry point left uninstrumented on purpose (a one-off script) may instead set openai-agents' `RunConfig(tracing_disabled=True)`: nothing leaves either, and it does not depend on the package. Pydantic AI and the OpenAI SDK export nothing by default: such an entry point has nothing to turn off;
- leaves its SDK's tracing on in every instrumented entry point (no `OPENAI_AGENTS_DISABLE_TRACING`, no `tracing_disabled=True`): a call the SDK does not report is missing from the dashboards;
- calls `setup()` once, at startup, before building agents and clients;
- reports every message with `telemetry.user_turn_context(...)` or `telemetry.background_turn_context(...)`, with raw identifiers; `PSEUDONYMIZATION_KEY` comes from a secret, never from the code.

The application is instrumented as it is: the package's calls are added, its own telemetry removed, nothing else. The dashboards work best when the application also:

- puts no identifier, date or user text in an agent, run or tool name or any label: one value per message multiplies the metric series;
- names the model of every model call, on each agent or client call, scripts included, instead of leaving it to a default: a default may be set by the SDK, by the application's code or configuration, or behind an alias of the LiteLLM proxy, and nobody reading the code knows which model answers; the dashboards then show the default the package can read, or no model at all;
- lists the exception classes it can name in `setup(error_classes=...)` ([Type errors](#type-errors)).

Where it does not, leave its code as it is and report each case with its effect on the dashboards: the application's developers decide whether to change it.

A coding agent instrumenting the application never opens `.env` files or any other file holding secrets (API keys, passwords, tokens): it lists the variables to add, each with its value when that value is no secret, and a person fills them in. New variables are documented where the application already documents its configuration: first find how it loads it, without opening `.env` (its README, often a `cp .env.example .env` step; its settings code; its deployment files), then add them there, with placeholder values. Never add a mechanism the application does not use, such as a `.env.template` it does not have.

Change the application as little as possible. When a requirement would change what the application does (a code path it relies on), or would take more than adding the package's calls (restructuring how it builds its agents, models or runs), leave that code as it is and report it: a person decides. A large change usually means the package lacks a function (`instrument_agents`, for example, serves agents whose models the application builds): the package adapts, not the application.

## Install the package

In the application's directory, with the extra of its SDK:

```bash
uv add "ohmnicall[openai-agents]"
# or, with pip
pip install "ohmnicall[openai-agents]"
```

An application installed with `uv pip install -e .` adds `"ohmnicall[openai-agents]"` to the `dependencies` of its `pyproject.toml` instead, then runs `uv pip install -e .` again. While the package is in 0.x versions, a minor release may ask the application for changes, which the changelog lists: a range such as `>=0.2,<0.3` keeps the application on one minor release until it chooses to move. Python 3.12 or later.

## Configure it

`setup()` reads its settings from environment variables. OpenTelemetry configures itself from its standard `OTEL_*` variables, as its auto-instrumentation does: providers, exporters, resource, and every OpenTelemetry instrumentation installed in the application (httpx, logging…; `OTEL_PYTHON_DISABLED_INSTRUMENTATIONS` leaves some out).

`OTEL_SDK_DISABLED`, OpenTelemetry's standard switch:

| Value | Behavior |
|---|---|
| `true` | the package does not start: a warning in the logs, the application runs without telemetry, and no SDK sends its own to its platform (openai-agents to OpenAI's) |
| unset or any other value | the package starts; if a required setting is missing or wrong, it logs every one and the application stops |

Required:

| Variable | Example | Purpose |
|---|---|---|
| `OTEL_SERVICE_NAME` | `chat2grid.app` | the application's component |
| `OTEL_RESOURCE_ATTRIBUTES` with `service.namespace` | `service.namespace=chat2grid` | the application |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://alloy:4318` | the collector, the only destination allowed for telemetry: an `http` or `https` URL |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` | the package ships the OTLP/HTTP exporter only |
| `PSEUDONYMIZATION_KEY` | a secret key | the HMAC key of user and session pseudonyms |
| `TELEMETRY_CAPTURE_MESSAGE_CONTENT` | `false` | write the conversation content (prompts, answers, tool arguments and results): `true` or `false`, never left out, so that no application captures or skips it by mistake |

Optional:

| Variable | Default | Purpose |
|---|---|---|
| `service.version`, `deployment.environment.name` in `OTEL_RESOURCE_ATTRIBUTES` | none | the version and the environment (`service.namespace=chat2grid,service.version=1.7.9,deployment.environment.name=…`) |

The other standard `OTEL_*` variables (batch size, attribute length, sampler…) keep OpenTelemetry's defaults unless the application sets them; changing them changes what the dashboards show.

## Start it

```python
import ohmnicall as telemetry

telemetry.setup()  # once, at startup, before building agents and clients
```

- `setup()` activates the adapter of each SDK installed in a version its extra allows. An SDK in another version, or hidden by a module of the same name (an application's own `agents` package), gets no adapter and logs a `telemetry.issue` warning that says why. The log line `Telemetry adapters: …` lists them, in Loki, and in the console where the application shows Python's logs (logger `ohmnicall`, level INFO). Later calls are ignored.
- Telemetry may leave for the OTLP endpoint only. Another destination configured (another OTLP endpoint, a vendor's token such as `LOGFIRE_TOKEN`) stops the application at startup, before anything is sent, with the reason in the console. `setup()` removes openai-agents' default exporter.
- With FastMCP installed (Pydantic AI's MCP client), `setup()` disables FastMCP's own spans, which would count each MCP tool call twice; the trace still goes on to the MCP server. An application that wants them, for a FastMCP server it hosts for example, sets `FASTMCP_TELEMETRY_MODE=native`.

With FastAPI (NiceGUI included), install the `fastapi` extra and instrument the app right after creating it: each HTTP request becomes the root span of its trace. This call is the only way the app is instrumented, before or after `setup()`: an app not given to it has no HTTP span. NiceGUI's user interface events (a chat message sent, a button clicked) come through its websocket, which the instrumentation sees as one request lasting as long as the page: exclude its path, `/_nicegui_ws`, or every message of a page lands in one trace. Excluded, a run started from an event is the root of its own trace.

Exclude too the requests no user makes, each of which would otherwise be a trace of its own: static files (`/_nicegui` covers NiceGUI's files and its websocket), health checks, an endpoint a page polls. Exclude only requests that start no traced work: an excluded request passes on no trace context, so a run it starts would be a trace of its own. Each pattern is a regular expression searched anywhere in the URL: start it with `/` so that it matches a path, not a word inside another route.

```python
from fastapi import FastAPI

app = FastAPI(lifespan=lifespan)
telemetry.instrument_fastapi(app, excluded_urls="/healthz,/static/")  # options of the OpenTelemetry FastAPI instrumentation
```

With NiceGUI, its files and websocket, and a status endpoint its dashboard polls:

```python
telemetry.instrument_fastapi(nicegui_app, excluded_urls="/_nicegui,/api/monitoring/snapshot")
```

Call it where the app is created, never inside its lifespan: Starlette builds its middleware on the first call, too late for it.

### In a container

The telemetry not sent yet leaves as Python exits, and `docker stop` tells the container's first process only. Run one program per container, and make it that first process:

```dockerfile
CMD ["my-app"]
# or, when the command needs a shell (a variable to read): exec gives the shell's place to the application
CMD ["sh", "-c", "exec my-app --port $PORT"]
```

Otherwise each stop loses up to 5 seconds of traces and events, and up to a minute of metrics:

- a shell without `exec` (`sh -c "my-app"`, `CMD my-app`) keeps the signal: the application is killed without stopping;
- an init (`init: true` in Compose, `docker run --init`) or `uv run` takes the first place: it passes the signal on, but uvicorn then ends by that signal, which skips Python's exit. Instead of `uv run`, put the virtual environment's `bin` in the image's `PATH`;
- several uvicorn workers (`--workers 4`): the first process only supervises them, and each worker ends by the signal, as behind an init. Run one process per container, and more containers for more load.

A program that uvicorn does not serve (a worker, a scheduled job) handles `SIGTERM` itself and returns from its main function.

## Report each message

At the entry point of each user's message, before the agent or the model runs, create the context of that turn of the conversation:

```python
async def handle(user_id: str, session_id: str, turn_index: int, question: str) -> str:
    with telemetry.user_turn_context(user_id, session_id, turn_index):
        return await answer(question)  # the agent run, or the application's own model calls
```

- Pass the identifiers **raw**: the package pseudonymizes them at the source (`u_…`, `s_…`, HMAC with `PSEUDONYMIZATION_KEY`). Never hash them first.
- `turn_index`: the message's rank in the session, 1 for the first one, counted by the application from its own history (the package cannot count across processes and restarts). A rank below 1 is recorded, one that is not an `int` is left out; both log a `telemetry.issue` warning.
- The values follow everything started afterwards for that message (agents, model calls, tools, sub-tasks) and never mix two messages handled at the same time.
- A plain call, `telemetry.user_turn_context(user_id, session_id, turn_index)`, works too: its values stay until the next call in the same task. Prefer the `with` block where one task handles several messages. It also fits a generator that streams the answer, even when another task closes it (the user stops the answer, the page is closed).

Work no user is waiting for (suggestions, summaries, welcome examples, periodic refreshes of widgets or panels, scheduled jobs) gets the context of a background turn, with the origin `background` and no rank: it is not a turn of the conversation. Pass the session it follows, if any; a scheduled job has none, and its user may be `None`:

```python
telemetry.background_turn_context(user_id, session_id)  # a suggestion after an answer
telemetry.background_turn_context(None)                 # a scheduled job
```

Its runs start a trace of their own, linked to the span open where `telemetry.background_turn_context` is called (the turn that started a suggestion): no user is waiting for them, they are not part of that turn. This holds for a task created in a run or a tool too, whatever the SDK. Call it inside the background task, as it starts; nothing else is needed, the application's own context variables stay as they are:

```python
async def suggest(user_id: str, session_id: str) -> None:
    with telemetry.background_turn_context(user_id, session_id), run():
        ...

asyncio.create_task(suggest(user_id, session_id))
```

Work a run hands to a thread that does not copy the context (`ThreadPoolExecutor.submit`, `loop.run_in_executor`) leaves its spans out of the run's trace; `asyncio.to_thread` copies it. Report such code rather than change it.

The run in progress is kept in OpenTelemetry's context. Code that replaces that context inside a run leaves the run: `attach(Context())`, or `attach(extract(headers))`, which starts from an empty one. What is called there is not recorded: a `telemetry.issue` warning says so. Give `extract` the current context: `attach(extract(headers, context=get_current()))`.

## Type errors

Every failure (a run, a model call, a tool call) gets an `error.type`: a value of `telemetry.ErrorType`, a fixed list, since it is a metric label. It is the category the package gives the error; the Python class of the exception is beside it, in `exception.type` ([the difference](../convention.md#errortype-and-exceptiontype)).

| `ErrorType` | Value | Meaning |
|---|---|---|
| `TIMEOUT` | `timeout` | a time limit: the application's, a model call's, a tool's |
| `RATE_LIMITED` | `rate_limited` | a rate limit or quota (HTTP 429) |
| `UNAVAILABLE` | `unavailable` | a service, provider or proxy that does not answer (5xx, connection) |
| `CONTEXT_LENGTH_EXCEEDED` | `context_length_exceeded` | more than the model's context window |
| `REQUEST_REJECTED` | `request_rejected` | another refused request (authentication, unknown model, parameters) |
| `CONTENT_FILTERED` | `content_filtered` | a content filter or the model's refusal |
| `MODEL_BEHAVIOR` | `model_behavior` | an answer the SDK cannot use (malformed, cut short) |
| `INVALID_PARAMETERS` | `invalid_parameters` | a tool given wrong arguments by the model |
| `MAX_TURNS` | `max_turns_exceeded` | the run's turn or usage limit |
| `GUARDRAIL` | `guardrail_triggered` | a guardrail's tripwire |
| `MODEL` | `model_error` | a model call failure nothing classifies |
| `TOOL` | `tool_error` | a tool failure nothing classifies |
| `OTHER` | `_OTHER` | a run's failure nothing classifies (OpenTelemetry's value) |

The package classifies the exceptions it knows: Python's `TimeoutError` (`timeout`) and `ConnectionError` (`unavailable`); the transport errors of `httpx` and `httpx2` (the MCP SDK's and the OpenAI client's HTTP clients): `TimeoutException` is `timeout`, `NetworkError` and `RemoteProtocolError` are `unavailable`; the OpenAI client's (LiteLLM's SDK's derive from them, or are typed by their HTTP status: 502 and 503 are `unavailable`) and each SDK's (its guide lists them). With every SDK, what LiteLLM's proxy says comes before the exception's class, whatever the provider behind it: the proxy turns each provider's errors into its own exceptions, and sends the HTTP status as the error's code, the message naming the exception.

| LiteLLM's proxy answers | `error.type` |
|---|---|
| `ContextWindowExceededError` named in the message | `context_length_exceeded` |
| `ContentPolicyViolationError` named in the message | `content_filtered` |
| type `budget_exceeded` (a virtual key's, user's or team's budget spent) | `rate_limited` |
| HTTP 408 (the provider did not answer within its time limit) | `timeout` |

With every SDK too, the package reads what other errors carry:

| The error carries | `error.type` |
|---|---|
| a provider's code, without a proxy: `context_length_exceeded` (OpenAI) | `context_length_exceeded` |
| the same: `content_filter` (Azure) | `content_filtered` |
| an HTTP error response (the OpenAI client's, or `HTTPStatusError` of `httpx` or `httpx2`, from `raise_for_status()`): 408 | `timeout` |
| the same: 402 (the credits spent), 429 | `rate_limited` |
| the same: 500, 502, 503, 504 (another 4xx depends on the API called: not classified) | `unavailable` |
| an MCP SDK 2 `MCPError` code: `CONNECTION_CLOSED` | `unavailable` |
| the same: `REQUEST_TIMEOUT` | `timeout` |
| the same: `INVALID_PARAMS` (arguments the server refuses) | `invalid_parameters` |

With openai-agents, an MCP tool's error goes to the model as text, by default: the tool call is `tool_error`, and these codes type only the MCP errors that leave the run (the server's connection, its tool list).

These rules are lists in `ohmnicall/_core/errors/rules.py`, each with the version it was checked against: a new version may change what LiteLLM or the MCP SDK says. A rule that no longer matches leaves the error to its exception's class (`request_rejected`, `model_error`, `_OTHER`), it does not misclassify it; the tests trigger each rule; after a new LiteLLM version, check its rules against the real proxy. The application classifies its own, and those of the libraries it uses, in `setup()`, without changing the classes. For example, with the classes of an imaginary application (`GridServerDown`…: never copy them, list the application's own):

```python
telemetry.setup(error_classes={
    telemetry.ErrorType.UNAVAILABLE: [GridServerDown],  # the grid service behind the tools
    telemetry.ErrorType.INVALID_PARAMETERS: [UnknownSubstation],  # the model named a substation that does not exist
    telemetry.ErrorType.TIMEOUT: [GridQueryTimeout],
})
```

- The application's table comes first: it can correct the package's classification.
- A class covers its subclasses; the most specific class listed wins.
- Never list `Exception`, `ValueError` or `RuntimeError`: the table comes first, and Pydantic AI's exceptions are `RuntimeError`s, pydantic's validation errors `ValueError`s; they would all take that type.
- An exception raised from another (`raise ... from`) takes the type of the first one classified. A group takes the type all its exceptions have: none when they differ, or when one is not classified. An exception raised inside an `except` without `from` is a failure of its own: a fallback that fails is not typed by the error it handled.
- Keys other than `ErrorType` values, or anything but lists of exception classes, stop the start (pydantic's `ValidationError`), telemetry on or off.
- Nothing classifies it: `tool_error` for a tool, `model_error` for a model call, `_OTHER` for a run.

A coding agent that integrates the package proposes this table, from the application's code:

1. Find the exceptions that can leave a tool, a model call or the code around the agent: the application's own classes, and those of the libraries its tools and that code use (an HTTP client, an MCP client, a database driver), raised or let through.
2. Keep those the package does not already classify (above, and in the SDK's guide), unless it would get them wrong for this application.
3. Give each the `ErrorType` whose meaning fits, with a comment saying where it is raised and why that type, as in the example.
4. Leave out a class whose meaning depends on the case, Python's generic ones first (`ValueError`, `RuntimeError`): report it rather than guess.
5. Show the table to the application's developers before writing it: they validate it.

After deployment, many `_OTHER`, `tool_error` or `model_error` point to classes the table is missing: `exception.type` names them, on the failed span and in its event.

A tool that catches its own error and answers the model with a text, so that the model corrects itself, raises nothing: the package would record a successful call. Mark the call failed, with its type, just before the answer:

```python
@telemetry.traced_tool
def read_skill_file(path: str) -> str:
    if path not in SKILLS:
        telemetry.tool_failed(telemetry.ErrorType.INVALID_PARAMETERS)  # the model asked for a file that does not exist
        return f"Error: {path!r} does not exist. Available skills: {', '.join(SKILLS)}"
    return SKILLS[path]
```

- The tool call is an error; the run goes on, and stays `ok` if the model recovers.
- Without an argument, `tool_error`. Outside a tool call, it records nothing: a `telemetry.issue` warning.
- A tool that raises needs no call: the exception's type is recorded. Call it just before raising only to give this failure another type than the exception's classification (a generic exception used for several failures, a classification that does not fit this case): the type it gives wins. For an exception class always classified wrong, the table above is the place. Called more than once, the last call's type is kept.
- An exception the tool catches does not fail its call: without `tool_failed`, the call is a success.
- Never deduce a failure from the text (`"Error:"`…): the tool says it.

## Failed runs

Only an exception that leaves the run fails it, or the application's own report (`run_failed`, [below](#code-around-the-agent-run)). An error the application catches and handles inside it (a retry, a fallback) leaves it `ok`, as OpenTelemetry records handled errors. The run's `error.type` is that of the exception that left it ([Type errors](#type-errors)), else `_OTHER`; never that of an error inside it. Raise the application's own exceptions `from` the error behind them: `raise NoAnswer() from error` gives the run that error's type, `raise NoAnswer()` alone gives `_OTHER`.

Many `_OTHER` point to exception classes to list in `setup(error_classes=...)`, to a `raise` without `from`, or to errors that should have been caught.

### Code around the agent: `run()`

Every agent run, and the application's own model calls, is in the `run` of its library, at the function the error leaves. An agent run outside it is not recorded: a `telemetry.issue` warning says where to put `run()`. It matters most where the application's code around the agent changes what its caller gets:

- whatever runs the agent again for the same message (a `@retry` decorator, a retry loop, a fallback to another model, a relaunch): one run, with the last attempt's result, not one run per attempt;
- a time limit (`asyncio.wait_for`, `asyncio.timeout`): the library's run is cut from outside and would end `ok`; the `TimeoutError` that leaves makes the run `timeout`;
- several agent runs in a row (a planner, then an executor): one run;
- an error raised after the agent (a check of the answer): the run fails.

Each library's module has its `run`, with an example in its guide: [openai-agents](openai-agents.md#code-around-the-run) and [Pydantic AI](pydantic-ai.md#code-around-the-run) (`run()`, without a name: the agents are the library's), [the OpenAI SDK alone](openai.md#mark-each-message-as-a-run) (`run(name)`, which already marks each message).

`run()` encloses every attempt, whatever runs the agent again. Python applies decorators from the bottom up: put `@run` above `@retry`, so that it covers every attempt. Below it, each attempt would be a run of its own: the package cannot merge runs already ended. Two `agent_run.summary` with the same `session.id` and `session.turn_index` tell it; so does a run resumed after an approval, rightly.

In a generator that streams the answer, a decorator does not fit (it would end at the first chunk): put `with run():` (`with run(name):` with the OpenAI SDK alone) inside it, around the retry loop. Around code that starts no agent run, `run()` of openai-agents or Pydantic AI records nothing more and logs a `telemetry.issue` warning. Closing the generator while it is suspended inside `with run():` ends the run `interrupted`, as it should when the user stops the answer or the client leaves mid-answer: a `return` or a `break` in the reader's `async for` is right there. At the last event, it is not: the answer is finished, but the generator is still suspended inside `with run():`, and the package, which cannot tell the two apart, records it `interrupted`. A reader that leaves its `async for` at the stream's last event makes every finished answer look interrupted in the dashboards; this is the application's choice to make, not the package's.

A function that catches the error where the agent runs and returns normally (`except TimeoutError: return "Sorry..."`) leaves the run `ok`, and no error leaves it. Leave it as it is and report it: the application's developers decide whether to let the error out, or to report it with `run_failed`.

An answer the application cannot use, handled without raising (a JSON of the wrong shape, returned as `None`), leaves the run `ok`: nothing failed for the package. In the `run()`, report it, with its type:

```python
with run():
    result = await agent.run(prompt)
    examples = json.loads(result.output)
    if not isinstance(examples, list):
        telemetry.run_failed(telemetry.ErrorType.MODEL_BEHAVIOR)  # the model did not answer a list
        return None
```

- The run is an error, with this type; nothing is raised. Without an argument, `_OTHER`. Outside a run, it records nothing: a `telemetry.issue` warning.
- Never deduce a failure from the answer's text: the application's code says it, where it decides not to use the answer.

### Retries

Look for every retry in the application: a retry decorator, whatever library provides it, or a loop that calls the same thing again after an exception. Each one is in one of these cases:

| What is retried | Do | What the package records |
|---|---|---|
| The agent, for the same message (a retry, a fallback to another model, a relaunch) | Put it in `run()`, enclosing every attempt ([above](#code-around-the-agent-run)) | One run, with the last attempt's status and the tokens of every attempt |
| A model call, by the agent library (openai-agents' `ModelRetrySettings`) | Leave it to the library's settings | One `llm_call` per attempt, a failed one with its `error.type` |
| A tool, for a failure of its own (an unknown name, invalid arguments, no result) | Don't retry it in code: let the error reach the model (raise, or answer a text with `tool_failed(...)`), which decides (other arguments, another tool, a question to the user) | Each call the model makes, failed or not |
| A tool, for a transport failure the request never got past (connection refused, HTTP 502, 503, 504) | A bounded retry with a backoff, around the network call only | One tool call, whose last attempt decides; for an MCP tool, one `tools/call` span per attempt under it |

Don't:

- retry a tool's own failure in code: the model never sees it, and the dashboards show a single successful call;
- retry a request that may have reached the tool (a read timeout, a connection lost after sending): a tool that changes something would do it twice;
- retry without a limit, or at two levels at once (the attempts multiply).

## Report plans

When an agent works from a plan (a planner hands steps to an executor, or a tool writes a plan), the application reports it:

- `telemetry.plan(steps, agent_name)` where the plan is born, with the list of the steps' texts and the name of the agent that created the plan, as named in its SDK. Only their number and a fingerprint are recorded, never the text. It returns the plan's number in the run (1, 2…).
- `telemetry.step_done(i)` where step `i` is marked done (numbered as in its plan): the tool that marks it, or the application's code that receives the mark.
- `telemetry.step_cancelled(i)` where step `i` is given up: the agent says it cannot be done. Without it, a step given up looks like a step forgotten.
- `telemetry.step_done(i, plan=k)` (or `step_cancelled(i, plan=k)`) when agents may still work on plan `k` once a newer plan exists (concurrent agents): keep the number `plan()` returned with the plan, never ask the model for it.

A step is given by its position in its plan (1, 2…), an integer: a step's id (a text, such as the ids a planning library generates) is not supported. Where the steps have other ids, the application passes the step's position.

Nothing is checked: a repeated step, a step outside the plan or an empty plan stays visible in the dashboards. Where to call them depends on the SDK: see its guide.

## Content and costs

- `TELEMETRY_CAPTURE_MESSAGE_CONTENT=true` writes prompts, answers, tool arguments and results in the OpenTelemetry GenAI attributes; the collector decides where they go, and the package marks every span of the application with `message_content.captured=true`, so that the collector sends to the content tool this application's traces, and no other's. With `false`, every span carries `message_content.captured=false`, and only sizes, fingerprints and labels leave. The question's language and intent are computed locally either way; only the labels leave.
- A tool's iterator (a generator, a file, a database cursor), argument or result, is written as its class's name with `@traced_tool`: reading it would empty it for the application.
- Costs: each model call carries, in HTTP headers, the pseudonymized user and session, the agent and the origin. A LiteLLM proxy stores them with the call's cost, with nothing to configure, and does not send them on; a provider called directly ignores them.

## Application logs

The application's logs stay where it sends them (console, files): the collector receives telemetry only. Only the package's own logs (its problems, `telemetry.issue`, and its start-up line) and OpenTelemetry's leave over OTLP, whatever the application logs with. The package's always leave, however the application configures its logging: it may mute the logger `ohmnicall` in its console, never in Loki.

## Test the integration

The package tests its own behaviour; the application's tests check its wiring: what its code gives the package. The package installs a pytest plugin, inert until the application's pytest configuration turns it on. Its fixtures need the `testing` extra, a development dependency only: production installs without it (`uv sync --no-dev`). In the application's `pyproject.toml`:

```toml
[project]
dependencies = [
    "ohmnicall[openai-agents]",  # production: the package and the adapter of its SDK
]

[dependency-groups]
dev = [
    "pytest>=8",
    "ohmnicall[testing]",  # the tests only: the package's pytest fixtures
]

[tool.pytest.ini_options]
ohmnicall_setup = true
```

An application that declares its development dependencies in an extra (`[project.optional-dependencies]`, e.g. `dev = [...]`) adds `"ohmnicall[testing]"` to that extra instead.

The package is then set up once, before the first test, as at start-up, with in-memory exporters: nothing leaves the tests. OpenTelemetry's providers are set once per process, as in production, so a library's tracer taken at import (the MCP SDK's) records into them. After each test, the package's state is put back as `setup()` left it. Each test starts outside any message: one a test before it reported, with `user_turn_context()` called alone, is forgotten. The `ohmnicall_telemetry` fixture gives what the test recorded: `span_list()`, `summaries()` (the `agent_run.summary` events, or the event named), `metrics`, the providers, `deviations()` (what departs from the [convention](../convention.md) in the package's spans: an attribute missing, a value not allowed), `exports_to_memory_only()` (every exporter is in memory: nothing reaches the collector) and `check_all_closed()` (every span and run ended by its code, a cancelled stream's too: none `abandoned`), and `user_pseudonym()` / `session_pseudonym()` (what the package records for a raw identifier, with the session's key). The session starts without content. For another configuration, the application's `conftest.py` redefines the `ohmnicall_config` fixture, under the same name:

```python
@pytest.fixture(scope="session")
def ohmnicall_config(ohmnicall_config):
    return ohmnicall_config.model_copy(update={"capture_message_content": True})
```

The tests use the package through what this guide shows and what the fixture gives: `ohmnicall._core` is not a public interface, its modules change without notice. What a message's context sets is read on what the package records for the message's run, its summary event: a user's turn and background work alike (background work writes nothing on the span open where it starts, its runs having a trace of their own):

```python
async def test_a_suggestion_is_background_work_of_its_tab(ohmnicall_telemetry):
    await suggest_next_prompt(app, tab)  # the application's code: its context, its run()
    (summary,) = ohmnicall_telemetry.summaries()
    conventions = telemetry.conventions
    assert summary.attributes[conventions.TRACE_ORIGIN] == conventions.Origin.BACKGROUND
    assert summary.attributes[conventions.USER_ID] == ohmnicall_telemetry.user_pseudonym(USER)
    assert summary.attributes[conventions.SESSION_ID] == ohmnicall_telemetry.session_pseudonym(SESSION)
```

The session starts with an empty table of exception classes; the application's `conftest.py` gives its own by redefining the `ohmnicall_error_classes` fixture. It returns the constant the application passes to `setup(error_classes=...)`, imported from its code, never a copy. Likewise, the tests use the application's own objects (its agent factories, its run configuration), never a copy of them, so that they check how the application is wired; only what answers the model calls is replaced (below):

```python
@pytest.fixture(scope="session")
def ohmnicall_error_classes():
    return ERROR_CLASSES
```

The package reads its configuration once, at start-up: a test that changes it, or a variable, changes nothing. The session stops when the application's code calls `setup()` as it is imported, since the exporters set up would send, and with `OTEL_SDK_DISABLED=true`, which turns the telemetry off. A test of the application without telemetry asks for the `ohmnicall_without_setup` fixture: as OpenTelemetry's own test base does, the global providers are unset for the test and the package's state is the one before the session's `setup()`; afterwards, the session's providers and state are put back. A library's tracer first used during such a test stays on its providers.

What answers the model calls follows the way the application already tests (its fakes, recorded answers such as cassettes, its guard against real calls): what follows is advice, not a rule. Where several ways fit, from the most faithful to the simplest:

1. **A fake model server.** The model client's HTTP transport answers in memory (`httpx.MockTransport`), or a local server stands for the proxy: the SDK and the application's model objects run as in production, with the test's answers and errors. With Pydantic AI, a suite that sets `pydantic_ai.models.ALLOW_MODEL_REQUESTS = False` refuses these calls too, though none leaves the process: the tests that use the fake server allow them with `pydantic_ai.models.override_allow_model_requests(True)`.
2. **A fake model** (openai-agents' `agents.testing.ScriptedModel`, Pydantic AI's `TestModel` or `FunctionModel`): no HTTP call. It cannot check the LiteLLM headers a model object sends, the error type of a failing model call (the proxy's status and message) or the tokens read from a response: those cases take a fake model server.

An application may mix them: a fake model for its agent's turns, a fake model server for its model objects. Write one test for each case that applies:

- one message gives one `agent_run`, with its user and session, and each of its `llm_call` names its model;
- the spans of a message follow the convention: `assert ohmnicall_telemetry.deviations() == []` fails, for example, with `llm_call: missing user.id` when the message's context is not reported;
- each tool of the application gives a `tool_call` named after it, the tools outside the SDK included (`@telemetry.traced_tool`);
- a failing tool and a failing model call give an `error.type` of the application's table, not `_OTHER` (the model call: a fake model server);
- a streamed answer, read to the end or cancelled, closes its run (`check_all_closed()`);
- each model object the application builds sends the LiteLLM headers (a fake model server);
- with `TELEMETRY_CAPTURE_MESSAGE_CONTENT=false`, no prompt or answer is in the spans;
- a plan the application reports gives its `plan.*` attributes.

## Checklist

- [ ] Every model call goes through the LiteLLM proxy, with the application's own virtual key.
- [ ] The application's own OpenTelemetry setup and other tracing vendors are removed.
- [ ] Every model call names its model, scripts included; each one left to a default is reported to the application's developers.
- [ ] The package is installed with the extra of the application's SDK, and `fastapi` with FastAPI or NiceGUI.
- [ ] The required variables are set; `PSEUDONYMIZATION_KEY` comes from a secret, never from the code.
- [ ] `telemetry.setup()` runs once at startup; Loki shows `Telemetry adapters: <the SDK>` for the application's `service.name`.
- [ ] With FastAPI, `telemetry.instrument_fastapi(app)` follows the app's creation; with NiceGUI, its `excluded_urls` holds `/_nicegui_ws` (or `/_nicegui`); it also holds the requests no user makes (static files, health checks, polled endpoints).
- [ ] In a container, the application is the first process: started directly, or with `exec` behind a shell, without an init, `uv run` or several workers ([In a container](#in-a-container)).
- [ ] Each user's message is reported with `telemetry.user_turn_context(...)`, its rank starting at 1; work no user is waiting for with `telemetry.background_turn_context(...)`, without a rank.
- [ ] The exception classes the application can name are listed in `setup(error_classes=...)`, its classes unchanged: a table proposed from the application's code and validated by its developers.
- [ ] Each tool that answers its failure as text calls `telemetry.tool_failed(...)` before its answer.
- [ ] Every agent run, and the application's own model calls, is in the `run` of its library, around the code that runs it again for the same message (whatever does it), limits its time, runs several agents in a row or raises after it, enclosing every attempt (above `@retry`); no `telemetry.issue` warning of a run outside `run()`, and one `agent_run.summary` for a message tried again; errors swallowed where the agent runs are reported.
- [ ] Where a reader of a streamed answer leaves its `async for` (`return`, `break`) at the stream's last event, the integrator knows that finished answers will be recorded `interrupted`.
- [ ] An answer the application cannot use, handled without raising, is reported with `telemetry.run_failed(...)` in the `run()`.
- [ ] Each retry in the application is in a case of [Retries](#retries); one that retries a tool's own failure or a request that may have reached the tool is reported to the application's developers.
- [ ] The application's tests turn the package's pytest plugin on (`ohmnicall_setup = true`) and redefine `ohmnicall_error_classes`, with one test for each case of [Test the integration](#test-the-integration) that applies.
- [ ] The SDK's guide is followed to the end of its own checklist.
