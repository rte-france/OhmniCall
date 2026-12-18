# openai-agents

How to instrument an [openai-agents](https://github.com/openai/openai-agents-python) application. Read [getting-started.md](getting-started.md) first: installation, settings, `setup()` and the message's context (`telemetry.user_turn_context(...)`) are not repeated here.

Extra: `ohmnicall[openai-agents]` (openai-agents 0.24). The package reads the SDK's own tracing: each run, agent, turn, model call, tool call, handoff, MCP tool listing and guardrail is recorded, with nothing to add on each agent.

## Wire the run configuration

For agents that get a model name, as below; an application whose agents carry their own model objects follows [The application's own model class](#the-applications-own-model-class) instead.

```python
from agents import Agent, ModelSettings, OpenAIProvider, RunConfig, Runner
from openai import AsyncOpenAI

import ohmnicall as telemetry
from ohmnicall.openai_agents import instrument_model_provider, run, with_usage

telemetry.setup()

client = AsyncOpenAI(base_url=PROXY_URL, api_key=PROXY_KEY)
run_config = RunConfig(
    trace_include_sensitive_data=True,  # the SDK's default: the package reads the question and the tool arguments
    model_provider=instrument_model_provider(OpenAIProvider(openai_client=client, use_responses=False)),
    model_settings=with_usage(ModelSettings()),
)

assistant = Agent(name="assistant", instructions="Answer briefly.", model="gpt-4.1")


async def handle(user_id: str, session_id: str, turn_index: int, question: str) -> str:
    with telemetry.user_turn_context(user_id, session_id, turn_index), run():
        result = await Runner.run(assistant, question, run_config=run_config)
    return str(result.final_output)
```

- `run()`, from `ohmnicall.openai_agents`, encloses every run ([Code around the run](#code-around-the-run)): a `Runner.run` outside it is not recorded: a `telemetry.issue` warning says where to put `run()`.
- `instrument_model_provider(provider)` instruments the provider the application already uses (`MultiProvider()`, `OpenAIProvider(base_url=…)`…; none: `MultiProvider()`). It measures each request (sizes of instructions, tools and history, prefix fingerprints) and sends the call's context for a LiteLLM proxy (costs).
- `with_usage(settings)` asks for the token usage of streamed calls behind a proxy (the SDK only asks OpenAI itself). The run configuration's settings apply to every agent. An application whose every agent already sets `include_usage=True` in its own settings adds nothing.
- Build the `RunConfig` once and pass it to every run.
- Give each agent a model **name** (`model="gpt-4.1"`, or `RunConfig(model=…)`) and the proxy to the client (`AsyncOpenAI(base_url=<the LiteLLM proxy>, api_key=…)`, with `use_responses=False` on the provider). A `Model` instance on the agent bypasses the run configuration's provider: without [the section below](#the-applications-own-model-class), its requests have no sizes, no fingerprints and no context for the proxy, so no costs per user, session or agent.
- An agent without a model (no `model=`, no `RunConfig(model=…)`) runs on a default: openai-agents' own (`OPENAI_DEFAULT_MODEL`, else the SDK's) with its providers, whatever an application's provider picks with its own. The package reads the name on the model object (its `model` attribute, as in the SDK's classes); a model class of the application's own without one leaves `gen_ai.request.model` out. Name the model ([Requirements](getting-started.md#requirements)).
- `trace_include_sensitive_data=True` lets the package read the question (language, intent) and the tool arguments (fingerprint). What it writes depends on `TELEMETRY_CAPTURE_MESSAGE_CONTENT` alone. With `False`, nothing breaks, but there is no language, intent, content or tool fingerprint.

## The application's own model class

An application that builds its model objects itself (`LitellmModel(...)`, `OpenAIChatCompletionsModel(...)`, a class of its own) keeps them and their settings (retries, timeouts, options), points them at the LiteLLM proxy, and has them instrumented in one of two ways. The package keeps each object as it is (its type, its attributes) and wraps only its call methods in place, as OpenTelemetry's instrumentations do. Either way, each request is measured and carries the call's context for the proxy in `extra_headers`, which the model class must send (openai-agents' own models do). Don't remove a model class the application relies on.

For each turn, the SDK takes the run configuration's model (`RunConfig(model=…)`), else the agent's model object, else asks the run configuration's provider for the agent's model name. Where each agent's model comes from decides what to instrument:

| Where the agent's model comes from | What to instrument |
|---|---|
| A model name, on the agent or in `RunConfig(model="…")`: the run configuration's provider builds the model | the provider: `instrument_model_provider(...)`, (a) below |
| A model object on the agent, the run configuration naming no model | the agent factories: `@instrument_agents`, or `instrument_model(m)`, (b) below; not the provider, which the SDK never asks |
| A model object in `RunConfig(model=…)` | that object: `instrument_model(m)` |

An application with agents of both kinds does both. When its agents could take either, choose the one that changes its code the least: (a) when its model objects are built in one place; (b) when it builds them in its agent factories and hands them to the agents. Say which one and why in the merge request.

**(a) A provider**, when the agents get model names, or can: the application's models come from its own provider, instrumented by `instrument_model_provider`.

```python
from agents import Model, ModelProvider
from agents.extensions.models.litellm_model import LitellmModel


class AppModels(ModelProvider):
    def get_model(self, model_name: str | None) -> Model:
        # DEFAULT_MODEL serves an agent without a model: name the model on each agent, for who reads the code.
        return LitellmModel(model=model_name or DEFAULT_MODEL, base_url=PROXY_URL, api_key=PROXY_KEY)


run_config = RunConfig(
    model_provider=instrument_model_provider(AppModels()),
    model_settings=with_usage(ModelSettings()),
)
assistant = Agent(name="assistant", instructions="Answer briefly.", model="gpt-4.1")  # a name, as above
```

**(b) The agent factories**, when the application puts its model objects on its agents (`Agent(model=LitellmModel(...))`) and changing that would spread through its code: `@instrument_agents` on each function that builds and returns an agent (sync or async) instruments the model of the agent it returns, at each call. Where a model object is put on an agent outside such a factory, instrument it there with `instrument_model(m)`.

```python
from ohmnicall.openai_agents import instrument_agents


@instrument_agents
def create_agent(name: str, model_name: str, instructions: str) -> Agent:
    model = LitellmModel(model=model_name, base_url=PROXY_URL, api_key=PROXY_KEY)
    return Agent(name=name, instructions=instructions, model=model)
```

- Without `setup()`, both return what they are given; a model name or `None` is left to the run configuration's provider, and a model already instrumented is never instrumented twice. A clone (`agent.clone(...)`) keeps the same, instrumented model.
- The limit: only agents returned by a decorated factory, and models passed through `instrument_model(...)`, are covered. An agent built anywhere else with a model object is not measured: find every place the application builds one.

## Tools

```python
from agents import function_tool


class Unavailable(Exception):  # typed in setup(error_classes={telemetry.ErrorType.UNAVAILABLE: [Unavailable]})
    """No weather station."""


@function_tool
@telemetry.traced_tool  # below the SDK's decorator
def get_weather(city: str) -> str:
    """The weather in a city."""
    if city == "Atlantis":
        raise Unavailable("no weather station")
    return "sunny"
```

- Each call is a `tool_call` span with the fingerprint of its arguments (`tool.args_hash`: repeated calls show up), from the arguments the SDK hands over.
- `@telemetry.traced_tool` adds the error type of the exception ([Type errors](getting-started.md#type-errors); else `tool_error`). Put it on every function tool, below `@function_tool`. A tool the application retries itself (whatever retries it, above or below `@traced_tool`) is one call, whose last attempt decides. An error the tool catches, its own or that of another decorated function it calls, does not fail the call.
- By default, openai-agents sends a failed tool's error message to the model, and the run goes on: the `tool_call` is an error, the run is not.
- A tool over its time limit (`function_tool(timeout=...)`) is a failed call, `timeout`, with `timeout_behavior="raise_exception"` only: by default, openai-agents answers the model with a text and does not mark the call failed.
- A tool that answers its failure as text, without raising, calls `telemetry.tool_failed(...)` ([Type errors](getting-started.md#type-errors)).

## MCP servers

Pass each MCP server to `instrument_mcp_server` once it is built, before using it:

```python
from agents.mcp import MCPServerStreamableHttp

from ohmnicall.openai_agents import instrument_mcp_server

grid = instrument_mcp_server(
    MCPServerStreamableHttp(params={"url": "http://grid-mcp:8000/mcp"}, name="grid")
)

async with grid:
    agent = Agent(name="assistant", instructions="…", model="gpt-4.1", mcp_servers=[grid])
    result = await Runner.run(agent, question, run_config=run_config)
```

- The tool calls of the server are fingerprinted and named `tool.<server>.<tool>` (`tool.grid.run_loadflow`): give each server a short `name` (`grid`). The package records it lowercase, without Latin accents, with `_` for every other run of characters than letters, digits, `_` and `-`: `PyPowsybl MCP Server` becomes `pypowsybl_mcp_server`. A tool's name gets the same rule, its case kept.
- A result the server marks `isError` becomes a `tool_call` error (`tool_error`): the SDK alone does not flag it.
- A call the MCP client fails (the connection lost, its time limit, an MCP error code) gets the type of its exception, the application's table first ([Type errors](getting-started.md#type-errors)): openai-agents turns it into a text for the model, which keeps only `tool_error` otherwise. The package wraps the server's `call_tool`, on that server only.
- It returns the server it is given, keeps a `tool_meta_resolver` and a `custom_data_extractor` the application already set, and can be called twice.

## Plans

A planner that hands a plan to an executor reports it in the handoff:

```python
from agents import RunContextWrapper, handoff
from pydantic import BaseModel


class PlanInput(BaseModel):
    plan: list[str]


async def on_plan(ctx: RunContextWrapper, data: PlanInput) -> None:
    telemetry.plan(data.plan, "planner")  # the number of steps and a fingerprint, never the text


planner = Agent(
    name="planner",
    instructions="Write a plan, then hand it to the executor.",
    model="gpt-4.1",
    handoffs=[handoff(executor, on_handoff=on_plan, input_type=PlanInput)],
)


@function_tool
@telemetry.traced_tool
def mark_step_done(step: int) -> str:
    """Mark a step of the plan done."""
    telemetry.step_done(step)
    return "ok"
```

A tool that rewrites the plan calls `telemetry.plan(new_steps, agent_name)` too: the new plan gets the next number.

## Stopping a run

Telemetry is the same with `Runner.run` and `Runner.run_streamed`. A run is stopped before its end by the user (a Stop button, a page left) or by the application's time limit. Two things then matter: the run's status, and its spans.

**The status.** The SDK ends a cancelled run like a finished one: only the application knows why it stopped. In `run()` ([Code around the run](#code-around-the-run)), the exception that leaves it tells; without one, the last `Runner.run` in it decides (a later run that succeeds clears an interruption): `CancelledError` (the task cancelled) or `GeneratorExit` (a generator closed) mark the run `interrupted`, `TimeoutError` fails it with `timeout`. Where no exception tells it (a Stop handled in the loop), the application calls `mark_interrupted(result)` right after `result.cancel()`: in its `run()`, even once the stream is read to its end, or from elsewhere (the Stop button's own request) while the SDK is still at work on the run.

**The spans.** After `result.cancel()`, the SDK ends its spans itself, a moment later, in its own task: the tool call in progress is cut short, not in error. The application need not read the rest of the stream, which the SDK advises (`async for _ in result.stream_events(): pass`): it only ends them before the application goes on. It must with `cancel(mode="after_turn")`, where the run goes on to the end of its turn. The package cannot do it for the application, it can only report: a span the SDK never ends is ended `abandoned`, in error, when its trace ends, or when the application stops if the run was cancelled.

A generator that streams the answer, stopped by the user (its task cancelled), its time limit, or its consumer leaving:

```python
from ohmnicall.openai_agents import run


async def answer(question: str):
    with run():  # the exception that leaves it gives the run's status
        result = Runner.run_streamed(assistant, question, run_config=run_config)
        try:
            async with asyncio.timeout(AGENT_TIMEOUT_S):
                async for event in result.stream_events():
                    yield event
        except BaseException:
            result.cancel()  # the run stops too, with the tool calls in flight
            raise
```

A Stop handled in the loop, without an exception:

```python
from ohmnicall.openai_agents import mark_interrupted, run

with run():
    result = Runner.run_streamed(assistant, question, run_config=run_config)
    async for event in result.stream_events():
        if user_stopped():
            result.cancel()
            mark_interrupted(result)  # run.status = interrupted
            break
        ...
```

Without streaming, the user's Stop cancels the task awaiting `Runner.run`: there is no stream to read, and the SDK ends its spans itself. In `run()`, the `CancelledError` marks the run `interrupted`.

## Agents as tools

An agent used as a tool (`agent.as_tool(...)`) has its own `agent_run` under the calling `tool_call`, marked `trace.provenance=subagent`. Its model and tool calls count in the main run; the message keeps one run and one summary.

## Run errors

A run that fails has `run.status=error` and an `error.type` ([Type errors](getting-started.md#type-errors)). openai-agents' own exceptions (0.24):

| openai-agents | `error.type` |
|---|---|
| `MaxTurnsExceeded` | `max_turns_exceeded` |
| a guardrail's tripwire (input, output, tool input, tool output) | `guardrail_triggered` |
| `ModelTimeoutError`, `ToolTimeoutError` | `timeout` |
| `ModelBehaviorError` (a tool the agent does not have) | `model_behavior` |
| `ModelRefusalError` | `content_filtered` |

The type is that of the exception leaving the span, with or without `trace_include_sensitive_data=True`; the errors of the models' clients (OpenAI's, LiteLLM's) and what LiteLLM's proxy says are in [Type errors](getting-started.md#type-errors). The SDK's own text of an error is never exported: it may quote the application's data. A tool's exception that leaves the run is wrapped by the SDK in its `UserError`: `exception.type` is the tool's class on the tool call, `agents.exceptions.UserError` on the agent and the run.

Only the SDK fails a span:

| What happens | Spans in error | Type |
|---|---|---|
| a model call fails | the model call, the agent, the run | the exception's; unclassified: `model_error` on the model call, `_OTHER` on the two others |
| the SDK retries it (`ModelSettings(retry=…)`) with success | the failed attempt | the exception's |
| a tool fails, its error given to the model (the default) | the tool call | the exception's with `@traced_tool`, else `tool_error` |
| a tool fails, its error raised (`failure_error_function=None`) | the tool call, the agent, the run | the exception's; unclassified: `tool_error` on the tool call, `_OTHER` on the two others |
| a refusal, the turn limit, an output guardrail | the agent, the run | the exception's |
| the model names a tool the agent lacks | the turn, the run; not the agent | `model_behavior` |
| an input guardrail trips | the turn, the run; with `Runner.run_streamed`, the agent, the run | `guardrail_triggered` |

The SDK ends a run cut by the application's time limit (`asyncio.wait_for`) like a finished one, and starts a new run at each relaunch: `run()` around that code makes them one run, with the right status ([Code around the run](#code-around-the-run)). A guardrail's span records its name and whether it was triggered.

## Code around the run

Every `Runner.run` is in `run()`, imported from `ohmnicall.openai_agents`, around the code that changes what the caller gets: a retry or a relaunch for the same message (whatever does it), a time limit, several agents in a row, an error after it; above `@retry` ([Code around the agent](getting-started.md#code-around-the-agent-run)). It has no name: the agents are openai-agents'. A `Runner.run` outside it is not recorded: a `telemetry.issue` warning says where to put `run()`.

The same goes for a message the application runs again: an executor that stops after announcing what it will do, relaunched in the same message with a reminder of the plan. With a `run()` around each `Runner.run`, each is a run of its own: two summaries for one message, the first `ok` although its answer was dropped, the plan declared in one and its steps marked in the other. Inside one `run()`, they are one run: one summary counting every model and tool call, the plan and its steps together, the question classified from the first call. In the trace, `run()` is the root `agent_run`, and each `Runner.run` an `agent_run` under it.

```python
import asyncio

from ohmnicall.openai_agents import run

AGENT_TIMEOUT_S = 60


@run()  # above @retry: one run per call, not per attempt
@retry(attempts=3)
async def call_ai(question: str) -> str:
    result = await asyncio.wait_for(Runner.run(agent, question, run_config=run_config), timeout=AGENT_TIMEOUT_S)
    return result.final_output
```

In a generator that streams the answer, `with run():` inside it, around the retry loop.

`run()` alone decides which run the SDK's spans belong to, not the SDK's traces:

| The application | What is recorded |
|---|---|
| resumes a run after an approval, `Runner.run(agent, state)`, in the `run()` of another message | a run of its own, with the approved call and the answer |
| resumes it in the same `run()` | the same run |
| opens the SDK's `trace(...)` around one or several `run()`, or inside one | one run per `run()` |
| starts background work in a tool, in its own `run()` ([getting-started.md](getting-started.md#report-each-message)) | a run of its own, in its own trace |

A call that waits for an approval is a `tool_call`, the same call once approved another one, with the same fingerprint: the SDK opens a span for each.

## Rules

Do:

- instrument the provider and the settings of every `RunConfig` the application builds;
- name each agent and each MCP server: the names are the dashboards' dimensions;
- give each agent its model, by name, rather than leave it to a default ([above](#wire-the-run-configuration));
- put `@telemetry.traced_tool` on every function tool;
- call `setup()` in every entry point, scripts included: with telemetry on or off, it removes the SDK's default exporter to OpenAI's platform. Call it before any function of the SDK's tracing (`agents.tracing`, `trace(...)`, `set_tracing_disabled`…): the SDK then stops its tracing before OpenTelemetry, so the spans still open when the application stops reach the collector, `abandoned`. An entry point left uninstrumented on purpose (a one-off script) may set `RunConfig(tracing_disabled=True)` instead: the SDK then sends nothing to OpenAI's platform either.

Don't:

- don't set `OPENAI_AGENTS_DISABLE_TRACING=true` or `RunConfig(tracing_disabled=True)` in an instrumented entry point: the SDK then reports nothing for those runs, and nothing is recorded;
- don't add trace processors (`add_trace_processor`) or call `set_trace_processors` after `setup()`: the first sends the SDK's spans to that processor's destination, which the package does not check, the second removes the package's processor;
- don't give an agent a `Model` instance without an instrumented provider, `instrument_agents` or `instrument_model(...)` ([above](#the-applications-own-model-class)): its calls are not measured;
- don't set `trace_include_sensitive_data=False` unless the application must: language, intent, content and tool fingerprints are lost.

## Checklist

- [ ] [getting-started.md](getting-started.md)'s checklist is done.
- [ ] Each agent's model is instrumented where it comes from ([table](#the-applications-own-model-class)): the provider for model names, the factories or `instrument_model(...)` for model objects.
- [ ] Every model call asks for the usage: `model_settings=with_usage(…)` in every `RunConfig`, or `include_usage=True` in every agent's own settings.
- [ ] Every agent has a name, and a model name or a model object of its own.
- [ ] Every function tool has `@telemetry.traced_tool` below `@function_tool`.
- [ ] Every MCP server goes through `instrument_mcp_server(…)` and has a name.
- [ ] Plans are reported where they are born (`telemetry.plan`), steps where they are marked (`telemetry.step_done`, `telemetry.step_cancelled`).
- [ ] Every `Runner.run` is in `run()` from `ohmnicall.openai_agents`, around the code that runs it again, limits its time, runs several agents in a row or raises after it, above `@retry` (`with run():` in a generator); no `telemetry.issue` warning of a run outside `run()`.
- [ ] A run the user can stop, or the application limits, is in `run()`, and lets the exception leave it; a Stop handled without an exception calls `mark_interrupted(result)` right after `result.cancel()` ([Stopping a run](#stopping-a-run)).
