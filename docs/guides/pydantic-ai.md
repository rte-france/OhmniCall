# Pydantic AI

How to instrument a [Pydantic AI](https://ai.pydantic.dev) application. Read [getting-started.md](getting-started.md) first: installation, settings, `setup()` and the message's context (`telemetry.user_turn_context(...)`) are not repeated here.

Extra: `ohmnicall[pydantic-ai]` (Pydantic AI 2.68 or later, `pydantic-ai-slim` with the model providers the application needs). The package adds one capability to each agent: it records each run, model call and tool call of that agent.

## Add the capability to each agent

```python
from pydantic_ai import Agent

import ohmnicall as telemetry
from ohmnicall.pydantic_ai import run, telemetry_capability

telemetry.setup()

assistant = Agent(
    "openai:gpt-4.1",
    name="assistant",
    instructions="Answer briefly.",
    capabilities=[telemetry_capability()],
)


async def handle(user_id: str, session_id: str, turn_index: int, question: str) -> str:
    with telemetry.user_turn_context(user_id, session_id, turn_index), run():
        result = await assistant.run(question)
    return result.output
```

- `run()`, from `ohmnicall.pydantic_ai`, encloses every run ([Code around the run](#code-around-the-run)): an agent run outside it is not recorded: a `telemetry.issue` warning says where to put `run()`.
- One capability per agent: `capabilities=[telemetry_capability()]`, next to the agent's other capabilities. Build the agents after `telemetry.setup()`: an agent built before it is never recorded.
- Give each agent a `name`: it is the agent's name in the dashboards.
- Each run is an `agent_run` with one `agent` span; each model request is an `llm_call` (tokens, the request's sizes and prefix fingerprints, content when on); each tool execution is a `tool_call`.
- Each request carries the call's context for a LiteLLM proxy (costs) in the headers of its model settings, with nothing to add.

Keep Pydantic AI's own instrumentation off: it would emit a second set of spans, with the conversation content. To hide the Logfire banner Pydantic AI prints while its own observability is off, set `PYDANTIC_AI_NO_BANNER=1` or, in the code before the first agent run, `pydantic_ai.BANNER_ENABLED = False`. It changes nothing else.

## Tools

No decorator is needed: the capability records each tool call with the fingerprint of its arguments and its error type.

```python
from pydantic_ai import ModelRetry


class Unavailable(Exception):  # typed in setup(error_classes={telemetry.ErrorType.UNAVAILABLE: [Unavailable]})
    """No weather station."""


@assistant.tool_plain
def get_weather(city: str) -> str:
    """The weather in a city."""
    if not city.strip():
        raise ModelRetry("Give a city name.")  # a failed tool call; the model tries again
    if city == "Atlantis":
        raise Unavailable("no weather station")  # ends the run
    return "sunny"
```

- `ModelRetry` is a failed tool call (`error.type=tool_error`) the model may recover from: the run goes on. So is `ToolFailed`.
- `ApprovalRequired` and `CallDeferred` are not failures: the tool call waits for an approval or an answer from outside the run, and the run that ends on it is `ok`. Nor is `SkipToolExecution`, a hook's answer instead of the tool's.
- Any other exception ends the run, as Pydantic AI does: the `tool_call` and the run fail, and both take the exception's type (here `unavailable`, from the application's table), else `tool_error` and `_OTHER`. One exception: a sub-agent's `RunCancelled`, which Pydantic AI answers to the model as a failed call.
- A tool that answers its failure as text, without raising, calls `telemetry.tool_failed(...)` ([Type errors](getting-started.md#type-errors)).
- `@telemetry.traced_tool` is not needed on Pydantic AI tools (it does no harm).

## MCP servers

```python
from pydantic_ai.mcp import MCPToolset

grid = MCPToolset("http://grid-mcp:8000/mcp")
assistant = Agent("openai:gpt-4.1", name="assistant", toolsets=[grid], capabilities=[telemetry_capability()])
```

- MCP tool calls are recorded like the other tools, as `tool.<tool>`: Pydantic AI does not tell which server a tool comes from. To tell servers apart in the dashboards, prefix their tools: `toolsets=[grid.prefixed("grid")]` gives `tool.grid_<tool>` (the model sees the prefixed names).
- A result the server marks `isError` raises `ModelRetry` by default (`MCPToolset(..., tool_error_behavior="retry")`): a failed tool call.

## Plans

Report a plan in the tool that writes it, and each step in the tool that marks it:

```python
@assistant.tool_plain
def make_plan(steps: list[str]) -> str:
    """Write the plan of the answer."""
    telemetry.plan(steps, "assistant")  # the number of steps and a fingerprint, never the text
    return "planned"


@assistant.tool_plain
def mark_step_done(step: int) -> str:
    """Mark a step of the plan done."""
    telemetry.step_done(step)
    return "ok"
```

A planner whose output is the plan (an output tool) has ended its run when the application receives the plan: report it there, naming the planner, with the steps the executor will follow (`telemetry.plan(steps, "planner")`).

A plan followed with `pydantic_ai_harness`'s `Planning` capability is marked by the library's own tools (`update_task_status`), which emit an event per change. Report the plan where the application writes it into the store, and each step where its events are read, in the `run()`:

```python
from pydantic_ai_harness.planning import PlanCompletedEvent, PlanItem, PlanStatusChangedEvent, TaskStatus

with run():
    await store.set_items([PlanItem(id=str(number), content=step) for number, step in enumerate(steps, 1)])
    telemetry.plan(steps, "planner")  # the agent whose output the steps are
    async with executor.run_stream_events(request) as events:
        async for event in events:
            if isinstance(event, PlanCompletedEvent):
                telemetry.step_done(int(event.item.id))  # the step's number, given as its id above
            elif isinstance(event, PlanStatusChangedEvent) and event.item.status is TaskStatus.cancelled:
                telemetry.step_cancelled(int(event.item.id))
```

- The package takes a step's position in its plan, not its id ([Report plans](getting-started.md#report-plans)). Here the id is the position because the application gives its steps their numbers as ids; the library's default ids (`write_plan` without ids) are not positions, and are not supported.
- The library refuses a step outside the plan (the model is answered "not found"): no event reaches the application.

## Agents that call agents

An agent run from another agent's tool is a sub-run of the message's run (`trace.provenance=subagent`): its model and tool calls count in the main run, and the message keeps one run and one summary.

```python
from pydantic_ai import RunContext


@planner.tool
async def execute(ctx: RunContext[None], plan: list[str]) -> str:
    """Hand the plan to the executor."""
    telemetry.plan(plan, "planner")
    result = await executor.run("Execute this plan: " + "; ".join(plan), usage=ctx.usage)
    return result.output
```

## Streamed answers and stopping them

```python
with run():
    async with assistant.run_stream(question) as result:
        async for text in result.stream_text():
            if user_stopped():
                break  # leaving the block before the end: run.status = interrupted
            send(text)
```

A streamed run left before its end is recorded as interrupted, with nothing to call; in `run()`, unless a later agent run in it succeeds (the last one decides).

So is a run the application cancels (`cancel()` on the run or its `RunContext`), whether the `RunCancelled` Pydantic AI raises leaves `run()` or is caught in it. An application for which it is a failure lists `RunCancelled` in its table ([Type errors](getting-started.md#type-errors)). The run's own time limit (`timeout=`) is an error, `timeout`.

A sub-agent cut short in a tool (cancelled, or a time limit around it) does not interrupt the message's run, which goes on without its answer.

## Run errors

A run that fails has `run.status=error` and an `error.type` ([Type errors](getting-started.md#type-errors)); so does a failed model call. Pydantic AI turns the model client's errors into its own, which the package knows:

| Pydantic AI | `error.type` |
|---|---|
| `UsageLimitExceeded` | `max_turns_exceeded` |
| `RunTimedOut`, `ModelRequestTimeout`, `ModelTimeoutError` | `timeout` |
| `ModelRateLimitError`, `ModelQuotaExceededError`, `ConcurrencyLimitExceeded` | `rate_limited` |
| `ModelUnavailableError`, `ModelConnectionError`, `ModelServerError` | `unavailable` |
| `ModelContextWindowExceededError` | `context_length_exceeded` |
| `ModelRequestRejectedError` (authentication…) | `request_rejected` |
| `ContentFilterError` | `content_filtered` |
| `UnexpectedModelBehavior` | `model_behavior` |

`ConcurrencyLimitExceeded` refuses a run before it starts: inside `run()`, the run is `rate_limited`.

A time limit or retries around the agent go in `run()`: see [Code around the run](#code-around-the-run). Pydantic AI has no turns, handoffs or guardrails: these spans never appear.

## Code around the run

Every agent run is in `run()`, imported from `ohmnicall.pydantic_ai`, around the code that changes what the caller gets: a retry or a relaunch for the same message (whatever does it), a time limit, several agents in a row, an error after it; above `@retry` ([Code around the agent](getting-started.md#code-around-the-agent-run)). It has no name: the agents are Pydantic AI's. An agent run outside it is not recorded: a `telemetry.issue` warning says where to put `run()`.

```python
import asyncio

from ohmnicall.pydantic_ai import run

AGENT_TIMEOUT_S = 60


@run()  # above @retry: one run per call, not per attempt
@retry(attempts=3)
async def call_ai(question: str) -> str:
    result = await asyncio.wait_for(agent.run(question), timeout=AGENT_TIMEOUT_S)
    return result.output
```

In a generator that streams the answer, `with run():` inside it, around the retry loop.

## Rules

Do:

- add `telemetry_capability()` to every agent, sub-agents included;
- name every agent;
- raise `ModelRetry` for errors the model can fix, typed exceptions for the others.

Don't:

- don't turn on Pydantic AI's own instrumentation (`Agent.instrument_all()`, the `Instrumentation` capability, `logfire.instrument_pydantic_ai()`): two sets of spans, and the content leaves with them;
- don't configure Logfire to send data (`LOGFIRE_TOKEN`): the application stops at startup.

## Checklist

- [ ] [getting-started.md](getting-started.md)'s checklist is done.
- [ ] Every agent has `capabilities=[telemetry_capability()]` and a `name`, and is built after `telemetry.setup()`.
- [ ] Pydantic AI's own instrumentation is off; its banner is hidden (`PYDANTIC_AI_NO_BANNER=1` or `pydantic_ai.BANNER_ENABLED = False`).
- [ ] Plans are reported where they are born (`telemetry.plan`), steps where they are marked (`telemetry.step_done`, `telemetry.step_cancelled`).
- [ ] MCP toolsets are prefixed when the application has several servers.
- [ ] Every agent run is in `run()` from `ohmnicall.pydantic_ai`, around the code that runs it again, limits its time, runs several agents in a row or raises after it, above `@retry` (`with run():` in a generator); no `telemetry.issue` warning of a run outside `run()`.
