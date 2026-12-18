# The OpenAI SDK alone

How to instrument an application that calls the [OpenAI Python SDK](https://github.com/openai/openai-python) itself (`OpenAI`, `AsyncOpenAI`), without an agent framework. Read [getting-started.md](getting-started.md) first: installation, settings, `setup()` and the message's context (`telemetry.user_turn_context(...)`) are not repeated here.

Extra: `ohmnicall[openai]` (openai 3.49 or later). Two pieces: each client is instrumented once, and each message is marked as a run.

## Instrument each client

```python
from openai import AsyncOpenAI

import ohmnicall as telemetry
from ohmnicall.openai import instrument_client

telemetry.setup()

client = instrument_client(AsyncOpenAI())  # once, where the client is built
```

- Each model call of that client becomes an `llm_call`: the model, the tokens (cached and reasoning tokens included), the request's sizes and prefix fingerprints, the content when on, and the call's context for a LiteLLM proxy (costs), in its headers.
- Covered: `chat.completions.create`, `.parse` and `.stream`, `responses.create`, `.parse` and `.stream`, sync and async clients, streamed or not.
- Only that client is instrumented: build it once and reuse it. Instrumenting it twice changes nothing.

## Mark each message as a run

A run is the work done for one message: its model calls and tool calls, its summary. Every model call is in a run: one outside `run(name)` is not recorded, and a `telemetry.issue` warning says where to put `run(name)`.

Decorate the function that handles a message with `run`, imported from `ohmnicall.openai`:

```python
from ohmnicall.openai import run

@run("chat")
async def answer(question: str) -> str:
    response = await client.responses.create(model="gpt-4.1", instructions="Answer briefly.", input=question)
    return response.output_text


async def handle(user_id: str, session_id: str, turn_index: int, question: str) -> str:
    with telemetry.user_turn_context(user_id, session_id, turn_index):
        return await answer(question)
```

Or use a `with` block where the decorator does not fit:

- a function that streams its answer (a generator): the decorator refuses generators, put the block inside (see below);
- a run that covers only part of a function;
- several messages in one function (a batch: one run per message);
- a name chosen at run time, from a fixed list.

```python
for ticket in tickets:
    with run("classify"):
        await classify(ticket)
```

- The name is the agent that code plays: with the OpenAI SDK alone, the application has no agent object, so the run's name is its agent in the telemetry (`gen_ai.agent.name` of the run and its summary), the agent name in the dashboards and a metric label. It names the work (`"chat"`, `"classify"`, `"summarize"`), never the user, the message, an identifier or a date. Keep it fixed.
- `run("chat")` alone, without `with` or `@`, does nothing.
- Retries or a time limit around the message: `@run("chat")` above `@retry`, so that it covers every attempt ([Code around the agent](getting-started.md#code-around-the-agent-run)):

```python
@run("chat")  # above @retry: one run per message, not per attempt
@retry(attempts=3)
async def answer(question: str) -> str:
    response = await asyncio.wait_for(
        client.responses.create(model="gpt-4.1", input=question), timeout=AGENT_TIMEOUT_S
    )
    return response.output_text
```
- An exception leaving the run fails it (`run.status=error`) and goes on unchanged; an error caught inside leaves it `ok`: see [Failed runs](getting-started.md#failed-runs). A failed model call takes the type of the OpenAI client's exception (`rate_limited`, `unavailable`, `timeout`, `request_rejected`…), or of what LiteLLM's proxy says (`context_length_exceeded`, `content_filtered`…): [Type errors](getting-started.md#type-errors). An answer the client returns without raising fails the call too, `model_behavior`, when it cannot be used: a Responses answer `failed` or `incomplete`, a stream ending on an `error` event, a Chat Completions answer stopped at the token limit while still empty. A cancelled run is interrupted (`run.status=interrupted`).
- A run inside a run is the same run.

## Tools of the application's own loop

Decorate each tool function: in a run, each call becomes a `tool_call` (fingerprint of the arguments, error type, content when on). A tool that answers its failure as text, without raising, calls `telemetry.tool_failed(...)` ([Type errors](getting-started.md#type-errors)).

```python
import json


class Unavailable(Exception):  # typed in setup(error_classes={telemetry.ErrorType.UNAVAILABLE: [Unavailable]})
    """No weather station."""


@telemetry.traced_tool
def get_weather(city: str) -> str:
    """The weather in a city."""
    if city == "Atlantis":
        raise Unavailable("no weather station")
    return "sunny"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The weather in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]


@run("chat")
async def answer(question: str) -> str:
    messages = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": question}]
    while True:
        response = await client.chat.completions.create(model="gpt-4.1", messages=messages, tools=TOOLS)
        message = response.choices[0].message
        if not message.tool_calls:
            return message.content
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            try:
                result = get_weather(**json.loads(call.function.arguments))
            except Unavailable as error:
                result = f"Error: {error}"  # the tool_call is an error; the model sees why
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
```

## Plans

`telemetry.plan(steps, agent_name)`, `telemetry.step_done(i)` and `telemetry.step_cancelled(i)` work anywhere inside the run: in a tool, or in the application's loop where it builds or follows a plan.

## Streamed answers

Responses: the usage comes with the `response.completed` event, with nothing to add. Chat Completions: ask for it, or the call has no tokens:

```python
async def stream_answer(question: str):
    with run("chat"):  # inside the generator: the decorator does not fit
        stream = await client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": question}],
            stream=True,
            stream_options={"include_usage": True},  # the last chunk carries the usage, with no choices
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
```

- The package does not add `include_usage` itself: the last chunk then has no `choices`, which code reading `chunk.choices[0]` on every chunk does not expect.
- A stream read to its end, closed, or left behind (the user stops the answer, the client disconnects) ends its `llm_call`. A run whose generator is closed early is interrupted.

## Not measured

- Calls through `with_raw_response` or `with_streaming_response`.
- The other endpoints (embeddings, images, audio, files…).
- Clients not passed to `instrument_client`.

## Rules

Do:

- instrument every client the application builds, where it is built;
- mark every message with `run(...)`, with a fixed name;
- decorate every tool function with `@telemetry.traced_tool`;
- ask for `include_usage` on streamed Chat Completions calls.

Don't:

- don't build a new client per call without instrumenting it: its calls are not measured;
- don't put identifiers, dates or user text in a run name;
- don't call `run("…")` without `with` or `@`: it does nothing.

## Checklist

- [ ] [getting-started.md](getting-started.md)'s checklist is done.
- [ ] Every `OpenAI` / `AsyncOpenAI` client goes through `instrument_client(…)`.
- [ ] Every message runs inside `@run(name)` or `with run(name):`, with a fixed name.
- [ ] Every tool function has `@telemetry.traced_tool`.
- [ ] Streamed Chat Completions calls pass `stream_options={"include_usage": True}`.
