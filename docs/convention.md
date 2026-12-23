# Instrumentation convention

What the package emits, for every application: the dashboards depend on it alone. To call the package, see the [guides](guides/getting-started.md). The names and values are in [`conventions.py`](../src/ohmnicall/_core/conventions.py), the spans' tables in [`span_attributes.py`](../src/ohmnicall/_core/span_attributes.py): they change together with this document. To check spans against them: `ohmnicall_telemetry.deviations()` in an application's [tests](guides/getting-started.md#test-the-integration), `ohmnicall.conformity` in a program that reads traces.

1. **OpenTelemetry names first** (semantic conventions 0.66b1, `gen_ai.*` included), a name of our own only where none exists.
2. **No content** (prompts, answers, tool arguments and results) unless `TELEMETRY_CAPTURE_MESSAGE_CONTENT=true`.
3. **Users and sessions pseudonymized** in the application (HMAC, with the deployment's key), before anything is sent.

In the tables, **Required** says `yes`, or when the attribute is there.

## The spans of a run

One diagram per SDK. An arrow goes from a span to the spans under it; `root`, `main` and `subagent` are the values of `trace.provenance`.

### openai-agents

```mermaid
flowchart TD
    root["<b>agent_run</b> (root)<br/>run(), one per message"] --> main["<b>agent_run</b> (main)<br/>one Runner.run"]
    main --> agent["<b>agent</b>"]
    agent --> turn["<b>agent_turn</b><br/>one turn of the agent's loop"]
    agent --> guardrail["<b>guardrail</b>"]
    turn --> llm["<b>llm_call</b>"]
    turn --> tool["<b>tool_call</b>"]
    turn --> handoff["<b>handoff</b>"]
    turn --> mcp["<b>mcp_list_tools</b>"]
    tool --> subagent["<b>agent_run</b> (subagent)<br/>an agent used as a tool"]
```

An input guardrail may be under `agent_turn`.

### Pydantic AI

```mermaid
flowchart TD
    root["<b>agent_run</b> (root)<br/>run(), one per message"] --> main["<b>agent_run</b> (main)<br/>one agent.run"]
    main --> agent["<b>agent</b>"]
    agent --> llm["<b>llm_call</b>"]
    agent --> tool["<b>tool_call</b>"]
    tool --> subagent["<b>agent_run</b> (subagent)<br/>an agent run in a tool"]
```

### OpenAI SDK alone

```mermaid
flowchart TD
    root["<b>agent_run</b> (root)<br/>run(name), one per message"] --> llm["<b>llm_call</b>"]
    root --> tool["<b>tool_call</b><br/>a @traced_tool function"]
```

### Other spans

| Span | What it is |
|---|---|
| `custom.<name>` | an SDK's own operation (a sandbox's command): its status only |
| `tools/call <tool>`, scope `mcp-python-sdk` | the MCP client's request, under its `tool_call`: count the calls on `tool_call` |

The package's spans have the scope `ohmnicall`. Background work has a trace of its own, whose root links to the span that started it.

## Attributes

### The application (resource)

| Attribute | Required | Value | Example |
|---|---|---|---|
| `service.namespace` | yes | the application, also the alias of its LiteLLM key | `chat2grid` |
| `service.name` | yes | the component | `chat2grid.app` |
| `service.version` | if set | | `1.7.9` |
| `deployment.environment.name` | if set | | `experimentation` |

### Every span

| Attribute | Required | Value |
|---|---|---|
| `user.id` | yes; background work: if given | `u_` and 16 hexadecimal characters |
| `session.id` | yes; background work: if given | `s_` and 16 hexadecimal characters |
| `trace.origin` | yes | `user`: a message of a conversation; `background`: work no user waits for |
| `message_content.captured` | yes, other libraries' spans too | `true` if the application captures the content |
| `error.type` | on a failed span | the category of the error: [its values](#errortype) |
| `exception.type` | on a span an exception failed | the Python class of the exception: [the difference](#errortype-and-exceptiontype) |

### `agent_run`

| Attribute | Required | Value |
|---|---|---|
| `trace.provenance` | yes | `root`, `main` or `subagent`; to count the runs: `root` |
| `gen_ai.operation.name` | yes | `invoke_workflow` |
| `gen_ai.conversation.id` | with `session.id` | the same value |
| `session.turn_index` | if `trace.origin=user` | the message's rank in the session, from 1 |

On the root only:

| Attribute | Required | Value |
|---|---|---|
| `run.status` | yes | [its values](#runstatus) |
| `gen_ai.agent.name` | yes | the first agent |
| `gen_ai.usage.input_tokens`, `output_tokens`, `cache_read.input_tokens`, `cache_creation.input_tokens` | yes | the run's totals, sub-agents included |
| `session.tool_sequence` | if a tool was called | the tools, in order (`string[]`) |
| `request.complexity` | yes | `multi_step`: several tool calls, or a tool call and a handoff; else `single_step` |
| `request.language` | if the SDK gives the question | `fr`, `en`, `und` (unknown) |
| `request.intent` | if the SDK gives the question | `energie`, `meteo`, `documentation`, `calcul`, `autre` |
| `plan.*` | if a plan or a step was reported | [Plans](#plans) |

### `llm_call`

| Attribute | Required | Value |
|---|---|---|
| `gen_ai.operation.name` | yes | `chat` |
| `gen_ai.request.model` | if known | the model requested, by the name sent to the API |
| `gen_ai.usage.input_tokens`, `output_tokens`, `cache_read.input_tokens` | yes, except on a call cut short | 0 if the provider does not say |
| `gen_ai.usage.cache_creation.input_tokens`, `reasoning.output_tokens` | if the provider says | |
| `llm.request.instructions.size`, `tools.size`, `messages.size` | yes | characters sent, for each part of the request |
| `llm.request.instructions.hash`, `tools.hash` | if the part is not empty | its fingerprint |
| `llm.request.messages.growth` | from the run's second call | characters added since the previous call |
| `llm.request.prefix.changed` | from the agent's second call | since its previous call: `none`, `instructions`, `tools`, `both` |

A call cut short ends after its run: openai-agents when the user stops the answer, or a call `abandoned`. It has its model and its sizes, written at its start, no tokens (they are unknown) and no event.

### `tool_call`

| Attribute | Required | Value | Example |
|---|---|---|---|
| `gen_ai.operation.name` | yes | `execute_tool` | |
| `gen_ai.tool.type` | yes | `function` | |
| `gen_ai.tool.name` | yes | the raw name | `Network.getInfo` |
| `tool.qualified_name` | yes | the [normalized name](#names) | `tool.pypowsybl.Network_getInfo` |
| `gen_ai.agent.name` | yes | the calling agent | `executor` |
| `tool.args_hash` | yes, except an agent used as a tool | fingerprint of the tool and its arguments: the same for a repeated call | |
| `tool.result.size` | if the SDK gives the result | characters of the result, as the model reads it ([how to read it](#size-of-a-tools-result)) | `2048` |
| `tool.mcp_server` | MCP tool of openai-agents | the normalized name of its server | `pypowsybl` |
| `mcp.method.name` | MCP tool of openai-agents | `tools/call` | |
| `plan.number` | yes | the plan in progress, 0 if none | `1` |
| `plan.step_index`, `plan.step_mark_status` | if the call marks a step | the step; `done` or `cancelled` | `2`, `done` |
| `plan.steps`, `plan.hash` | if the call reports a plan | its number of steps, its fingerprint | `5` |

A tool call cut short when the user stops the answer may end after its run too. It has its attributes and no error; it is then not counted in the run, and has no event.

#### Size of a tool's result

A provider gives the tokens of a model call as one total, never those of one tool's result in it. `tool.result.size` compares the tools instead: the longer a tool's results, the more the model reads.

- It is not a number of tokens: for the same size, figures take more tokens than a text, about twice as many. An image or a file in base64 is very long: handed to the model as an image or a file, it takes far fewer tokens than its size suggests; left in the result's text, it takes a great many.
- Each call has its own, parallel calls of the same tool included. It is counted once, though the model reads the result again at each later call of the run.
- It is measured with the content off too: only the number leaves the application.

### The other spans

| Span | Attribute | Required | Value |
|---|---|---|---|
| `agent` | `gen_ai.operation.name` | yes | `invoke_agent` |
| | `gen_ai.agent.name` | yes | |
| | `trace.provenance` | yes | `main` or `subagent` |
| `agent_turn` | `gen_ai.agent.name` | yes | |
| | `agent.turn_index` | yes | the turn's rank |
| `handoff` | `agent.handoff.from`, `agent.handoff.to` | yes | the agents |
| | `agent.handoff_index` | yes | its rank in the run |
| | `plan.number`, `plan.steps`, `plan.hash` | if it reports a plan | as on `tool_call` |
| `mcp_list_tools` | `tool.mcp_server` | yes | as on `tool_call` |
| | `mcp.method.name` | yes | `tools/list` |
| | `mcp.tools.count` | if the server answered | |
| `guardrail` | `guardrail.name`, `guardrail.triggered` | yes | |

### Content

Only when captured, as JSON in the GenAI format. Never in an event.

| Span | Attributes |
|---|---|
| `agent_run` (root) | `gen_ai.input.messages` (the question), `gen_ai.output.messages` (the last answer) |
| `llm_call` | `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` |
| `tool_call` | `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` |

## Statuses and errors

### `run.status`

```mermaid
flowchart LR
    ended([The run ends]) --> failed{"An error left run(),<br/>or run_failed() was called?"}
    failed -- yes --> error[error]
    failed -- no --> cut{"It was cancelled, or its last<br/>SDK run was cut short?"}
    cut -- yes --> interrupted[interrupted]
    cut -- no --> ok[ok]
```

A time limit is an error. A failure the application handles inside `run()` is not.

### What fails a span

| Span | It fails when |
|---|---|
| `agent_run` (root) | `run.status` is `error` |
| `llm_call` | the call raises, or its answer cannot be used |
| `tool_call` | its SDK fails it, or the tool calls `tool_failed()` |
| the others | their SDK fails them |
| any | its code never ended it: `abandoned` |

A failed `llm_call` or `tool_call` does not fail the run by itself. The status description is the short name of the exception's class, else the error type or a fixed message of the package, never the error's text.

### `error.type` and `exception.type`

| | `error.type` | `exception.type` |
|---|---|---|
| Says | the category the package gives the error | the Python class raised |
| Values | a fixed list, [below](#errortype) | any class, with its module (Python's own without) |
| Example | `rate_limited` | `openai.RateLimitError` |
| Required | on every failed span | only if an exception failed the span |
| Metric label | yes | never: too many values |

Both names are OpenTelemetry's. **`_OTHER`, `tool_error` and `model_error` mean: not classified.** `exception.type` then names the class to add to [`setup(error_classes=...)`](guides/getting-started.md#type-errors).

| Case | `exception.type` |
|---|---|
| an exception raised from another | the one raised; `error.type` may come from its cause |
| a tool's exception that openai-agents raises again | the tool's on the `tool_call`, `agents.exceptions.UserError` on the agent and the run |
| a tool's exception that openai-agents answers to the model | the tool's, with `@traced_tool` or on an instrumented MCP server; else absent |
| `tool_failed()` or `run_failed()` without an exception, a span `abandoned` | absent |

### `error.type`

| Value | When |
|---|---|
| `timeout` | a time limit: the application's, a model call's, a tool's |
| `rate_limited` | a rate limit, a quota or a budget |
| `unavailable` | a service that does not answer (5xx, connection) |
| `context_length_exceeded` | more than the model's context window |
| `request_rejected` | another refused request (authentication, unknown model) |
| `content_filtered` | a content filter, or the model's refusal |
| `model_behavior` | an answer that cannot be used (malformed, cut short) |
| `invalid_parameters` | a tool given wrong arguments by the model |
| `max_turns_exceeded` | the run's turn or usage limit |
| `guardrail_triggered` | a guardrail's tripwire |
| `abandoned` | a span its code never ended |
| `model_error` | nothing classifies the error of a model call; on a run, an error inside the answer's stream |
| `tool_error`, `_OTHER` | nothing classifies the error, on a tool call, on another span |

A run's type is the one given to `run_failed()`, else that of the exception that left `run()`, never that of an error inside it. Which exception gives which type: [Type errors](guides/getting-started.md#type-errors).

## Plans

On the root `agent_run` and in its event, about the plans the application reports. The verdict is on the last plan: a new plan replaces the previous one.

| Attribute | Value |
|---|---|
| `plan.count` | the number of plans |
| `plan.planner` | the agent that created the last one |
| `plan.status` | `respected`: each step done, once; else `anomalous` |
| `plan.anomalies` | what is wrong, below (`string[]`) |
| `plan.trailing_tools` | the number of tool calls after the last step |
| `plan.plans` | one object per plan: `steps`, `declared_by`, `hash`, `after_s` (since the run's start) |
| `plan.marks` | one object per marked step: `plan`, `step`, `status`, `tools` (the agent's calls since the previous step), `errors` (those that failed), `duration_s` |

| Anomaly | When |
|---|---|
| `steps_without_plan` | a step marked for no reported plan |
| `empty_plan` | a plan without steps |
| `not_finished` | a step never marked |
| `cancelled_steps` | a step given up, and never done |
| `extra_marks` | a step marked twice, or outside the plan |

## Events

One log per run, model call and tool call, **never sampled**: the source of exact counts. The name is in the log's `EventName` field.

| Event | Fields, besides `user.id`, `session.id`, `trace.origin`, `session.turn_index`, `error.type` and `exception.type` |
|---|---|
| `agent_run.summary` | the root's attributes (`gen_ai.agent.name`, `run.status`, tokens, `session.tool_sequence`, `request.*`, `plan.*`) and the `run.*` fields below |
| `llm_call.summary` | `gen_ai.agent.name`, `gen_ai.request.model`, the tokens, `llm.request.*`, `run.llm_call_index` |
| `tool_call.summary` | `gen_ai.agent.name`, `tool.*`, `plan.number`, `plan.step_index`, `plan.step_mark_status`, `run.tool_index`, `tool.chain` |
| `telemetry.issue` | none of these: a problem of the package or of its wiring, in the log's text |

| Field | Event | Value |
|---|---|---|
| `run.final_agent` | `agent_run.summary` | the agent that answered |
| `run.started_at_s`, `run.ended_at_s` | `agent_run.summary` | Unix time |
| `run.hour_local` | `agent_run.summary` | the hour it ended, in Paris |
| `run.spans`, `run.llm_calls`, `run.tool_calls`, `run.tool_errors`, `run.turns`, `run.handoffs`, `run.mcp_list_tools` | `agent_run.summary` | counts, sub-agents included |
| `run.llm_call_index` | `llm_call.summary` | the call's rank in the run |
| `run.tool_index` | `tool_call.summary` | the call's rank in the run |
| `tool.duration_s` | `tool_call.summary` | seconds, as on the `tool_call` span: to compare durations per user or session, which no metric has as a label |
| `tool.chain` | `tool_call.summary` | the run's last 10 tools, this one included (`string[]`) |

The application's own logs are never sent.

## Metrics

| Metric | Unit | Labels |
|---|---|---|
| `gen_ai.client.operation.duration` | seconds | `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.agent.name`, `trace.origin`, `error.type` |
| `gen_ai.client.token.usage` | tokens | the same, and `gen_ai.token.type` (`input`, `output`) |

Histograms, one measure per `llm_call`, with exemplars. Never a label: a user, a session, a fingerprint, a rank, an exception's class, a free text.

## Costs

The package computes none: the LiteLLM proxy does. Each model call tells it whose call it is, in HTTP headers:

| Header | Value | LiteLLM column |
|---|---|---|
| `x-litellm-end-user-id` | `user.id` | `end_user` |
| `x-litellm-session-id` | `session.id` | `session_id` |
| `x-litellm-agent-id` | the agent's name | `agent_id` |
| `x-litellm-tags` | `origin:user` or `origin:background` | `request_tags` |

## Names

| Name | Rule | Example |
|---|---|---|
| tool | `tool.<name>`, or `tool.<mcp-server>.<name>` | `tool.grid.run_loadflow` |
| its MCP server | lowercase, no accents, `_` for any character but letters, digits, `_` and `-` | `PyPowsybl MCP Server` → `pypowsybl_mcp_server` |
| its own name | the same, its case kept | `Network.getInfo` → `Network_getInfo` |
| agent | ASCII: no accents | `Rédacteur` → `Redacteur` |
| `service.name`, `service.namespace` | the MCP server's rule, dots allowed in `service.name`: a `telemetry.issue` if not followed, never rewritten | `chat2grid.app` |

## Differences from OpenTelemetry

| OpenTelemetry | The package |
|---|---|
| span names with the tool, agent or model in them | fixed names: one query finds every tool call |
| `gen_ai.provider.name` | not set: behind a proxy, the provider is not known |
| GenAI conventions v0.1.0, which rename the token metric and the cache write tokens | the names before it |
