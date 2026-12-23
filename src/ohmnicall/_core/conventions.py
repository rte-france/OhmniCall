#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""Instrumentation convention: the single source of truth for names used by dashboards.

Standard OpenTelemetry semantic conventions (gen_ai.*, user.id, session.id, error.type) come
first; custom keys exist only where the standard does not cover the need. The values an attribute
may take are enums (StrEnum: each member is its string value, written as is).
"""

from enum import StrEnum


class SpanName(StrEnum):
    """The span names of the convention (an adapter may add its own: custom.*)."""

    AGENT_RUN = "agent_run"  # one Runner.run: a user message -> an answer (SDK "task" span)
    AGENT = "agent"  # one agent executing inside the run
    AGENT_TURN = "agent_turn"  # one loop turn (model call + resulting tool calls / handoff)
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    HANDOFF = "handoff"
    GUARDRAIL = "guardrail"
    MCP_LIST_TOOLS = "mcp_list_tools"


# --- Correlation and partition (on every span of an agent run) ----------------------------
USER_ID = "user.id"
SESSION_ID = "session.id"
TRACE_ORIGIN = "trace.origin"  # Origin
TRACE_PROVENANCE = "trace.provenance"  # Provenance
CORRELATION_KEYS = (USER_ID, SESSION_ID, TRACE_ORIGIN)


class Origin(StrEnum):
    """trace.origin: who is waiting for the answer."""

    USER = "user"
    BACKGROUND = "background"  # work no user is waiting for (suggestions, scheduled jobs...)


class Provenance(StrEnum):
    """trace.provenance."""

    ROOT = "root"  # the run's root, the application's run(): one per run, what counts runs
    MAIN = "main"  # under the root: the main agents' work
    SUBAGENT = "subagent"  # an agent used as a tool: its own run inside the caller's


# --- GenAI semantic conventions -----------------------------------------------------------
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"  # the model requested, never the name a response gives
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_TYPE = "gen_ai.tool.type"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = "gen_ai.usage.cache_creation.input_tokens"  # written to the cache
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"
GEN_AI_TOKEN_TYPE = "gen_ai.token.type"  # TokenType
ERROR_TYPE = "error.type"  # ErrorType: the category the package gives the error
EXCEPTION_TYPE = "exception.type"  # the class of the exception raised; never its text, never a metric label


class Operation(StrEnum):
    """gen_ai.operation.name."""

    INVOKE_WORKFLOW = "invoke_workflow"  # agent_run
    INVOKE_AGENT = "invoke_agent"
    CHAT = "chat"  # llm_call
    EXECUTE_TOOL = "execute_tool"


class ToolType(StrEnum):
    """gen_ai.tool.type: the package reports the application's tools, functions to the model."""

    FUNCTION = "function"


class TokenType(StrEnum):
    """gen_ai.token.type, on the token usage metric."""

    INPUT = "input"
    OUTPUT = "output"


class ErrorType(StrEnum):
    """error.type values, the only ones: the package classifies the exceptions it knows, the application
    its own (setup(error_classes=...)); docs/convention.md."""

    TIMEOUT = "timeout"  # a time limit: the application's, a model call's, a tool's
    RATE_LIMITED = "rate_limited"  # a rate limit or quota (HTTP 429)
    UNAVAILABLE = "unavailable"  # a service, provider or proxy that does not answer (5xx, connection)
    CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"  # more than the model's context window
    REQUEST_REJECTED = "request_rejected"  # another refused request (authentication, unknown model...)
    CONTENT_FILTERED = "content_filtered"  # a content filter or the model's refusal
    MODEL_BEHAVIOR = "model_behavior"  # an answer the SDK cannot use (malformed, cut short)
    INVALID_PARAMETERS = "invalid_parameters"  # a tool given wrong arguments by the model
    MAX_TURNS = "max_turns_exceeded"
    GUARDRAIL = "guardrail_triggered"
    MODEL = "model_error"  # a model call failure nothing classifies
    TOOL = "tool_error"  # a tool failure nothing classifies
    ABANDONED = "abandoned"  # a span its code never ended, ended by the package once what opened it was done
    OTHER = "_OTHER"  # OpenTelemetry's value for an error nothing classifies


# Content, only when TelemetryConfig.capture_message_content is on; Alloy deletes it before Tempo and Loki.
# On every span, whatever its instrumentation: true for an application that captures the content, false otherwise.
# The collector sends to the content tool the traces marked true, and only those.
MESSAGE_CONTENT_CAPTURED = "message_content.captured"
GEN_AI_SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
GEN_AI_INPUT_MESSAGES = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES = "gen_ai.output.messages"
GEN_AI_TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
GEN_AI_TOOL_CALL_RESULT = "gen_ai.tool.call.result"


class Role(StrEnum):
    """A message's role in the content attributes, as in the OpenAI formats they are read from."""

    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class PartType(StrEnum):
    """A message part's type in the content attributes."""

    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_CALL_RESPONSE = "tool_call_response"


# --- Custom attributes ----------------------------------------------------------------------
TOOL_QUALIFIED_NAME = "tool.qualified_name"  # tool.<name> or tool.<mcp-server>.<name>
TOOL_ARGS_HASH = "tool.args_hash"  # SHA-256 of [tool, arguments as received], keys sorted (api/tools.py)
TOOL_MCP_SERVER = "tool.mcp_server"
TOOL_RESULT_SIZE = "tool.result.size"  # characters of what the tool returns to the model
TOOL_DURATION_S = "tool.duration_s"  # in the summary event only: the span has its own duration
AGENT_TURN_INDEX = "agent.turn_index"
AGENT_HANDOFF_FROM = "agent.handoff.from"
AGENT_HANDOFF_TO = "agent.handoff.to"
AGENT_HANDOFF_INDEX = "agent.handoff_index"
MCP_TOOLS_COUNT = "mcp.tools.count"
MCP_METHOD_NAME = "mcp.method.name"  # McpMethod


class McpMethod(StrEnum):
    """mcp.method.name (OTel MCP convention): the methods the package reports."""

    TOOLS_CALL = "tools/call"
    TOOLS_LIST = "tools/list"


GUARDRAIL_NAME = "guardrail.name"
GUARDRAIL_TRIGGERED = "guardrail.triggered"
# Lists are native OTel arrays of one type (string[], int[]): no separator. Loki keeps them as JSON
# text ('["a","b"]'), Grafana splits them with SQL expressions (JSON_TABLE), TraceQL matches any
# element. Never an array of arrays; a list of objects (plan.plans, plan.marks) only for the detail the
# dashboards read: Tempo stores it but cannot search inside.
SESSION_TOOL_SEQUENCE = "session.tool_sequence"  # the message's tools, in order (string[])
SESSION_TURN_INDEX = "session.turn_index"  # a user's message only: its rank in the session, from FIRST_TURN_INDEX
FIRST_TURN_INDEX = 1
REQUEST_LANGUAGE = "request.language"  # Language
REQUEST_INTENT = "request.intent"  # Intent
REQUEST_COMPLEXITY = "request.complexity"  # Complexity
RUN_STATUS = "run.status"  # RunStatus


class Language(StrEnum):
    """request.language: the question's language, detected locally (ISO 639-1)."""

    FRENCH = "fr"
    ENGLISH = "en"
    UNKNOWN = "und"  # neither, or too short to tell


class Intent(StrEnum):
    """request.intent: the question's subject, by keywords."""

    ENERGY = "energie"
    WEATHER = "meteo"
    DOCUMENTATION = "documentation"
    CALCULATION = "calcul"
    OTHER = "autre"


class Complexity(StrEnum):
    """request.complexity: from the run's structure (tool calls, handoffs), not from the text."""

    SINGLE_STEP = "single_step"
    MULTI_STEP = "multi_step"


class RunStatus(StrEnum):
    """run.status."""

    OK = "ok"
    ERROR = "error"
    INTERRUPTED = "interrupted"  # a run the app cut short (the user stopped the answer)


class StepMarkStatus(StrEnum):
    """plan.step_mark_status, and status in plan.marks: the status of a mark the app put on a plan step (a step not
    marked has no mark)."""

    DONE = "done"  # telemetry.step_done
    CANCELLED = "cancelled"  # telemetry.step_cancelled: the agent gave the step up


# --- Plan followed by the agents (telemetry.plan / step_done / step_cancelled) ---------------
# Recorded as the app reports them, never checked or corrected: a wrong plan must show up in the
# dashboards (a step marked twice, a step outside the plan, a second plan...). The plans of a run are
# numbered 1, 2... in the order reported; a new plan replaces the previous one. A tool call belongs to
# the latest plan when it starts (0: none yet); a marked step to the plan the app names, else to the
# latest plan. The work of a step: the tool calls of the marking agent that ended since the previous
# step of the same plan (or since the plan), the calls that report a plan or mark a step excluded.
PLAN_NUMBER = "plan.number"  # every tool call (span, event): its plan, 0 = none; a plan's span: its number
PLAN_STEPS = "plan.steps"  # the span that reports a plan: its number of steps
PLAN_HASH = "plan.hash"  # the span that reports a plan: fingerprint of its steps' text, if passed
PLAN_STEP_INDEX = "plan.step_index"  # the tool call that marks a step (span, event): the step
PLAN_STEP_MARK_STATUS = "plan.step_mark_status"  # the tool call that marks a step (span, event): a StepMarkStatus
# On agent_run and in the summary, only when the run reported a plan or a step. Lists of objects: the
# detail the dashboards read with SQL (JSON_TABLE); Tempo does not search inside, the spans above are
# for that.
PLAN_PLANS = "plan.plans"  # one per plan, in order: steps, declared_by (agent), hash (if passed), after_s
# one per step_done or step_cancelled call, in order: plan, step, status (a StepMarkStatus), tools (the step's tool
# calls, qualified names), errors (those that failed), duration_s (since the previous mark of the plan, or the plan)
PLAN_MARKS = "plan.marks"
PLAN_TRAILING_TOOLS = "plan.trailing_tools"  # tool calls after the last plan's last step (or the plan)
# The verdict on the message's last plan (the earlier ones were replaced: a replan is no anomaly), computed once
# from plan.plans and plan.marks as recorded, which stay for the detail.
PLAN_COUNT = "plan.count"  # the plans reported (more than 1: replanned)
PLAN_PLANNER = "plan.planner"  # the agent that created the last plan
PLAN_STATUS = "plan.status"  # PlanStatus
PLAN_ANOMALIES = "plan.anomalies"  # PlanAnomaly values (string[]), only if anomalous


class PlanStatus(StrEnum):
    """plan.status."""

    RESPECTED = "respected"  # every step of the last plan done, once each
    ANOMALOUS = "anomalous"  # one or more PlanAnomaly


class PlanAnomaly(StrEnum):
    """plan.anomalies, in this order."""

    STEPS_WITHOUT_PLAN = "steps_without_plan"  # a step marked for no reported plan
    EMPTY_PLAN = "empty_plan"  # the last plan has no step
    NOT_FINISHED = "not_finished"  # a step of the last plan never marked
    CANCELLED_STEPS = "cancelled_steps"  # a step of the last plan only given up
    EXTRA_MARKS = "extra_marks"  # a step of the last plan marked more than once, or outside it


# The message's keys on agent_run and in the summary: reported by the app (its context, api/messages.py), or
# read by the package in the question (language, intent).
RUN_METADATA_KEYS = (
    USER_ID,
    SESSION_ID,
    TRACE_ORIGIN,
    SESSION_TURN_INDEX,
    REQUEST_LANGUAGE,
    REQUEST_INTENT,
)

# --- Events: the name is in the log record's EventName field (OTel semantic conventions; the
# event.name attribute is deprecated), never in an attribute. Alloy indexes it in Loki.


class EventName(StrEnum):
    """The events the package writes; their fields are in the sections below."""

    AGENT_RUN_SUMMARY = "agent_run.summary"
    TOOL_CALL_SUMMARY = "tool_call.summary"
    LLM_CALL_SUMMARY = "llm_call.summary"
    TELEMETRY_ISSUE = "telemetry.issue"


# Run summary event (EventName.AGENT_RUN_SUMMARY: one OTLP log record per agent_run, never sampled).
# Its own fields, besides the correlation, the message's keys and the totals of tokens.
RUN_FINAL_AGENT = "run.final_agent"  # the agent that answered
RUN_STARTED_AT_S = "run.started_at_s"  # Unix time: a session's duration = last end - first start
RUN_ENDED_AT_S = "run.ended_at_s"
RUN_HOUR_LOCAL = "run.hour_local"  # hour of the end, local time (LogQL cannot group by hour)
RUN_SPANS = "run.spans"
RUN_LLM_CALLS = "run.llm_calls"
RUN_TOOL_CALLS = "run.tool_calls"
RUN_TOOL_ERRORS = "run.tool_errors"
RUN_TURNS = "run.turns"
RUN_HANDOFFS = "run.handoffs"
RUN_MCP_LIST_TOOLS = "run.mcp_list_tools"

# --- Tool call event (EventName.TOOL_CALL_SUMMARY: one OTLP log record per tool call, never sampled)
# The event log of tool paths: Sankey, graph, matrix, frequent sequences (any analysis tool reads it:
# case = session, activity = tool, order = session.turn_index then run.tool_index).
# Counted in Loki over any period.
RUN_TOOL_INDEX = "run.tool_index"  # 1, 2... rank of the tool call within the run (one message)
# Paths stay within one message: the first tool of the next message answers a new user question,
# it does not follow from the agent's last tool. Order in the session: session.turn_index, then
# run.tool_index. No state is kept from one message to the next.
# The last TOOL_CHAIN_MAX tools of the message, this call included, oldest first (string[]): its
# second to last is the tool called just before. A dashboard keeps its last k tools and counts them:
# the most frequent contiguous sequences of length k the agent chains by itself, candidates to merge
# into one tool. A failed call carries error.type.
TOOL_CHAIN = "tool.chain"
TOOL_CHAIN_MAX = 10

# --- Model call event (EventName.LLM_CALL_SUMMARY: one OTLP log record per model call, never sampled)
# Where the input tokens go, per agent and model: the request's shape (request_shape.py), measured by
# the package's model wrapper just before the call, in characters of the JSON sent (no content, no
# tokenizer: dashboards show each part's share of the characters sent). Its three parts are those of
# the GenAI conventions' content attributes (system instructions, tool definitions, input messages).
# And the fingerprints of the prefix: an agent whose fingerprints change from one call to the next
# cannot use a provider's prompt cache (a random path in its instructions...). Also on the llm_call span.
RUN_LLM_CALL_INDEX = "run.llm_call_index"  # 1, 2... rank of the model call within the run (one message)
LLM_REQUEST_INSTRUCTIONS_SIZE = "llm.request.instructions.size"  # system prompt (and system messages)
LLM_REQUEST_TOOLS_SIZE = "llm.request.tools.size"  # tool definitions (handoffs included): name, schema...
LLM_REQUEST_MESSAGES_SIZE = "llm.request.messages.size"  # all messages: tool calls and results included
# messages.size minus that of the previous model call of the same message (none on the first call: no
# state across messages): what each call adds (a tool call and its result), negative when the app
# compresses the history. Each session compared to itself, its mean per message and call rank does not
# mix sessions that stop at different calls.
LLM_REQUEST_MESSAGES_GROWTH = "llm.request.messages.growth"
LLM_REQUEST_INSTRUCTIONS_HASH = "llm.request.instructions.hash"  # SHA-256 of the instructions, truncated
LLM_REQUEST_TOOLS_HASH = "llm.request.tools.hash"  # SHA-256 of the tool definitions, truncated
# Which part of the prefix changed since the same agent's previous model call in the message (none on
# its first call: no state across messages): a prefix changing at every call (a random path in the
# instructions...) defeats the provider's prompt cache. Counted, never a series per fingerprint.
LLM_REQUEST_PREFIX_CHANGED = "llm.request.prefix.changed"  # PrefixChange


class PrefixChange(StrEnum):
    """llm.request.prefix.changed."""

    UNCHANGED = "none"
    INSTRUCTIONS = "instructions"
    TOOLS = "tools"
    BOTH = "both"


# --- Package health (_core/logger.py: one OTLP log record per problem) ------------------------
# Every warning and error of the package itself carries EventName.TELEMETRY_ISSUE, whatever its module: Loki
# indexes it (label event_name). The OpenTelemetry SDK's own warnings keep their logger (scope_name opentelemetry.*).
# The instrumentation scope of the package's spans, metrics and logs, and the name of its Python logger.
INSTRUMENTATION_NAME = "ohmnicall"


# --- Metrics ----------------------------------------------------------------------------------
class MetricName(StrEnum):
    """The GenAI client metrics (OTel semantic conventions)."""

    OPERATION_DURATION = "gen_ai.client.operation.duration"
    TOKEN_USAGE = "gen_ai.client.token.usage"


# --- LiteLLM proxy: it alone prices model calls ------------------------------------------------
# The package sends the caller's context in HTTP headers of each model call (proxy.py), which LiteLLM
# reads with no configuration and does not send on to the model's provider; the application comes
# from the virtual key (its alias, named like service.namespace). The package never sees the key.
PROXY_USER_HEADER = "x-litellm-end-user-id"  # user.id (pseudonym) -> LiteLLM end_user
PROXY_SESSION_HEADER = "x-litellm-session-id"  # session.id (pseudonym) -> LiteLLM session_id
PROXY_AGENT_HEADER = "x-litellm-agent-id"  # gen_ai.agent.name -> LiteLLM agent_id
PROXY_TAGS_HEADER = "x-litellm-tags"  # comma-separated -> LiteLLM request_tags
PROXY_TAG_ORIGIN = "origin:"  # + trace.origin (Origin.USER by default), on every run: the daily totals by tag
# The proxy itself sends no telemetry (no OTel callback): everything above lands in its database.
