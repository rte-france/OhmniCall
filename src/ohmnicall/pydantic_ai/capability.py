#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's Pydantic AI capability: each agent run, model request and tool call, reported to the
recorder (core/recording/recorder.py).

One capability per agent (`capabilities=[telemetry_capability()]`), with Pydantic AI's own
instrumentation off. Its hooks see everything the convention needs:
- wrap_run: the run (agent_run, and an agent span named after the agent). A run started inside a
  run already known (an agent called from a tool) is that run's sub-run;
- wrap_model_request: each model call (llm_call): the request's shape before it, in the neutral form;
  the caller's context for a LiteLLM proxy, in the headers of its model settings; then the model, the
  tokens and the content (the recorder writes it only when content is on);
- wrap_tool_execute: each tool call (tool_call): the fingerprint of the arguments as the model sent
  them, the error type of a failed call.
Where the application's code runs (for telemetry.plan / step_done / @traced_tool) is a context
variable set by these hooks: Pydantic AI hands it down to the run's model requests and tool calls.
Pydantic AI has no turns, handoffs or guardrails; MCP tools are reported as tools, without their
server, which their tool definitions do not name.
"""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, override

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackCause,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from ..core.analysis import content, fingerprint, request_shape
from ..core.api.current_span import current_span, stamp
from ..core.conventions import TOOL_ARGS_HASH, ErrorType, Role, SpanName
from ..core.correlation import proxy
from ..core.errors.classification import classify
from ..core.logger import logger
from ..core.recording import CurrentSpan, Recorder, RunKey, SpanEnd, SpanKey, Usage, new_span_key
from ..core.util.context_variables import reset_context_variable
from ..core.util.guard import telemetry_guard

RUN_TIMED_OUT = "The agent run timed out."  # Pydantic AI's RunTimedOut message

# A retry's cause (RetryInfo.cause): the response had no output. Typed as Pydantic AI's causes, so
# pyright fails if Pydantic AI renames it.
NO_OUTPUT_CAUSE: RetryFeedbackCause = "no_output"


@dataclasses.dataclass(frozen=True)
class RunInProgress:
    """A Pydantic AI run in progress: its agent span, and the tool call in progress in it."""

    run_key: RunKey
    span_key: SpanKey  # the agent span, or the tool call in progress
    agent_name: str | None
    tool_name: str | None = None
    since: int = 0  # stamp() (py) when it became current


current: ContextVar[RunInProgress | None] = ContextVar("telemetry_pydantic_ai", default=None)


def current_run_span() -> CurrentSpan | None:
    where = current.get()
    return None if where is None else CurrentSpan(where.run_key, where.span_key, where.tool_name, where.since)


def _text(content_: Any) -> str:
    if isinstance(content_, str):
        return content_
    if isinstance(content_, Iterable):
        return "\n".join(item for item in content_ if isinstance(item, str))
    return str(content_)


def _chat_messages(messages: Iterable[ModelMessage]) -> list[dict[str, Any]]:
    """The run's messages as Chat Completions messages, the neutral form of the request."""
    chat: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            chat.append(_response_message(msg))
            continue
        for part in msg.parts:
            match part:
                case SystemPromptPart():
                    chat.append({"role": Role.SYSTEM, "content": part.content})
                case UserPromptPart():
                    chat.append({"role": Role.USER, "content": _text(part.content)})
                case ToolReturnPart():  # a retried tool call included (outcome="retried")
                    chat.append(
                        {
                            "role": Role.TOOL,
                            "tool_call_id": part.tool_call_id,
                            "content": part.model_response_str(),
                        }
                    )
                case RetryFeedbackPart():
                    # A retry that answers no tool call: the models send it as a user message, or as
                    # a system one when the response had no output.
                    role = Role.SYSTEM if part.retry.cause == NO_OUTPUT_CAUSE else Role.USER
                    chat.append({"role": role, "content": part.model_response()})
                case _:  # the other parts (speech, history deltas, compaction...): not in the neutral form
                    pass
    return chat


def _response_message(response: ModelResponse) -> dict[str, Any]:
    text = "".join(part.content for part in response.parts if isinstance(part, TextPart))
    calls = [
        {
            "id": part.tool_call_id,
            "type": "function",
            "function": {"name": part.tool_name, "arguments": part.args_as_json_str()},
        }
        for part in response.parts
        if isinstance(part, ToolCallPart)
    ]
    return {"role": Role.ASSISTANT, "content": text or None, **({"tool_calls": calls} if calls else {})}


def _instructions(messages: list[ModelMessage]) -> str | None:
    """The instructions sent with the request: those of its last request message."""
    for msg in reversed(messages):
        if isinstance(msg, ModelRequest):
            return msg.instructions
    return None


def _tools(parameters: Any) -> list[dict[str, Any]]:
    definitions = [*parameters.function_tools, *parameters.output_tools]
    return [
        {
            key: value
            for key, value in (
                ("name", tool.name),
                ("description", tool.description),
                ("parameters", tool.parameters_json_schema),
            )
            if value is not None
        }
        for tool in definitions
    ]


def _usage(usage: Any) -> Usage | None:
    if usage is None:
        return None
    reasoning = usage.output_reasoning_tokens or usage.details.get("reasoning_tokens")
    return Usage(
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cached_tokens=usage.cache_read_tokens or 0,
        cache_write_tokens=usage.cache_write_tokens,
        reasoning_tokens=reasoning,
    )


def _proxied(request_context: Any, agent: str | None) -> Any:
    """The request with the caller's context for a LiteLLM proxy (core/correlation/proxy.py), in the headers of
    its model settings."""
    settings: dict[str, Any] = dict(request_context.model_settings or {})
    settings["extra_headers"] = {**(settings.get("extra_headers") or {}), **proxy.headers(agent)}
    return dataclasses.replace(request_context, model_settings=settings)


@dataclasses.dataclass
class TelemetryCapability(AbstractCapability[Any]):
    """Reports each run of the agent it is given to, its model requests and tool calls, to the recorder."""

    recorder: Recorder

    @override
    async def wrap_run(self, ctx: Any, *, handler: Any) -> Any:
        recorder = self.recorder
        agent = getattr(getattr(ctx, "agent", None), "name", None)
        outer = current_span()
        if outer is None:  # the developer forgot run(): nothing of this run is recorded
            logger.issue(
                "a Pydantic AI run outside run(), not recorded: put ohmnicall.pydantic_ai.run() around the code that "
                "runs it"
            )
            return await handler()
        run_key, parent = outer.run_key, outer.span_key  # the application's run(), or the run of a calling agent
        run_span, agent_span = new_span_key(), new_span_key()
        recorder.start_span(run_key, run_span, parent, SpanName.AGENT_RUN)
        recorder.start_span(run_key, agent_span, run_span, SpanName.AGENT, agent_name=agent)
        token = current.set(RunInProgress(run_key, agent_span, agent, since=stamp()))
        end = SpanEnd()
        try:
            return await handler()
        except Exception as error:
            end.error, end.error_type = str(error) or type(error).__name__, classify(error, ErrorType.OTHER)
            raise
        except BaseException:
            # Cancelled: by the run's own time limit (Pydantic AI then raises RunTimedOut outside this hook), or by
            # the caller, who left a streamed run before its end.
            remaining_time = 0.0
            with telemetry_guard("Pydantic AI time limit"):
                remaining_time = ctx.remaining_time() or 0.0
            if remaining_time < 0:
                end.error, end.error_type = RUN_TIMED_OUT, ErrorType.TIMEOUT
            else:
                recorder.mark_interrupted(run_key)
            raise
        finally:
            reset_context_variable(current, token)
            recorder.end_span(run_key, agent_span, end)
            recorder.end_span(run_key, run_span, SpanEnd())

    @override
    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> Any:
        recorder, where = self.recorder, current.get()
        if where is None:
            return await handler(request_context)
        span_key = new_span_key()
        chat: list[dict[str, Any]] = []
        instructions: str | None = None
        shape: request_shape.RequestShape | None = None
        with telemetry_guard("Pydantic AI request shape"):
            chat = _chat_messages(request_context.messages)
            instructions = _instructions(request_context.messages)
            tools = _tools(request_context.model_request_parameters)
            shape = request_shape.measure(instructions, tools, chat)
        request_shape.hand_over(shape)
        recorder.start_span(where.run_key, span_key, where.span_key, SpanName.LLM_CALL)
        end = SpanEnd(request_model=getattr(request_context.model, "model_name", None))
        inputs: dict[str, str] = {}
        with telemetry_guard("Pydantic AI content"):
            inputs = content.chat_input(_with_instructions(instructions, chat))
        proxied = request_context
        with telemetry_guard("Pydantic AI proxy context"):
            proxied = _proxied(request_context, where.agent_name)
        try:
            response = await handler(proxied)
        except Exception as error:
            end.error, end.error_type = str(error) or type(error).__name__, classify(error, ErrorType.MODEL)
            raise
        else:
            with telemetry_guard("Pydantic AI usage"):
                end.usage = _usage(response.usage)
            end.content = inputs
            with telemetry_guard("Pydantic AI content"):
                end.content = {**inputs, **content.chat_output([_response_message(response)])}
            return response
        finally:
            recorder.end_span(where.run_key, span_key, end)

    @override
    async def on_model_request_error(self, ctx: Any, *, request_context: Any, error: Exception) -> Any:
        """Raises the error unchanged. Defined so that Pydantic AI opens a streamed request in wrap_model_request,
        before handing the stream over: a failure to open it is then raised there, and its llm_call gets its type;
        otherwise the stream opens in the consumer's task, which cancels wrap_model_request without the error."""
        raise error

    @override
    async def wrap_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
        recorder, where = self.recorder, current.get()
        if where is None:
            return await handler(args)
        span_key = new_span_key()
        recorder.start_span(where.run_key, span_key, where.span_key, SpanName.TOOL_CALL, tool_name=call.tool_name)
        arguments: dict[str, Any] = {}
        with telemetry_guard("Pydantic AI tool arguments"):
            arguments = call.args_as_dict()
        recorder.annotate(span_key, {TOOL_ARGS_HASH: fingerprint.args_hash(call.tool_name, arguments)})
        token = current.set(dataclasses.replace(where, span_key=span_key, tool_name=call.tool_name, since=stamp()))
        end, result = SpanEnd(), None
        try:
            result = await handler(args)
            return result
        except Exception as error:
            end.error = str(error) or type(error).__name__
            end.error_type = classify(error, ErrorType.TOOL)
            raise
        finally:
            reset_context_variable(current, token)
            with telemetry_guard("Pydantic AI content"):
                end.content = content.tool_call(content.json_text(arguments), result)
            recorder.end_span(where.run_key, span_key, end)


def _with_instructions(instructions: str | None, chat: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [{"role": Role.SYSTEM, "content": instructions}, *chat] if instructions else list(chat)
