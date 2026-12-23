#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The package's Pydantic AI capability: each agent run, model request and tool call, reported to the
recorder (_core/recording/recorder.py).

One capability per agent (`capabilities=[telemetry_capability()]`), with Pydantic AI's own
instrumentation off. Its hooks see everything the convention needs:
- wrap_run: the run (agent_run, and an agent span named after the agent). A run started inside a
  run already known (an agent called from a tool) is that run's sub-run;
- wrap_model_request: each model call (llm_call): the request's shape before it, in the neutral form;
  the caller's context for a LiteLLM proxy, in the headers of its model settings; then the model, the
  tokens and the content (the recorder writes it only when content is on);
- wrap_tool_execute: each tool call (tool_call): the fingerprint of the arguments as the model sent
  them, the error type of a failed call. A call paused, deferred or answered by a hook has not failed
  (TOOL_CONTROL_FLOW).
Where the application's code runs (for telemetry.plan / step_done / @traced_tool) is the span these hooks start
(_core/current_span.py): Pydantic AI hands the context down to the run's model requests and tool calls.
Pydantic AI has no turns, handoffs or guardrails; MCP tools are reported as tools, without their
server, which their tool definitions do not name.
"""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import override

from pydantic_ai import (
    AgentRunResult,
    ApprovalRequired,
    CallDeferred,
    ModelRequestContext,
    ModelSettings,
    RunContext,
    SkipToolExecution,
    ToolDefinition,
    ToolReturn,
)
from pydantic_ai.capabilities import (
    AbstractCapability,
    ValidatedToolArgs,
    WrapModelRequestHandler,
    WrapRunHandler,
    WrapToolExecuteHandler,
)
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
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.usage import RequestUsage

from .._core.analysis import content, fingerprint, request_shape
from .._core.conventions import ErrorType, Role, SpanName
from .._core.correlation import proxy
from .._core.current_span import current_span
from .._core.errors.classification import classify
from .._core.logger import logger
from .._core.recording import Recorder, SpanEnd, Usage
from .._core.util.guard import telemetry_guard

RUN_TIMED_OUT = "The agent run timed out."  # Pydantic AI's RunTimedOut message

# What a tool or a hook raises to ask for an approval, defer the call, or answer it without the tool: the control flow
# Pydantic AI does not count as errors.
TOOL_CONTROL_FLOW = (ApprovalRequired, CallDeferred, SkipToolExecution)

# A retry's cause (RetryInfo.cause): the response had no output. Typed as Pydantic AI's causes, so
# pyright fails if Pydantic AI renames it.
NO_OUTPUT_CAUSE: RetryFeedbackCause = "no_output"


def _text(prompt: str | Sequence[UserContent]) -> str:
    """The text of a user's prompt, without its images and files."""
    return prompt if isinstance(prompt, str) else "\n".join(item for item in prompt if isinstance(item, str))


def _chat_messages(messages: Iterable[ModelMessage]) -> list[dict[str, object]]:
    """The run's messages as Chat Completions messages, the neutral form of the request."""
    chat: list[dict[str, object]] = []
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


def _response_message(response: ModelResponse) -> dict[str, object]:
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


def _tools(parameters: ModelRequestParameters) -> list[dict[str, object]]:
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


def _usage(usage: RequestUsage) -> Usage:
    reasoning = usage.output_reasoning_tokens or usage.details.get("reasoning_tokens")
    return Usage(
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cached_tokens=usage.cache_read_tokens or 0,
        cache_write_tokens=usage.cache_write_tokens,
        reasoning_tokens=reasoning,
    )


def _proxied(request_context: ModelRequestContext, agent: str | None) -> ModelRequestContext:
    """The request with the caller's context for a LiteLLM proxy (_core/correlation/proxy.py), in the headers of
    its model settings."""
    settings = request_context.model_settings or ModelSettings()
    headers = {**(settings.get("extra_headers") or {}), **proxy.headers(agent)}
    return dataclasses.replace(request_context, model_settings={**settings, "extra_headers": headers})


@dataclasses.dataclass
class TelemetryCapability(AbstractCapability[object]):
    """Reports each run of the agent it is given to, its model requests and tool calls, to the recorder."""

    recorder: Recorder

    @override
    async def wrap_run(self, ctx: RunContext[object], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        recorder = self.recorder
        agent = ctx.agent.name if ctx.agent is not None else None
        outer = current_span()
        if outer is None:  # the developer forgot run(): nothing of this run is recorded
            logger.issue(
                "a Pydantic AI run outside run(), not recorded: put ohmnicall.pydantic_ai.run() around the code that "
                "runs it"
            )
            return await handler()
        # In the application's run(), its agents called from a tool included.
        run_span = recorder.start_span(outer, SpanName.AGENT_RUN, is_sdk_span=True)
        agent_span = recorder.start_span(run_span or outer, SpanName.AGENT, agent_name=agent, is_sdk_span=True)
        end = SpanEnd()
        try:
            return await handler()
        except Exception as error:
            end.exception_class, end.error_type = type(error), classify(error, ErrorType.OTHER)
            raise
        except BaseException:
            # Cancelled: by the run's own time limit (Pydantic AI then raises RunTimedOut outside this hook), or by
            # the caller, who left a streamed run before its end.
            remaining_time = 0.0
            with telemetry_guard("Pydantic AI time limit"):
                remaining_time = ctx.remaining_time() or 0.0
            if remaining_time < 0:
                end.error, end.error_type = RUN_TIMED_OUT, ErrorType.TIMEOUT
            elif not outer.is_sdk_span:  # a sub-agent cut short is its caller's to handle: the message's run goes on
                outer.run.interrupted = True
            raise
        finally:
            recorder.end_span(agent_span, end)
            recorder.end_span(run_span, SpanEnd())

    @override
    async def wrap_model_request(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, handler: WrapModelRequestHandler
    ) -> ModelResponse:
        recorder, agent = self.recorder, current_span()
        if agent is None:
            return await handler(request_context)
        chat: list[dict[str, object]] = []
        instructions: str | None = None
        shape: request_shape.RequestShape | None = None
        with telemetry_guard("Pydantic AI request shape"):
            chat = _chat_messages(request_context.messages)
            instructions = _instructions(request_context.messages)
            tools = _tools(request_context.model_request_parameters)
            shape = request_shape.measure(instructions, tools, chat)
        request_shape.hand_over(shape, getattr(request_context.model, "model_name", None))
        model_call = recorder.start_span(agent, SpanName.LLM_CALL, is_sdk_span=True)
        end = SpanEnd()
        with telemetry_guard("Pydantic AI content"):  # set before the call: a failed one keeps its question
            end.content = content.chat_input(_with_instructions(instructions, chat))
        proxied = request_context
        with telemetry_guard("Pydantic AI proxy context"):
            proxied = _proxied(request_context, agent.agent_name)
        try:
            response = await handler(proxied)
        except Exception as error:
            end.exception_class, end.error_type = type(error), classify(error, ErrorType.MODEL)
            raise
        else:
            with telemetry_guard("Pydantic AI usage"):
                end.usage = _usage(response.usage)
            with telemetry_guard("Pydantic AI content"):
                end.content |= content.chat_output([_response_message(response)])
            return response
        finally:
            recorder.end_span(model_call, end)

    @override
    async def on_model_request_error(
        self, ctx: RunContext[object], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        """Raises the error unchanged. Defined so that Pydantic AI opens a streamed request in wrap_model_request,
        before handing the stream over: a failure to open it is then raised there, and its llm_call gets its type;
        otherwise the stream opens in the consumer's task, which cancels wrap_model_request without the error."""
        raise error

    @override
    async def wrap_tool_execute(
        self,
        ctx: RunContext[object],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        recorder, agent = self.recorder, current_span()
        if agent is None:
            return await handler(args)
        tool_call = recorder.start_span(agent, SpanName.TOOL_CALL, tool_name=call.tool_name, is_sdk_span=True)
        arguments: dict[str, object] = {}
        with telemetry_guard("Pydantic AI tool arguments"):
            arguments = call.args_as_dict()
        recorder.record_args_hash(tool_call, fingerprint.args_hash(call.tool_name, arguments))
        end, result = SpanEnd(), None
        try:
            result = await handler(args)
            return result
        except TOOL_CONTROL_FLOW:
            raise
        except Exception as error:
            end.exception_class = type(error)
            end.error_type = classify(error, ErrorType.TOOL)
            raise
        finally:
            with telemetry_guard("Pydantic AI content"):
                end.content = content.tool_call(content.json_text(arguments), _read_by_the_model(result))
            recorder.end_span(tool_call, end)


def _read_by_the_model(result: object) -> object:
    """What the model reads of a tool's result: a ToolReturn's metadata are for the application only."""
    if not isinstance(result, ToolReturn):
        return result
    return result.return_value if result.content is None else [result.return_value, result.content]


def _with_instructions(instructions: str | None, chat: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [{"role": Role.SYSTEM, "content": instructions}, *chat] if instructions else list(chat)
