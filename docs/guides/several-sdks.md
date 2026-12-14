# Several SDKs in one application

**Not recommended.** Use one SDK per application: [openai-agents](openai-agents.md), [Pydantic AI](pydantic-ai.md) or [the OpenAI SDK alone](openai.md).

The package keeps the data right when an application combines them anyway, but this behavior is **not stable**: it relies on the order in which each SDK reports the start of its runs and spans. A new version of an SDK can change that order and break it, without notice.

What the package does:

- **One run per message: the outermost one.** A run started inside another one (an openai-agents run inside an `ohmnicall.openai.run(name)`, a Pydantic AI agent called from an openai-agents tool, or the reverse) is a sub-run of it (`trace.provenance=subagent`). The message keeps one `agent_run` and one summary, which count every model and tool call.
- A library's `run()` around its own runs (retries, a time limit, runs in a row) is the same library's work: its runs inside are attempts or steps of the run (`trace.provenance=main`, under its root, `root`), not sub-runs ([Code around the agent](getting-started.md#code-around-the-agent-run)).
- **The innermost run or tool call wins.** `telemetry.plan`, `telemetry.step_done`, `telemetry.step_cancelled` and `@telemetry.traced_tool` attach to the innermost run or tool call in progress, whatever its SDK.
- **Each model call is counted once.** A client passed to `instrument_client` and also used by openai-agents or Pydantic AI leaves its calls to that SDK's adapter.

If an application must combine SDKs, check the result in the dashboards after each SDK upgrade: one run per message, the expected agents, no model call counted twice.
