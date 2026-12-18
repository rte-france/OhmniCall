# ohmnicall

Shared OpenTelemetry instrumentation for LLM agent applications: traces, metrics and logs following a single [convention](docs/convention.md), sent over OTLP to a collector (Grafana Alloy).

- Supported SDKs: [openai-agents](https://github.com/openai/openai-agents-python), [Pydantic AI](https://ai.pydantic.dev), and the [OpenAI Python SDK](https://github.com/openai/openai-python) alone.
- User and session identifiers are pseudonymized at the source (HMAC).
- Conversation content (prompts, answers, tool arguments) is written only when `TELEMETRY_CAPTURE_MESSAGE_CONTENT=true`.
- Installed but not configured, the package does not change how the application behaves.

## Documentation

| Read | To |
|---|---|
| [Getting started](docs/guides/getting-started.md) | install, configure and start the package, report each message |
| [openai-agents](docs/guides/openai-agents.md), [Pydantic AI](docs/guides/pydantic-ai.md), [OpenAI SDK alone](docs/guides/openai.md) | instrument an application, with code for every case and a checklist |
| [Convention](docs/convention.md) | what the package emits: spans, attributes, events, metrics (for dashboards) |
| [AGENTS.md](AGENTS.md) | coding agents: integrating the package, or changing it |
| [CONTRIBUTING.md](CONTRIBUTING.md) | develop the package: setup, checks, layout, pull requests |

## Installation

In the application's directory, with the extra of its SDK (`openai-agents`, `pydantic-ai` or `openai`):

```bash
uv add "ohmnicall[openai-agents] @ git+https://github.com/rte-france/OhmniCall.git@v0.2.0"
```

Python 3.12 or later.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Mozilla Public License 2.0](LICENSE.md).
