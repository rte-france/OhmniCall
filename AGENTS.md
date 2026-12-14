# AGENTS.md

Instructions for coding agents working with ohmnicall: integrating it into an application, or changing the package itself.

## Integrating the package into an application

1. Find the application's SDK:
   - `from agents import …` (`Runner.run`): openai-agents → [docs/guides/openai-agents.md](docs/guides/openai-agents.md);
   - `from pydantic_ai import …` (`Agent(...).run`): Pydantic AI → [docs/guides/pydantic-ai.md](docs/guides/pydantic-ai.md);
   - `OpenAI(` / `AsyncOpenAI(` with no agent framework: the OpenAI SDK alone → [docs/guides/openai.md](docs/guides/openai.md).
2. Follow [docs/guides/getting-started.md](docs/guides/getting-started.md), then the SDK's guide, each to the end of its checklist. Propose the table of `setup(error_classes=...)` from the application's code ([Type errors](docs/guides/getting-started.md#type-errors)).
3. Run the application's own tests: they must pass unchanged, without `setup()` (every function of the package does nothing) as with it (the package keeps the application's objects as they are, their methods wrapped in place).
4. Add the application's integration tests, with the package's pytest fixtures ([Test the integration](docs/guides/getting-started.md#test-the-integration)).

Never:

- hash or pseudonymize user or session identifiers: pass them raw to `telemetry.user_turn_context(...)` or `telemetry.background_turn_context(...)`;
- put identifiers, dates or user text in a name or label the instrumentation adds (a run name, a tool name…);
- rename the application's agents, runs or tools, or choose a model for a call left to a default: report where they depart from the practices of [getting-started.md](docs/guides/getting-started.md#requirements) and let its developers decide;
- send the application's logs over OTLP or change how it logs: they stay where it sends them, the collector receives telemetry only;
- configure another telemetry exporter or vendor, turn on Pydantic AI's own instrumentation, or set `OPENAI_AGENTS_DISABLE_TRACING`;
- log conversation content or raw identifiers;
- write `PSEUDONYMIZATION_KEY` or any secret in the code or in a committed file; document new variables in the application's environment template;
- change what the application does, or restructure its code, to fit the package: the guides show every change it needs; when they are not enough, report the gap: the package gets a new function;
- combine two SDKs in one application without the user's explicit request ([several-sdks.md](docs/guides/several-sdks.md)).

## Changing the package

Read [CONTRIBUTING.md](CONTRIBUTING.md) and follow it: setup, checks, layout, coding guidelines, branches, commits and
changelog. In addition:

- a public function the application calls at start-up (`setup()`, the `instrument_*` functions, `@traced_tool`) takes
  pydantic's `@validate_call`: a wrong argument stops the application at start-up, telemetry on or off. A function
  called while a message is handled never validates its arguments and never raises: it records the value as given,
  which may come from the model;
- a new Python file starts with the license header (MPL-2.0, RTE copyright), copied from a neighboring file;
- run the tests, Ruff and pyright before reporting a change as done;
- commit locally only: never push, never open, edit or merge a pull request; publishing is the maintainer's decision;
- never mention the coding agent: not in commit messages or trailers (no `Co-authored-by`), code comments or docs.
