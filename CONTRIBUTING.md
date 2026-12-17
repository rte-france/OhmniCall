# Contributing to ohmnicall

How to set up the package for development, run its checks, find your way in the code and submit a change.

By participating in this project, you agree to abide by its [Code of Conduct](CODE_OF_CONDUCT.md).

## Project status

ohmnicall is in alpha: its functions, its configuration and the convention it emits may change between releases. If
you plan a large contribution, open an issue first to discuss the design before writing code.

## Reporting issues

Use the [GitHub issue tracker](https://github.com/rte-france/OhmniCall/issues). For a bug, give your OS and Python
version, the ohmnicall version or commit, the SDK and its version, minimal steps to reproduce, and the full error
message. Remove API keys, tokens, identifiers and internal hostnames from what you paste.

**Do not report security vulnerabilities in public issues**: see [SECURITY.md](SECURITY.md).

## Setting up

Requirements: Python 3.12 or later, [uv](https://docs.astral.sh/uv/) and git.

```bash
git clone https://github.com/rte-france/OhmniCall.git
cd OhmniCall
uv sync --all-extras
```

`uv sync --all-extras` creates `.venv` with every SDK and the development tools; pyright and VS Code's Pylance look
there (`[tool.pyright]` in `pyproject.toml`).

In VS Code, with the Python and Ruff extensions, start from the shared settings (format and sort imports on save,
pytest, generated folders hidden), then change your copy as you like:

```bash
cp .vscode/settings.tpl.json .vscode/settings.json
```

## Running the checks

```bash
# Every test, with every SDK installed by uv sync --all-extras
uv run pytest
uv run ruff check .
uv run ruff format .
uv run pyright
```

An application installs the package with the extra of its SDK only, and the CI runs each SDK's tests on such an
installation (`.github/workflows/ci.yml`). To do the same locally, in a temporary environment:

```bash
# The core without any SDK installed
uv run --isolated --extra dev pytest tests/core
# The core and the openai-agents adapter, with openai-agents only
uv run --isolated --extra dev --extra openai-agents pytest tests/core tests/openai_agents
# The core and the OpenAI client adapter, with the OpenAI SDK only
uv run --isolated --extra dev --extra openai pytest tests/core tests/openai
# The core and the Pydantic AI adapter, with Pydantic AI and its OpenAI model only
uv run --isolated --extra dev --extra pydantic-ai --with "pydantic-ai-slim[openai]" pytest tests/core tests/pydantic_ai
```

A change that fails the tests, Ruff or pyright is not merged.

## Trying your copy in an application

In the application's environment, install your local copy as editable, with the extra of its SDK: a change in the
package takes effect without reinstalling.

```bash
uv pip install -e "/path/to/OhmniCall[openai-agents]"
```

A `uv sync` of the application puts back the version its `pyproject.toml` asks for: run the command again after it.

## Design rules

- `_core/` is internal, as its underscore says: what an application may use is exported by `ohmnicall` and by
  its adapters' modules. It depends on no SDK; an adapter only translates its SDK's events into the recorder's.
- The code, `docs/convention.md` (what the package emits) and `docs/guides/` (how an application uses it) change
  together.
- A new adapter adds its runner to `tests/cross_sdk/scenarios.py`: the contract test checks the convention on every
  SDK. Tests never reach the network: model calls go to `tests/fake_openai.py`.

## Coding guidelines

- Every change comes with its tests. A test simulates the network only, never an SDK: the SDKs run as in production against the in-memory OpenAI server (`tests/fake_openai.py`; openai-agents through `tests/openai_agents/served.py`). A model class of the test's own is for a test of the application's own models only.
- Code, comments and docs in American English. Comments and docs say what the package does, not its history or its
  plans: the history is in the CHANGELOG.
- Every Python file starts with the license header (MPL-2.0, RTE copyright): copy it from a neighboring file;
  `tests/test_license_header.py` checks it.
- Import the names a module uses (`from ..conventions import GEN_AI_AGENT_NAME, Role`), not the module as a namespace.
  Except: functions named after their module (`request_shape.take()`, `messages.current()`,
  `json.dumps`).
- Code that runs while the application handles a message never tests whether the package is set up. Each notion
  (message, run, plan, tool call) has an interface, an abstract class named `Abstract…` in `_core/interfaces.py`
  (`AbstractMessageTelemetry`, `AbstractRunTelemetry`, `AbstractPlanTelemetry`, `AbstractToolTelemetry`), and two
  implementations: one whose methods do nothing, silently, named `NoOp…` and gathered in `_core/no_op.py`, and one under
  the plain name, in its notion's module in `_core/api/`, with the code that records, given what it needs at
  construction (the recorder, the pseudonymizer). The package's state, typed with the interfaces, starts with the
  `NoOp…` objects and `setup()` puts the recording ones in their place; the module's functions and decorators hand
  each call to the object in the state, so an object built before `setup()` records once it ran. The `instrument_*`
  functions and `telemetry_capability()`, called once where the application builds its clients and agents, decide
  there: the capability off is Pydantic AI's own base capability, which changes nothing.
- A value from a known set (an attribute's values, an API's types): a `StrEnum` member, never a string written in the
  code.
- What `setup()` sets lives in one object, the package's state (`_core/state.py`, `PackageState`), which the modules
  read at each call (`get_global_state()`): never in a module's own variable (a test runs `setup()` in a new process
  and fails on any variable it changes). A new setting is a field of `PackageState`, copied by its `copy()` if
  mutable.
- A value fixed for the whole process, read from what is installed (`dependency_status()`, `library_error_classes()`):
  a module-level function decorated with `@functools.cache`, called where the value is needed, neither a field of the
  state nor a value passed from function to function. It returns an immutable value (a tuple, a `MappingProxyType`),
  which every caller shares; never on a method, whose cache would keep each instance alive. A test that changes what
  it reads calls its `cache_clear()` before and after.
- Names follow PEP 8 (Ruff's `N`): CapWords for a class, lowercase for a function, a variable or an instance
  (`_global_state = PackageState()`), uppercase for a constant.
- An `__init__.py` holds its package's docstring and re-exports only (Ruff's RUF067): the code goes in named modules.
- A private name (`_name`) stays in its module, tests included (Ruff's SLF001, pyright's `reportPrivateUsage`): another module calls a public function (`is_telemetry_started()`, `get_recorder()`). A test neither reads nor patches one: the package's fixtures (`pytest_fixtures.py`) give each test a copy of the package's state and put it back after it, and a test of the package not set up asks for `ohmnicall_without_setup`; a test checks that no `monkeypatch.setattr(module, "_name", ...)` comes back. In the package's code, an SDK's private member, read for want of a public API, carries `# noqa: SLF001` with the reason; a test never reads one, even with `noqa`: it goes through the SDK's public API or a public function of the package (`ohmnicall_telemetry.exports_to_memory_only()`).
- An object the application hands over (a model, a provider, a client, an MCP server) stays the same object, as
  OpenTelemetry's instrumentations leave it (httpx's `instrument_client`): its methods to measure are wrapped in place,
  on the instance, with `wrap_instance_method` (`_core/util/wrapping.py`, on wrapt), the wrapper passing the call on
  unchanged; it never wraps a method twice. Never a new object around it: it would lose the object's type, its
  attributes and the methods the package does not forward. A proxy (`wrapt.ObjectProxy`) only for an object the
  package returns itself (a response stream).
- Branching on an object's type (an SDK's span data, message parts...): `match` with class patterns, not an `if` /
  `elif` chain.
- Never `Any` (Ruff's TID251), nor, in `src`, a parameter without its type or a generic without its own (pyright): the
  SDK's own type when it has one, OpenTelemetry's `AttributeValue` for an attribute, `object` for a value only passed on
  or tested with `isinstance`.
- Ruff and pyright enforce the rest; read pyright's warnings (useless code) and fix those that matter.
- The package logs through `_core/logger.py` only (`logger.issue()`, `logger.info()`…), never a `logging` logger
  of its own: each log goes to the collector through OpenTelemetry's Logs API, which the application's logging
  configuration cannot stop, and to the `ohmnicall` logger for the console.
- A telemetry failure never breaks the application: the package's own work runs in `with telemetry_guard("…"):`
  (`_core/util/guard.py`), which logs the failure as a `telemetry.issue`. A value the work gives is set to its fallback
  before the block; the application's exception is raised again outside it.
- Manage dependencies with uv. A new minor release of an SDK is checked before its extra allows it.
- A web framework's instrumentation is an extra named after the framework, never a base dependency, as `fastapi` is:
  the extra installs OpenTelemetry's instrumentation, not the framework, which the application already has. Its
  `instrument_<framework>(app)` imports it at the call and raises `TelemetryConfigurationError` naming the extra when
  it is missing; `setup()` touches the framework's auto-instrumentation only when the extra is installed; the `dev`
  extra lists it, for the tests.

## Submitting a change

1. Create a branch from `main`, named after the type of change: `feat/…`, `fix/…`, `refactor/…`, `docs/…`, `test/…`
   or `chore/…`.
2. Make the change with its tests, and run the checks above.
3. For a notable change, add an entry by hand under `## [Unreleased]` at the top of [CHANGELOG.md](CHANGELOG.md)
   (`### Added`, `### Changed`, `### Fixed`; a bold one-line headline, then the explanation). Don't change the version:
   the CI bumps it, dates the section and tags the release once the pull request is merged.
4. Open a pull request against `main`: what the change does and why, with `Fixes #<number>` for a related issue.

A commit message is one short imperative line prefixed with its type (`fix: keep the tool name of a failed call`),
one logical change per commit. Sign off every commit (`git commit -s`): you certify that you wrote the change or have
the right to submit it under the project's license, as stated in the
[Developer Certificate of Origin](https://developercertificate.org/).

`uv.lock` is not versioned.

## Releasing

Each pull request merged into `main` bumps the patch version, dates the `## [Unreleased]` section of the changelog
and tags the commit `v<version>` (`.github/workflows/version-bump.yml`). A tag is published to PyPI only when a
maintainer (admin or maintain role) publishes a GitHub release for it: create the release from the tag, titled with
it (`v0.1.1`), with the changelog's section as its notes. `.github/workflows/publish.yml` then runs the whole CI on
the tag, checks that the built version matches the tag, and uploads the package with PyPI Trusted Publishing, after
the approval the `pypi` environment requires, if any.

Set up once, on PyPI: a trusted publisher for the `ohmnicall` project, repository `rte-france/OhmniCall`, workflow
`publish.yml`, environment `pypi` ([for a new project](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc),
[for an existing one](https://docs.pypi.org/trusted-publishers/adding-a-publisher)); on GitHub: the `pypi`
environment, with required reviewers if a second maintainer must approve each upload.

## License

By contributing, you agree that your contributions are licensed under the [Mozilla Public License 2.0](LICENSE.md).
