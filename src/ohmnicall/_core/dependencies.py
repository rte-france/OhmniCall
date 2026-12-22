#  Copyright (c) 2026, RTE (http://www.rte-france.com)
#  This Source Code Form is subject to the terms of the Mozilla Public
#  License, v. 2.0. If a copy of the MPL was not distributed with this
#  file, You can obtain one at http://mozilla.org/MPL/2.0/.
#  SPDX-License-Identifier: MPL-2.0

"""The libraries the package uses when the application has them, and their detection: dependency_status() runs a
dependency's checks in order, importing nothing, and the first one it fails says why the package cannot use it."""

import functools
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

# The Windows stub of url2pathname points to nturl2path, deprecated in 3.14 in favour of this very function.
from urllib.request import url2pathname  # pyright: ignore[reportDeprecated]

from packaging.requirements import Requirement

# The package's own distribution: its installed metadata lists what each of its extras requires.
PACKAGE_DISTRIBUTION = "ohmnicall"


class Dependency(NamedTuple):
    """A library the package uses when the application has it: the module the application imports and, for an agent
    SDK the package has an adapter for, the package's extra whose versions the adapter needs. Without an extra, any
    version is used, whichever distribution provides it."""

    module: str
    extra: str | None = None


# The HTTP clients whose transport errors the package knows, with the same classes: httpx2, the OpenAI client's;
# httpx, the MCP SDK's and many tools'.
HTTPX = Dependency("httpx")
HTTPX2 = Dependency("httpx2")
HTTP_CLIENTS = (HTTPX, HTTPX2)
# The OpenAI client, whose exception classes the package knows.
OPENAI = Dependency("openai")
# The MCP SDK 2, whose error codes the package's rules know: its exceptions, and its codes in mcp_types, a distribution
# of its own that can be installed without the SDK.
MCP_SDK = Dependency("mcp")
MCP_TYPES = Dependency("mcp_types")
# FastMCP (the module of the fastmcp and fastmcp-slim distributions), Pydantic AI's MCP client: its own spans are
# disabled.
FASTMCP = Dependency("fastmcp")
# FastAPI, and the OpenTelemetry instrumentation of its apps the package's fastapi extra installs.
FASTAPI = Dependency("fastapi")
FASTAPI_INSTRUMENTATION = Dependency("opentelemetry.instrumentation.fastapi")
# The agent SDKs the package has an adapter for: the adapter reads their internals, so their extra pins the versions.
OPENAI_AGENTS = Dependency("agents", extra="openai-agents")
PYDANTIC_AI = Dependency("pydantic_ai", extra="pydantic-ai")


class DependencyStatus(NamedTuple):
    """What the checks of a dependency found: the dependency, whether `import <module>` gives its own module,
    whatever its version, and the problem that keeps the package from using it (None when there is none, or the
    dependency is absent)."""

    dependency: Dependency
    is_importable: bool
    problem: str | None = None

    @property
    def is_usable(self) -> bool:
        """Whether the package can use the dependency: importable, without a problem."""
        return self.is_importable and self.problem is None


@functools.cache
def dependency_status(dependency: Dependency) -> DependencyStatus:
    """The dependency's status: its checks run in order, and the first one it fails stops them, with its problem.
    Each dependency is checked once per process: what is installed does not change while the application runs."""
    # 1. Python finds the module. Without an extra, that is enough.
    if importlib.util.find_spec(dependency.module) is None:
        return DependencyStatus(dependency, is_importable=False)
    if dependency.extra is None:
        return DependencyStatus(dependency, is_importable=True)
    requirements = _extra_requirements(dependency.extra)
    if requirements is None:
        return DependencyStatus(
            dependency,
            is_importable=True,
            problem=f"the package's installed metadata ({PACKAGE_DISTRIBUTION}) is missing: the versions of"
            f" {dependency.module} its extra {dependency.extra} allows cannot be checked (install the package, do not"
            " copy its sources)",
        )
    allowed = ", ".join(f"{requirement.name}{requirement.specifier}" for requirement in requirements)
    distributions = [
        distribution
        for requirement in requirements
        if (distribution := _installed_distribution(requirement.name)) is not None
    ]
    # 2. A distribution the extra requires is installed. Otherwise the module is the application's own, and the
    # dependency is absent, which is no problem.
    if not distributions:
        return DependencyStatus(dependency, is_importable=False)
    # 3. The module Python finds is that distribution's, not another one of that name.
    if not any(_is_module_of(distribution, dependency.module) for distribution in distributions):
        return DependencyStatus(
            dependency,
            is_importable=False,
            problem=f"the module {dependency.module} Python imports is not the one the package's extra"
            f" {dependency.extra} installs ({allowed}), but another one of that name (a package of the application's?)",
        )
    # 4. Every distribution the extra requires is installed, in a version it allows.
    unsatisfied = [requirement for requirement in requirements if not _is_satisfied(requirement)]
    if unsatisfied:
        found = ", ".join(_installed_version(requirement.name) for requirement in unsatisfied)
        return DependencyStatus(
            dependency,
            is_importable=True,
            problem=f"the package's extra {dependency.extra} allows {allowed}, but finds {found}",
        )
    return DependencyStatus(dependency, is_importable=True)


def _extra_requirements(extra: str) -> list[Requirement] | None:
    """What the package's extra requires, read in the package's installed metadata; None without that metadata (its
    sources copied, not installed). Which extras were asked for at installation is recorded nowhere: an application
    may install the library without the extra."""
    try:
        requirements = [Requirement(text) for text in importlib.metadata.requires(PACKAGE_DISTRIBUTION) or []]
    except importlib.metadata.PackageNotFoundError:
        return None
    # In the extra: its marker holds with the extra and not without it (a marker may also name a platform).
    return [
        requirement
        for requirement in requirements
        if requirement.marker is not None
        and requirement.marker.evaluate({"extra": extra})
        and not requirement.marker.evaluate({"extra": ""})
    ]


def _installed_distribution(name: str) -> importlib.metadata.Distribution | None:
    """The installed distribution of that name, None when it is not installed."""
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _installed_version(name: str) -> str:
    """The distribution's name and installed version, as a problem quotes them."""
    distribution = _installed_distribution(name)
    return f"{name} {distribution.version}" if distribution is not None else f"no {name}"


def _is_module_of(distribution: importlib.metadata.Distribution, module: str) -> bool:
    """Whether the module Python finds under that name is the distribution's package, not another one of that name:
    the package's file where the distribution installed it, or in its project for an editable install."""
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        return False
    module_file = Path(spec.origin).resolve()
    package_file = Path(str(distribution.locate_file(f"{module.replace('.', '/')}/__init__.py"))).resolve()
    if module_file == package_file:
        return True
    project = _editable_project(distribution)
    return project is not None and module_file.is_relative_to(project)


def _editable_project(distribution: importlib.metadata.Distribution) -> Path | None:
    """The project directory of a distribution installed in editable mode, read in the direct_url.json its installer
    wrote (PEP 610); None for any other installation."""
    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text is None:
        return None
    direct_url = json.loads(direct_url_text)
    if not direct_url.get("dir_info", {}).get("editable", False):
        return None
    return Path(url2pathname(urlparse(direct_url["url"]).path)).resolve()  # pyright: ignore[reportDeprecated]


def _is_satisfied(requirement: Requirement) -> bool:
    """Whether the requirement's distribution is installed in a version it allows, pre-releases included."""
    distribution = _installed_distribution(requirement.name)
    return distribution is not None and requirement.specifier.contains(distribution.version, prereleases=True)
