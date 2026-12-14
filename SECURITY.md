# Security Policy

## Supported Versions

ohmnicall is in alpha. Security fixes are made on the `main` branch and shipped in the next release; older versions
are not patched.

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Report them privately, by either:

- opening a [private security advisory](https://github.com/rte-france/OhmniCall/security/advisories/new) on GitHub
  (preferred);
- or emailing [d2ia-iagen-agents.dia2@rte-france.com](mailto:d2ia-iagen-agents.dia2@rte-france.com).

Please include:

- a description of the vulnerability and its impact;
- the affected version or commit, and the configuration needed to reproduce it;
- steps to reproduce, or a proof of concept;
- any suggested fix or mitigation.

We will acknowledge your report, keep you informed of its progress, and credit you in the advisory unless you prefer
to remain anonymous. Please give us reasonable time to release a fix before disclosing the issue publicly.

## Deployment Notes

ohmnicall sends an application's telemetry to an OpenTelemetry collector. When you deploy it:

- set `PSEUDONYMIZATION_KEY` to a random secret of your own, kept in a secret manager and never committed: anyone who
  holds it can link the pseudonyms in the telemetry back to user and session identifiers;
- keep `TELEMETRY_CAPTURE_MESSAGE_CONTENT=false` unless the conversations may be stored: with `true`, prompts,
  answers and tool arguments are written into the telemetry;
- keep the collector on a trusted network, or behind TLS and authentication: the package refuses to send telemetry to
  any other host than the collector's, but it does not secure the collector itself.
