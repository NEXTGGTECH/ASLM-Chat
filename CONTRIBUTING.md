# Contributing to ASLM-Chat

Thanks for your interest in contributing to ASLM-Chat <3

This document describes how to report issues, prepare changes, and run tests

## Code of conduct

All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report unacceptable behavior to `conduct@nextggtech.com`.

## Reporting issues

- Search existing issues before opening a new one
- Use the issue templates in `.github/ISSUE_TEMPLATE/` for bug reports, feature requests, and questions
- Do not report security vulnerabilities in public issues. Follow [SECURITY.md](SECURITY.md) and use GitHub private vulnerability reporting
- Remove API keys, tokens, personal data, and other secrets from logs, screenshots, and configuration snippets

## Development setup

Requirements:

- Python 3.12, matching CI
- Git
- Network access for first-run setup

ASLM-Chat manages its Python dependencies in per-component virtual environments under `Data/venvs/`, based on [Settings/venv_requirements.json](Settings/venv_requirements.json). Prepare the project from the repository root:

```sh
python main.py first_run
```

The command generates `Settings/settings.json` and the default `MCP/mcp.json`, creates the `Skills/` directory, creates all virtual environments and installs their dependencies, downloads the required browser binaries, and applies database migrations. On Linux, installing native browser dependencies may require `sudo` or polkit authorization. The generated files and directories are ignored by Git and should not be committed.

Start the UI server with:

```sh
python main.py runserver --log
```

The server uses the configured `ui-port` setting (30000 by default); pass `--port <port>` to override it for a run.

## Running tests

The test suites mirror the GitHub Actions workflows in [.github/workflows/tests-django.yml](.github/workflows/tests-django.yml) and [.github/workflows/tests-tools.yml](.github/workflows/tests-tools.yml).

Use the virtual environment's Python executable: `Data/venvs/server/bin/python` on Linux and macOS, or `Data\venvs\server\Scripts\python.exe` on Windows.

Backend tests live in `Apps/Tests` and run in the `server` virtual environment. Install the test tools after first-run setup:

```sh
<server-python> -m pip install pytest pytest-django
```

Run the backend test groups with:

```sh
<server-python> -m pytest Apps/Tests -q
<server-python> -m pytest Apps/Tests -q -m unit
<server-python> -m pytest Apps/Tests -q -m component
<server-python> -m pytest Apps/Tests -q -m "integration or e2e"
```

Tool tests live in `Tools/<tool>/tests` and run from the corresponding tool directory. Install `pytest` into the virtual environment before running them:

| Suite | Virtual environment | Directory | pytest arguments |
| --- | --- | --- | --- |
| `context_compression` | `server` | `Tools/context_compression` | `-q -m "not integration"` |
| `deep_research` | `server` | `Tools/deep_research` | `-q` |
| `mcp-browser-agent` | `mcp-browser-agent` | `Tools/mcp-browser-agent` | `-q` |
| `mcp-sandbox` | `mcp-sandbox` | `Tools/mcp-sandbox` | `-q` |
| `mcp-web-search` | `mcp-web-search` | `Tools/mcp-web-search` | `-q` |

Tool virtual environments are located under `Data/venvs/tools/<tool>/`. Run a suite from its directory as `<venv-python> -m pytest <pytest arguments>`, using the `bin/python` or `Scripts\python.exe` executable of the listed virtual environment.

## Code and documentation

Follow the rules in [AGENTS.md](AGENTS.md):

- Write code and comments in English
- Start source files with the project license header: `# Copyright NEXTGGTECH. Elastic License 2.0.` for Python, `// Copyright NEXTGGTECH. Elastic License 2.0.` for JavaScript, and the equivalent comment syntax for other languages
- Comment every class and function, including private and nested ones. Use full sentences ending with a period, without docstrings or doc-comment blocks
- Keep comment lines within 115 characters for Python and JavaScript, and use the comment and formatting style already established in the file
- Add or update tests for behavior changes, and update migrations when models change
- When adding or changing third-party dependencies, update the pins in [Settings/venv_requirements.json](Settings/venv_requirements.json) and keep [THIRD-PARTY.md](THIRD-PARTY.md) and [NOTICES.md](NOTICES.md) in sync

Do not commit generated runtime data such as `Data/`, `Settings/settings.json`, `db.sqlite3`, virtual environments, caches, or secrets.

## Pull requests

- Open pull requests against the `dev` branch
- Keep each pull request focused on one change and include a clear description of what changed and why
- Follow the commit message style used in the repository, for example `feat:`, `fix:`, `chore:`, and `refactor:` prefixes
- Run the relevant test groups before submitting and make sure the GitHub Actions checks pass
- Do not edit the `version` field in [ASLM_Module.json](ASLM_Module.json) manually. Releases are prepared by maintainers with release pull requests to `main` titled `vG.S` or `vG.S-rc`

By contributing, you agree that your contributions are licensed under the Elastic License 2.0, the same license as this project. No Contributor License Agreement is required.
