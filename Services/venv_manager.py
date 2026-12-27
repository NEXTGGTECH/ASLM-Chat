# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


# Project root, the file that declares all venvs and their packages, the name of the per-venv file
# that stores the installed package hash, and the environment variable that names the active venv.
BASE_DIR = Path(__file__).resolve().parent.parent
REQUIREMENTS_FILE = BASE_DIR / "Settings" / "venv_requirements.json"
STATE_FILE_NAME = ".aslm_venv_state.json"
ACTIVE_VENV_ENV = "ASLM_CHAT_ACTIVE_VENV"

# Venv infrastructure distributions that cleanup must never uninstall, the regex for the leading
# distribution name of a requirement string, and the subprocess program that lists installed
# distributions with their requirement strings as JSON.
_PROTECTED_DISTRIBUTIONS = frozenset({"pip", "setuptools", "wheel"})
_REQUIREMENT_NAME_RE = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[([^\]]*)\])?(.*)$"
)
_EXTRA_MARKER_RE = re.compile(r"\bextra\s*==\s*['\"]([^'\"]+)['\"]")
_INSTALLED_DISTRIBUTIONS_SCRIPT = (
    "import importlib.metadata as metadata, json\n"
    "items = []\n"
    "for distribution in metadata.distributions():\n"
    "    try:\n"
    "        name = (distribution.metadata.get('Name') or '').strip()\n"
    "        requires = [str(item) for item in (distribution.requires or [])]\n"
    "    except Exception:\n"
    "        # Skip distributions with unreadable metadata.\n"
    "        continue\n"
    "    if name:\n"
    "        items.append([name, requires])\n"
    "print(json.dumps(items))\n"
)


# Format a log line for a specific venv/process.
def _log_message(message: str, *, log_prefix: str | None = None) -> str:
    prefix = "[ASLM-Chat]"
    if log_prefix:
        prefix = f"{prefix}[{log_prefix}]"
    return f"{prefix} {message}"


# Print one log line for a specific venv/process.
def _print_log(message: str, *, log_prefix: str | None = None) -> None:
    print(_log_message(message, log_prefix=log_prefix), flush=True)


# Configuration loading

# Read venv requirements from Settings/venv_requirements.json.
def load_config() -> dict[str, Any]:
    if not REQUIREMENTS_FILE.exists():
        return {"fileVersion": 1, "venvs": []}

    try:
        payload = json.loads(REQUIREMENTS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        # An unreadable or invalid file is treated like a missing one: no venvs configured.
        return {"fileVersion": 1, "venvs": []}

    return payload if isinstance(payload, dict) else {"fileVersion": 1, "venvs": []}


# Return normalized venv definitions from the requirements file. Entries without an id or a path
# are skipped; the package and tool lists are cleaned to non-empty strings.
def iter_venv_configs() -> list[dict[str, Any]]:
    raw_venvs = load_config().get("venvs", [])
    if not isinstance(raw_venvs, list):
        return []

    venvs: list[dict[str, Any]] = []
    for raw_item in raw_venvs:
        if not isinstance(raw_item, dict):
            continue

        venv_id = str(raw_item.get("id", "") or "").strip()
        relative_path = str(raw_item.get("path", "") or "").strip()
        if not venv_id or not relative_path:
            continue

        # Accept only list values for the package and tool lists.
        packages = raw_item.get("packages", [])
        if not isinstance(packages, list):
            packages = []
        packages_no_deps = raw_item.get("packagesNoDeps", [])
        if not isinstance(packages_no_deps, list):
            packages_no_deps = []
        tools = raw_item.get("tools", [])
        if not isinstance(tools, list):
            tools = []

        # "tool" is a single tool directory name, "tools" a list of them (see get_tool_venv_id).
        venvs.append(
            {
                "id": venv_id,
                "path": relative_path,
                "tool": str(raw_item.get("tool", "") or "").strip(),
                "tools": [str(tool).strip() for tool in tools if str(tool).strip()],
                "packages": [str(package).strip() for package in packages if str(package).strip()],
                "packages_no_deps": [
                    str(package).strip() for package in packages_no_deps if str(package).strip()
                ],
            }
        )

    return venvs


# Resolve one venv config by id.
def get_venv_config(venv_id: str) -> dict[str, Any] | None:
    normalized_id = str(venv_id or "").strip()
    for config in iter_venv_configs():
        if config["id"] == normalized_id:
            return config
    return None


# Resolve the venv id assigned to a tool directory name.
def get_tool_venv_id(tool_dir_name: str) -> str:
    normalized_name = str(tool_dir_name or "").strip()
    for config in iter_venv_configs():
        if config.get("tool") == normalized_name or normalized_name in config.get("tools", []):
            return str(config["id"])
    return ""


# Path resolution

# Return the absolute filesystem path for a configured venv.
def get_venv_path(venv_id: str) -> Path:
    config = get_venv_config(venv_id)
    if config is None:
        raise KeyError(f"Unknown ASLM-Chat venv: {venv_id}")

    path = Path(config["path"])
    return path if path.is_absolute() else BASE_DIR / path


# Return the Python executable inside a configured venv.
def get_venv_python(venv_id: str) -> Path:
    venv_path = get_venv_path(venv_id)
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    executable_name = "python.exe" if os.name == "nt" else "python"
    return venv_path / scripts_dir / executable_name


# Return the tool venv Python executable when the tool is mapped in config.
def get_tool_python(tool_dir_name: str) -> Path | None:
    venv_id = get_tool_venv_id(tool_dir_name)
    if not venv_id:
        return None

    python_path = get_venv_python(venv_id)
    return python_path if python_path.exists() else None


# Subprocess environments

# Prepare child-process storage without changing the host process or adding module data roots.
# On Linux, keep browser downloads in their venv and scratch files in the ASLM profile; on other
# platforms return an unchanged copy of the current environment.
def get_subprocess_environment(python_path: Path) -> dict[str, str]:
    environment = os.environ.copy()
    if not sys.platform.startswith("linux"):
        return environment

    # Browser binaries belong to the existing preserved environment, not a separate update payload.
    browsers = python_path.parent.parent / "browsers"
    environment.update({
        "XDG_CACHE_HOME": str(browsers),
        "CLOAKBROWSER_CACHE_DIR": str(browsers / "cloakbrowser"),
        "CLOAKBROWSER_AUTO_UPDATE": "false",
        "PLAYWRIGHT_BROWSERS_PATH": str(browsers / "playwright"),
        "PIP_NO_CACHE_DIR": "1",
    })

    # Use the host's short scratch path: Chromium's Unix socket names cannot fit a deep venv path.
    root = BASE_DIR.parent.parent / "Data" / "App" if BASE_DIR.parent.name == "Modules" else BASE_DIR / "Data"
    root.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TEMP", "TMP"):
        environment[key] = str(root)
    return environment


# Internal helpers

# Run one subprocess command and optionally stream output to the console.
# Return True when the command exits with code 0.
def _run(
    command: list[str],
    *,
    log: bool,
    cwd: Path | None = None,
    log_prefix: str | None = None,
) -> bool:
    working_dir = str(cwd or BASE_DIR)
    environment = get_subprocess_environment(Path(command[0]))

    # Logging mode: stream the merged stdout/stderr line by line with the log prefix.
    if log:
        try:
            process = subprocess.Popen(
                command,
                cwd=working_dir,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
            )
        except Exception as exc:
            _print_log(f"Command could not be started: {exc}", log_prefix=log_prefix)
            return False

        assert process.stdout is not None
        for line in process.stdout:
            text = line.rstrip()
            if text:
                _print_log(text, log_prefix=log_prefix)

        return_code = process.wait()
        if return_code != 0:
            _print_log(
                f"Command failed with exit code {return_code}: {' '.join(command)}",
                log_prefix=log_prefix,
            )
        return return_code == 0

    # Silent mode: capture the output and report only success or failure.
    try:
        result = subprocess.run(
            command,
            cwd=working_dir,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
    except Exception:
        # The command could not be started; the caller only needs the failure result.
        return False

    return result.returncode == 0


# Compute a stable hash for one venv package manifest.
def _packages_signature(packages: list[str], packages_no_deps: list[str] | None = None) -> str:
    payload = json.dumps(
        {"packages": packages, "packagesNoDeps": packages_no_deps or []},
        ensure_ascii=True,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Read persisted install state for one venv directory.
def _read_state(venv_path: Path) -> dict[str, Any]:
    state_path = venv_path / STATE_FILE_NAME
    if not state_path.exists():
        return {}

    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    return payload if isinstance(payload, dict) else {}


# Persist the package signature after a successful install.
def _write_state(venv_path: Path, packages: list[str], packages_no_deps: list[str] | None = None) -> None:
    state_path = venv_path / STATE_FILE_NAME
    no_deps = packages_no_deps or []
    payload = {
        "packagesHash": _packages_signature(packages, no_deps),
        "packageCount": len(packages) + len(no_deps),
    }
    state_path.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")


# Create a Python virtual environment for one configured venv id.
def _create_venv(venv_id: str, log: bool, log_prefix: str | None = None) -> bool:
    venv_path = get_venv_path(venv_id)
    venv_path.parent.mkdir(parents=True, exist_ok=True)

    if log:
        _print_log(f"Creating venv '{venv_id}' at {venv_path}", log_prefix=log_prefix)

    if importlib.util.find_spec("venv") is not None and _run(
        [sys.executable, "-m", "venv", str(venv_path)],
        log=log,
        log_prefix=log_prefix,
    ):
        return True

    # Some embeddable Python runtimes do not ship the stdlib venv module.
    _run(
        [sys.executable, "-m", "pip", "install", "--no-warn-script-location", "virtualenv"],
        log=log,
        log_prefix=log_prefix,
    )
    return _run(
        [sys.executable, "-m", "virtualenv", str(venv_path)],
        log=log,
        log_prefix=log_prefix,
    )


# Install one package list into a venv via pip.
def _pip_install(
    python_path: Path,
    packages: list[str],
    *,
    no_deps: bool,
    log: bool,
    label: str,
    log_prefix: str | None = None,
) -> bool:
    if not packages:
        return True

    # Build the pip command; no_deps installs the packages without resolving their dependencies.
    command = [
        str(python_path),
        "-m",
        "pip",
        "install",
        "--no-warn-script-location",
        "--prefer-binary",
    ]
    if no_deps:
        command.append("--no-deps")
    command.extend(packages)

    # Log what is about to be installed, then run pip.
    if log:
        suffix = " (no deps)" if no_deps else ""
        _print_log(
            f"Installing {len(packages)} package(s){suffix} into venv '{label}'",
            log_prefix=log_prefix,
        )

    return _run(command, log=log, log_prefix=log_prefix)


# Install regular and no-deps package lists for one venv id.
def _install_packages(
    venv_id: str,
    packages: list[str],
    packages_no_deps: list[str],
    log: bool,
    log_prefix: str | None = None,
) -> bool:
    if not packages and not packages_no_deps:
        return True

    python_path = get_venv_python(venv_id)
    if not python_path.exists():
        return False

    # Install the regular packages first, then the no-deps ones; stop at the first failure.
    if packages and not _pip_install(
        python_path, packages, no_deps=False, log=log, label=venv_id, log_prefix=log_prefix
    ):
        return False

    if packages_no_deps and not _pip_install(
        python_path,
        packages_no_deps,
        no_deps=True,
        log=log,
        label=venv_id,
        log_prefix=log_prefix,
    ):
        return False

    return True


# Installed package cleanup

# Normalize a distribution name the same way pip compares project names.
def _canonical_distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name or "")).strip().lower()


# Parse a requirement string into its normalized name, requested extras and marker text.
def _parse_requirement(spec: str) -> tuple[str, set[str], str] | None:
    match = _REQUIREMENT_NAME_RE.match(str(spec or ""))
    if not match:
        return None
    name = _canonical_distribution_name(match.group(1))
    extras = {
        item.strip().lower()
        for item in str(match.group(2) or "").split(",")
        if item.strip()
    }
    rest = str(match.group(3) or "")
    marker = rest.split(";", 1)[1].strip() if ";" in rest else ""
    return name, extras, marker


# Return declared distribution names mapped to the extras requested for each root.
def _declared_requirements(packages: list[str], packages_no_deps: list[str]) -> dict[str, set[str]]:
    roots: dict[str, set[str]] = {}
    for spec in [*packages, *packages_no_deps]:
        parsed = _parse_requirement(spec)
        if parsed is None:
            continue
        name, extras, _marker = parsed
        roots.setdefault(name, set()).update(extras)
    return roots


# Return installed distributions as (name, requirement strings) pairs, or None when inspection fails.
def _list_installed_distributions(python_path: Path) -> list[tuple[str, list[str]]] | None:
    try:
        completed = subprocess.run(
            [str(python_path), "-c", _INSTALLED_DISTRIBUTIONS_SCRIPT],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=get_subprocess_environment(python_path),
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if completed.returncode != 0:
        return None

    try:
        payload = json.loads(completed.stdout or "")
    except (TypeError, json.JSONDecodeError):
        return None

    if not isinstance(payload, list):
        return None

    installed: list[tuple[str, list[str]]] = []
    for item in payload:
        if not isinstance(item, list) or len(item) != 2:
            continue
        name, requires = item
        if not isinstance(name, str) or not name.strip() or not isinstance(requires, list):
            continue
        installed.append((name.strip(), [str(requirement) for requirement in requires]))
    return installed


# Return installed distribution names that are neither declared nor reachable from declared packages.
def _unused_distribution_names(
    installed: list[tuple[str, list[str]]],
    declared_roots: dict[str, set[str]],
) -> list[str]:
    by_name: dict[str, tuple[str, list[str]]] = {}
    for name, requires in installed:
        key = _canonical_distribution_name(name)
        if key and key not in by_name:
            by_name[key] = (name, requires)

    # Track active extras per distribution and walk the dependency graph from declared roots and
    # protected tooling; ignore requirements gated on extras that no parent requested.
    needed_extras: dict[str, set[str]] = {
        name: set(extras)
        for name, extras in declared_roots.items()
        if name in by_name
    }
    for name in _PROTECTED_DISTRIBUTIONS:
        if name in by_name:
            needed_extras.setdefault(name, set())
    pending = list(needed_extras)
    processed: set[tuple[str, frozenset[str]]] = set()
    while pending:
        name = pending.pop()
        extras = frozenset(needed_extras[name])
        if (name, extras) in processed:
            continue
        processed.add((name, extras))

        for requirement in by_name[name][1]:
            parsed = _parse_requirement(requirement)
            if parsed is None:
                continue
            dependency, child_extras, marker = parsed
            if dependency not in by_name:
                continue
            if marker and "extra" in marker:
                requested = {value.lower() for value in _EXTRA_MARKER_RE.findall(marker)}
                if requested and not requested.intersection(extras) and " or " not in marker:
                    continue

            if dependency not in needed_extras:
                needed_extras[dependency] = set()
                pending.append(dependency)
            new_extras = child_extras - needed_extras[dependency]
            if new_extras:
                needed_extras[dependency].update(new_extras)
                pending.append(dependency)

    return sorted(
        original_name
        for key, (original_name, _requires) in by_name.items()
        if key not in needed_extras and key not in _PROTECTED_DISTRIBUTIONS
    )


# Uninstall the listed distributions from a venv with pip.
def _pip_uninstall(
    python_path: Path,
    packages: list[str],
    *,
    log: bool,
    label: str,
    log_prefix: str | None = None,
) -> bool:
    if not packages:
        return True

    command = [str(python_path), "-m", "pip", "uninstall", "-y", *packages]
    if log:
        _print_log(
            f"Removing {len(packages)} unused package(s) from venv '{label}': {', '.join(packages)}",
            log_prefix=log_prefix,
        )
    return _run(command, log=log, log_prefix=log_prefix)


# Remove installed distributions that are neither declared nor dependencies of any kept package.
def _remove_unused_packages(
    venv_id: str,
    python_path: Path,
    packages: list[str],
    packages_no_deps: list[str],
    *,
    log: bool,
    log_prefix: str | None = None,
) -> None:
    installed = _list_installed_distributions(python_path)
    if installed is None:
        _print_log(
            f"Could not inspect installed packages in venv '{venv_id}'; skipping cleanup.",
            log_prefix=log_prefix,
        )
        return

    declared = _declared_requirements(packages, packages_no_deps)
    unused = _unused_distribution_names(installed, declared)
    if not unused:
        return

    if not _pip_uninstall(python_path, unused, log=log, label=venv_id, log_prefix=log_prefix):
        _print_log(
            f"Unused packages could not be removed from venv '{venv_id}'.",
            log_prefix=log_prefix,
        )


# Public venv lifecycle

# Create or update one configured ASLM-Chat venv when packages changed.
# Return True when the venv is ready: created if missing, and packages installed unless the hash
# stored from the last successful install already matches the configured packages.
def ensure_venv(venv_id: str, *, log: bool = True, log_prefix: str | None = None) -> bool:
    config = get_venv_config(venv_id)
    if config is None:
        if log:
            _print_log(f"Unknown venv '{venv_id}'.", log_prefix=log_prefix)
        return False

    venv_path = get_venv_path(venv_id)
    python_path = get_venv_python(venv_id)
    packages = list(config.get("packages", []))
    packages_no_deps = list(config.get("packages_no_deps", []))

    # Create the venv when its Python executable is missing.
    if not python_path.exists() and not _create_venv(venv_id, log, log_prefix):
        return False

    # Skip the install when the package hash matches the last successful install.
    state = _read_state(venv_path)
    if state.get("packagesHash") == _packages_signature(packages, packages_no_deps):
        if not python_path.exists():
            if log:
                _print_log(
                    f"Venv '{venv_id}' state is current but Python is missing; reinstalling.",
                    log_prefix=log_prefix,
                )
        else:
            if log:
                _print_log(f"Venv '{venv_id}' is up to date.", log_prefix=log_prefix)
            return True

    # Install the packages, drop stale packages no longer needed, then remember the new manifest hash.
    if not _install_packages(venv_id, packages, packages_no_deps, log, log_prefix):
        return False

    _remove_unused_packages(
        venv_id,
        python_path,
        packages,
        packages_no_deps,
        log=log,
        log_prefix=log_prefix,
    )
    _write_state(venv_path, packages, packages_no_deps)
    return True


# Create or update every venv listed in the requirements file, all in parallel.
# Return True only when every venv is ready.
def ensure_all(*, log: bool = True) -> bool:
    configs = iter_venv_configs()
    if not configs:
        return True

    if log:
        _print_log(f"Preparing {len(configs)} venv(s) in parallel.")

    # Start one worker per venv and collect the results as they finish.
    ok = True
    with ThreadPoolExecutor(max_workers=len(configs)) as executor:
        futures = {
            executor.submit(
                ensure_venv,
                str(config["id"]),
                log=log,
                log_prefix=str(config["id"]),
            ): str(config["id"])
            for config in configs
        }
        for future in as_completed(futures):
            venv_id = futures[future]
            try:
                venv_ok = future.result()
            except Exception as exc:
                # An unexpected crash in one worker marks only that venv as failed.
                venv_ok = False
                if log:
                    _print_log(
                        f"Venv '{venv_id}' failed with unexpected error: {exc}",
                        log_prefix=venv_id,
                    )

            ok = venv_ok and ok
            if log:
                status = "ready" if venv_ok else "failed"
                _print_log(f"Venv '{venv_id}' {status}.", log_prefix=venv_id)

    return ok


# Run a Python command inside one configured venv.
def run_venv_python(venv_id: str, args: list[str], *, log: bool = True) -> bool:
    if not ensure_venv(venv_id, log=log):
        return False

    return _run([str(get_venv_python(venv_id)), *args], log=log)


# Run a Python code snippet inside one configured venv.
def run_venv_code(venv_id: str, code: str, *, log: bool = True) -> bool:
    return run_venv_python(venv_id, ["-c", code], log=log)
