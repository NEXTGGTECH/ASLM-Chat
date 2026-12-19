# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import importlib.util
import os
import platform
import re
import secrets
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from camoucat.pkgman import AvailableVersion, Pkgman, RepoConfig

# Project root and the folder with the bundled tools.
BASE_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = BASE_DIR / "Tools"


# Return whether a venv's package manifest declares the given distribution (any version pin).
# Lets browser-binary bootstrap follow what each venv actually installs rather than a
# hardcoded tool list — tools stay independent, the installer just reads their manifests.
def _venv_declares(packages: list[str], dist: str) -> bool:
    dist = dist.lower()
    for spec in packages:
        name = re.split(r"[<>=!~;\[ ]", spec, 1)[0].strip().lower()
        if name == dist:
            return True
    return False


# Build the initial settings payload for the first run.
def _build_initial_settings(
    existing: dict[str, Any],
    ui_port: int,
) -> dict[str, Any]:
    # Keep every existing value and only fill in the missing ones; the secret key is generated once.
    initial: dict[str, Any] = dict(existing)
    initial.update(
        {
            "secret_key": existing.get("secret_key") or secrets.token_urlsafe(50),
            "ui-port": existing.get("ui-port", ui_port),
            "ollama-service_port": existing.get("ollama-service_port", 20003),
            "allowed_hosts": existing.get("allowed_hosts", ["127.0.0.1", "localhost"]),
            "debug": existing.get("debug", False),
            "llm-engine": existing.get("llm-engine", "ollama-service"),
            "lms_url": existing.get("lms_url", "127.0.0.1:1234"),
            "openai_url": existing.get("openai_url", "127.0.0.1:8000/v1"),
            "openai_api_key": existing.get("openai_api_key", ""),
            "google_genai_url": existing.get("google_genai_url", "generativelanguage.googleapis.com"),
            "google_genai_api_key": existing.get("google_genai_api_key", ""),
        }
    )
    return initial


# Print a standardized bootstrap warning.
def _print_warning(message: str) -> None:
    print(f"[ASLM-Chat] Warning: {message}")


# Run an optional bootstrap command without failing the full first-run setup.
def _run_optional_command(
    command: list[str],
    *,
    description: str,
    log: bool,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    # Announce the step, then run it with captured output; a start failure is only a warning.
    if log:
        print(f"[ASLM-Chat] {description}...")

    try:
        result = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:
        _print_warning(f"{description} could not be started: {exc}")
        return False

    # Echo the command output only in verbose mode.
    if result.stdout and log:
        print(result.stdout.strip())
    if result.stderr and log:
        print(result.stderr.strip())

    # A non-zero exit code is reported as a warning with the command output as details.
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        suffix = f" Details: {details}" if details else ""
        _print_warning(f"{description} failed with exit code {result.returncode}.{suffix}")
        return False

    return True


# Install Playwright browsers needed by the bundled tools.
def _ensure_playwright_browsers(venv_id: str, log: bool) -> None:
    from Services import venv_manager

    python_path = venv_manager.get_venv_python(venv_id)
    if not python_path.exists():
        _print_warning(f"Skipping Playwright browser install because venv '{venv_id}' is missing.")
        return

    _run_optional_command(
        [str(python_path), "-m", "playwright", "install", "chromium", "firefox"],
        description=f"Installing Playwright browsers for {venv_id} (chromium, firefox)",
        log=log,
        env=venv_manager.get_subprocess_environment(python_path),
    )


# Use the browser-agent venv's preserved cache without changing the user's Camoucat installation.
def _camoucat_package_manager() -> Pkgman:
    from camoucat.pkgman import PKGMAN

    PKGMAN.install_dir = Path(sys.prefix) / "browsers" / "camoucat"
    return PKGMAN


# Use the SDK's platform detection with x64 emulation where its Windows build has no ARM64 target.
def _camoucat_release_source(pkgman: Pkgman) -> RepoConfig:
    from camoucat.pkgman import OS_ARCH_MATRIX

    source = pkgman.RepoConfig.get_default()
    machine = platform.machine().lower()
    if pkgman.os_name == "win" and source.get_arch() == "arm64" and "arm64" not in OS_ARCH_MATRIX["win"]:
        return replace(source, arch_map={**source.arch_map, machine: "x86_64"})
    return source


# Stop at the first compatible release in GitHub's newest-first list so older manifests cannot block setup.
def _latest_camoucat_release(pkgman: Pkgman, source: RepoConfig) -> AvailableVersion:
    from camoucat.pkgman import github_api

    pattern = source.build_pattern(spoof_os=pkgman.os_name)
    for release in github_api(f"repos/{source.repos[0]}/releases"):
        if release.get("draft"):
            continue
        assets = pkgman.release_versions(release, source, pattern, include_prerelease=False)
        if selected := next((asset for asset in assets if pkgman.is_supported(asset.version)), None):
            return selected
    raise RuntimeError(f"No compatible Camoucat release for {pkgman.os_name}/{source.get_arch()}.")


# Return the active executable without triggering the SDK's implicit fetch of its paired build.
def _cached_camoucat_executable(pkgman: Pkgman) -> str | None:
    from camoucat.exceptions import UnsupportedVersion

    if pkgman.multiversion.compat_flag.exists():
        try:
            return pkgman.launch_path(pkgman.browser_path(download_if_missing=False))
        except (pkgman.not_installed, UnsupportedVersion):
            # Missing or outdated builds are recovered through the same installer on every platform.
            pass
    return None


# Install the latest compatible official release through the SDK, keeping the previous build on failure.
def install_camoucat_browser(refresh: bool = True) -> str:
    from camoucat.pkgman import CamoucatFetcher
    from camoucore.fpgen_model import ensure_fpgen_model
    from camoucore.launcher.multiversion import find_install
    from filelock import FileLock

    pkgman = _camoucat_package_manager()
    versions = pkgman.multiversion
    pkgman.install_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(pkgman.install_dir.with_suffix(".lock"), timeout=180):
        if not refresh and (executable := _cached_camoucat_executable(pkgman)):
            return executable

        # Use the SDK's release checks and the digest published with the selected archive.
        source = _camoucat_release_source(pkgman)
        release = _latest_camoucat_release(pkgman, source)

        # Prepare the SDK's own fingerprint data before activating a newly installed browser.
        ensure_fpgen_model()
        config = versions.load_config()
        installed = find_install(release.version.full_string, release.sha256, versions.list_installed())
        try:
            try:
                executable = pkgman.launch_path(installed.path) if installed else None
            except pkgman.not_installed:
                executable = None
            if executable is None:
                CamoucatFetcher(source, release).install(replace=installed is not None)
                installed = find_install(release.version.full_string, release.sha256, versions.list_installed())
                if installed is None:
                    raise RuntimeError(f"Camoucat {release.version.full_string} is missing after installation.")
                executable = pkgman.launch_path(installed.path)
        except Exception:
            # The SDK may set an active path during installation. Restore it if validation failed.
            if versions.load_config() != config:
                versions.save_config(config)
            raise

        config.update(channel=f"{source.name.lower()}/stable", active_version=installed.relative_path)
        versions.save_config(config)
        return executable


# Run the installer in the Browser Agent venv for both first-run and lazy recovery.
def _camoucat_install_command(python_path: Path, refresh: bool) -> list[str]:
    return [
        str(python_path), "-c",
        f"from Settings.first_run import install_camoucat_browser; install_camoucat_browser(refresh={refresh})",
    ]


# Reuse the installed browser, recovering a missing cache in a child process with its own stdout.
def camoucat_executable() -> str:
    pkgman = _camoucat_package_manager()
    if executable := _cached_camoucat_executable(pkgman):
        return executable

    result = subprocess.run(
        _camoucat_install_command(Path(sys.executable), refresh=False),
        cwd=BASE_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if result.returncode:
        raise RuntimeError(f"Camoucat installation failed: {(result.stderr or result.stdout).strip()}")
    return pkgman.launch_path(pkgman.browser_path(download_if_missing=False))


# Download or update the Camoucat browser binary when the venv is available.
def _ensure_camoucat_binary(venv_id: str, log: bool) -> None:
    from Services import venv_manager

    python_path = venv_manager.get_venv_python(venv_id)
    if not python_path.exists():
        _print_warning(f"Skipping Camoucat fetch because venv '{venv_id}' is missing.")
        return

    _run_optional_command(
        _camoucat_install_command(python_path, refresh=True),
        description=f"Fetching Camoucat browser binary for {venv_id}",
        log=log,
        cwd=BASE_DIR,
        env=venv_manager.get_subprocess_environment(python_path),
    )


# Download the Chromium binary used by Web Search in its configured venv.
def _ensure_cloakbrowser_binary(venv_id: str, log: bool) -> None:
    from Services import venv_manager

    # Reuse the same downloader as the browser launcher, including its platform selection.
    python_path = venv_manager.get_venv_python(venv_id)
    if not python_path.exists():
        _print_warning(f"Skipping CloakBrowser fetch because venv '{venv_id}' is missing.")
        return

    _run_optional_command(
        [str(python_path), "-c", "from cloakbrowser.download import ensure_binary; ensure_binary()"],
        description=f"Fetching CloakBrowser Chromium binary for {venv_id}",
        log=log,
        env=venv_manager.get_subprocess_environment(python_path),
    )


# Read the dependency provider's package list without executing its generated shell command.
# The list is obtained from Playwright's public dry-run command and validated before it is used.
def _browser_dependency_packages(python_path: Path, browsers: list[str], environment: dict[str, str]) -> list[str]:
    result = subprocess.run(
        [str(python_path), "-m", "playwright", "install-deps", "--dry-run", *browsers],
        env=environment, capture_output=True, text=True, timeout=60, check=True,
    )

    # Only extract package names. Never execute the provider's sudo/sh command or trust arbitrary options.
    command = shlex.split(result.stdout.strip())
    install = shlex.split(command[-1].split("&&")[-1]) if command else []
    packages = install[4:]
    if install[:4] != ["apt-get", "install", "-y", "--no-install-recommends"] or not packages or not all(
        re.fullmatch(r"[a-z0-9][a-z0-9+.-]*", package) for package in packages
    ):
        raise RuntimeError("Playwright did not provide a supported browser dependency package list.")

    # Playwright also lists its test display server and font bundles. ASLM needs runtime libraries,
    # not another Xvfb installation or replacement desktop fonts.
    libraries = [package for package in packages if package.startswith("lib")]
    if not libraries:
        raise RuntimeError("Playwright did not provide browser runtime library packages.")
    return libraries


# Install native browser requirements using Playwright's maintained platform definitions.
# This provisions Linux system libraries without maintaining a second package map.
def _ensure_browser_dependencies(venv_id: str, browsers: list[str], log: bool) -> None:
    from Services import venv_manager

    # Windows and macOS do not need the Linux package-manager step.
    if not sys.platform.startswith("linux"):
        return

    python_path = venv_manager.get_venv_python(venv_id)
    environment = venv_manager.get_subprocess_environment(python_path)

    # Playwright 1.50 has no package table for newer Ubuntu releases and silently skips them.
    # Limit its package installer to the last supported Ubuntu ABI, without changing browser selection.
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        release = {}
    if release.get("ID") == "ubuntu" and int(release.get("VERSION_ID", "0").split(".")[0]) >= 26:
        arch = {"x86_64": "x64", "aarch64": "arm64"}.get(platform.machine())
        if arch:
            environment.setdefault("PLAYWRIGHT_HOST_PLATFORM_OVERRIDE", f"ubuntu24.04-{arch}")
    packages = _browser_dependency_packages(python_path, browsers, environment)

    # A complete desktop must not require administrator authorization or a repository refresh.
    apt = shutil.which("apt-get")
    query = shutil.which("dpkg-query")
    if not apt or not query:
        raise RuntimeError("Automatic browser dependency installation requires an apt-based Linux distribution.")
    status = subprocess.run(
        [query, "-W", "-f=${db:Status-Status}\\n", *packages],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if status.returncode == 0 and status.stdout.splitlines() == ["installed"] * len(packages):
        return

    # Elevate only the system package manager, never the module's Python interpreter.
    prefix: list[str] = []
    if os.geteuid() != 0:
        sudo, pkexec = shutil.which("sudo"), shutil.which("pkexec")
        if sys.stdin.isatty() and sudo:
            prefix = [sudo, "--"]
        elif pkexec:
            prefix = [pkexec, "--disable-internal-agent"]
        elif sudo:
            prefix = [sudo, "-n", "--"]
        else:
            raise RuntimeError("Browser system dependencies require administrator authorization (sudo or polkit).")

    # Pass fixed argv to apt; the provider contributes validated package names only.
    for arguments in (["update"], ["install", "-y", "--no-install-recommends", *packages]):
        if not _run_optional_command(
            [*prefix, apt, *arguments], description="Installing native browser dependencies", log=log,
        ):
            raise RuntimeError("Browser system dependencies could not be installed. Check the installation log and administrator access.")


# Run post-dependency bootstrap tasks for bundled tools.
def _run_tool_bootstrap(log: bool) -> None:
    from Services import venv_manager

    if not venv_manager.ensure_all(log=log):
        _print_warning("One or more ASLM-Chat venvs did not install successfully.")

    if not TOOLS_DIR.exists():
        if log:
            print(f"[ASLM-Chat] Tools directory not found, skipping tool bootstrap: {TOOLS_DIR}")
        return

    # Provision browser binaries per what each venv's manifest declares, so this stays
    # correct as tools add/drop browser backends (e.g. web search retiring Camoufox for
    # the warm cloakbrowser) without editing a hardcoded tool list here.
    bootstrap_tasks: list[tuple[Any, str]] = []
    browser_venv = ""
    browsers: set[str] = set()
    for cfg in venv_manager.iter_venv_configs():
        venv_id = str(cfg.get("id") or "")
        if not venv_id:
            continue
        packages = list(cfg.get("packages", [])) + list(cfg.get("packages_no_deps", []))
        camoucat = _venv_declares(packages, "camoucat")
        cloakbrowser = _venv_declares(packages, "cloakbrowser")

        # A venv that declares Playwright supplies the interpreter for the shared native dependencies.
        # Stock Playwright browsers are downloaded only when no managed browser (Camoucat or
        # CloakBrowser) replaces them in that venv.
        if _venv_declares(packages, "playwright"):
            browser_venv = venv_id
        if _venv_declares(packages, "playwright") and not (camoucat or cloakbrowser):
            browsers.update(["chromium", "firefox"])
            bootstrap_tasks.append((_ensure_playwright_browsers, venv_id))
        if camoucat:
            browsers.add("firefox")
            bootstrap_tasks.append((_ensure_camoucat_binary, venv_id))
        if cloakbrowser:
            browsers.add("chromium")
            bootstrap_tasks.append((_ensure_cloakbrowser_binary, venv_id))

    # Install the combined native requirements once, before parallel browser downloads.
    if browser_venv:
        _ensure_browser_dependencies(browser_venv, sorted(browsers), log)

    # Run the per-venv browser fetches in parallel; each task isolates its own failures,
    # and as_completed surfaces any stray exception as a warning without aborting setup.
    if bootstrap_tasks:
        with ThreadPoolExecutor(max_workers=len(bootstrap_tasks)) as executor:
            futures = [
                executor.submit(task, venv_id, log)
                for task, venv_id in bootstrap_tasks
            ]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    _print_warning(f"Browser bootstrap task failed: {exc}")


# Print a short summary of the written first-run settings.
def _print_summary(settings_file: Path, initial: dict[str, Any]) -> None:
    print(f"[ASLM-Chat] Settings written to: {settings_file}")
    print(f"[ASLM-Chat]   ui-port    : {initial['ui-port']}")
    print(f"[ASLM-Chat]   ollama-port: {initial.get('ollama-service_port', 20003)}")
    print(f"[ASLM-Chat]   debug      : {initial['debug']}")
    print(f"[ASLM-Chat]   llm-engine : {initial['llm-engine']}")
    print(f"[ASLM-Chat]   lms_url    : {initial['lms_url']}")
    print(f"[ASLM-Chat]   openai_url : {initial['openai_url']}")
    print(f"[ASLM-Chat]   google_url : {initial['google_genai_url']}")
    print("[ASLM-Chat] First-run setup complete.")


# Run the first-run setup workflow.
def run(
    log: bool = False,
    ui_port: int = 20000,
) -> None:
    from Settings.settings import SETTINGS_FILE, load_settings, save_settings

    # Write the initial settings, keeping any value the user already has.
    existing = load_settings()
    initial = _build_initial_settings(existing, ui_port)
    save_settings(initial)

    # Create the default mcp.json and the skills folder when they are missing.
    from Settings.mcp_json import ensure_default_mcp_json

    ensure_default_mcp_json()
    from Settings.skills import ensure_skills_dir

    ensure_skills_dir()

    # Move uploads from the legacy sandbox workspace into the persistent upload folder.
    from Services.upload_storage import migrate_legacy_uploads

    migrated_uploads = migrate_legacy_uploads()
    if log and any(migrated_uploads.values()):
        print(
            "[ASLM-Chat] Migrated uploads: "
            f"{migrated_uploads['moved_files']} files, "
            f"{migrated_uploads['updated_manifests']} manifests."
        )

    # Install the bundled tool environments and their browser binaries.
    _run_tool_bootstrap(log)

    if log:
        _print_summary(SETTINGS_FILE, initial)
