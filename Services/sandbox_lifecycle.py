# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Keep the idle timeout independent of workspace recycling and poll only while detecting when work ends.
IDLE_SECONDS = 60.0
BUSY_POLL_SECONDS = 3.0

SANDBOX_ROOT = Path(__file__).resolve().parents[1] / "Tools" / "mcp-sandbox"
SANDBOX_SERVER = SANDBOX_ROOT / "mcp-server.py"


# Execute a Docker command without launching the daemon or opening a console window.
def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", "container", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=10,
    )


# Return the container name, host workspace and container mount from the tool worker's configuration.
def get_sandbox_target() -> tuple[str, Path, str]:
    config_path = Path(os.environ.get("SANDBOX_CONFIG_FILE", str(SANDBOX_ROOT / "sandbox.env")))
    try:
        config = json.loads(config_path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        # The worker falls back to environment values and defaults without a usable config file.
        config = {}
    if not isinstance(config, dict):
        config = {}

    name = os.environ.get("SANDBOX_CONTAINER_NAME", str(config.get("SANDBOX_CONTAINER_NAME", "aslm-chat-sandbox")))
    task = os.environ.get("SANDBOX_DEFAULT_TASK_DIR", str(config.get("SANDBOX_DEFAULT_TASK_DIR", "_sandbox")))
    root = Path(os.environ.get("SANDBOX_HOST_WORKSPACE", str(SANDBOX_ROOT)))
    return name, (root / task).resolve(), posixpath.normpath(f"/workspace/{task}")


# Normalize the host path returned by Docker Desktop's Linux engine before comparing bind mounts.
def _host_mount_path(source: str) -> Path:
    if os.name == "nt":
        wsl_path = re.fullmatch(r"/(?:run/desktop/mnt/host|host_mnt)/([a-zA-Z])/(.*)", source)
        if wsl_path:
            source = f"{wsl_path[1]}:/{wsl_path[2]}"
    return Path(source).resolve()


# Return the ID and init PID of the running sandbox only if it mounts this module's workspace.
def _inspect_sandbox(target: tuple[str, Path, str]) -> tuple[str, int] | None:
    name, workspace, destination = target
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        return None
    result = _docker("inspect", name)
    if result.returncode != 0:
        return None
    info, = json.loads(result.stdout)
    container_id = info["Id"]
    state = info["State"]
    if not state["Running"] or not re.fullmatch(r"[a-f0-9]{64}", container_id):
        return None
    if not any(
        mount["Type"] == "bind" and mount["Destination"] == destination
        and _host_mount_path(mount["Source"]) == workspace
        for mount in info["Mounts"]
    ):
        return None
    labels = info["Config"].get("Labels") or {}
    if labels.get("org.aslm.sandbox.supervisor-runtime") != "container-v3":
        return None
    return container_id, int(state["Pid"])


# Return whether a serving sandbox container (running with this module's workspace) exists. A failed
# probe answers False because it cannot confirm that the next tool call would be served.
def container_is_serving() -> bool:
    try:
        return _inspect_sandbox(get_sandbox_target()) is not None
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False


# Detect live work independently of the MCP worker's job registry, which can disappear on cancellation.
def _sandbox_has_work(container_id: str, init_pid: int) -> bool:
    result = _docker("top", container_id, "-eo", "pid,ppid,stat,args")
    result.check_returncode()
    lines = result.stdout.splitlines()
    if not lines or lines[0].split()[:3] != ["PID", "PPID", "STAT"]:
        raise ValueError("Unexpected Docker process listing")

    # The sandbox image runs tini and a single idle tail. All other non-zombie processes keep it alive.
    saw_init = False
    for line in lines[1:]:
        pid, parent, status, command = line.strip().split(maxsplit=3)
        if int(pid) == init_pid:
            saw_init = True
        elif not status.startswith("Z") and not (int(parent) == init_pid and command == "tail -f /dev/null"):
            return True
    return not saw_init


# Own the idle timer in the chat server so worker reloads and cancellations cannot abandon it.
class SandboxIdleTimer:
    # Serialize activity changes with the actual container stop.
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_calls = 0
        self._timer: threading.Timer | None = None

    # Invalidate any pending stop before dispatching a new sandbox call.
    def begin(self) -> None:
        with self._lock:
            self._active_calls += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None

    # Start measuring idle time when the last host call returns.
    def end(self) -> None:
        with self._lock:
            self._active_calls -= 1
            if self._active_calls == 0:
                self._schedule(0)

    # Schedule a probe, pinning the identity of the container once Docker has returned it.
    def _schedule(
        self, delay: float, target: tuple[str, Path, str] | None = None, idle_since: float | None = None,
    ) -> None:
        self._timer = threading.Timer(delay, self._check, args=(target, idle_since))
        self._timer.daemon = True
        self._timer.start()

    # Check activity without holding the dispatch lock, then enforce the idle deadline under the lock.
    def _check(self, target: tuple[str, Path, str] | None, idle_since: float | None) -> None:
        try:
            target = target or get_sandbox_target()
            container = _inspect_sandbox(target)
            if container is not None:
                container_id, init_pid = container
                target = (container_id, target[1], target[2])
                busy = _sandbox_has_work(container_id, init_pid)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            # A failed probe cannot establish that stopping the container is safe.
            logger.debug("Could not check sandbox container activity", exc_info=True)
            with self._lock:
                if self._timer is threading.current_thread():
                    self._schedule(BUSY_POLL_SECONDS, target)
            return

        with self._lock:
            if self._timer is not threading.current_thread():
                return
            self._timer = None
            if container is None:
                return
            if busy:
                self._schedule(BUSY_POLL_SECONDS, target)
                return

            # Require a full idle interval after the last live process or tool call.
            now = time.monotonic()
            idle_since = now if idle_since is None else idle_since
            remaining = idle_since + IDLE_SECONDS - now
            if remaining > 0:
                self._schedule(remaining, target, idle_since)
                return

            try:
                _docker("stop", "--timeout", "5", container_id).check_returncode()
            except (OSError, subprocess.SubprocessError):
                logger.warning("Could not stop idle sandbox container %s", container_id[:12], exc_info=True)
                self._schedule(BUSY_POLL_SECONDS, target, idle_since)


idle_timer = SandboxIdleTimer()
