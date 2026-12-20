# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import asyncio
import atexit
import contextlib
import copy
import importlib.util
import inspect
import json
import logging
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from queue import Empty, Queue
from types import ModuleType
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit
from _thread import LockType

from Services import sandbox_lifecycle, user_mcp_client
from Settings import mcp_json
from Settings import skills as skills_config
from Settings import settings as runtime_settings
from Settings.proxy_policy import apply_loopback_proxy_bypass
from Tools.system_prompts import TOOL_CALL_INSTRUCTIONS
from Tools.generative_ui.server import (
    SERVER_ID as WIDGET_SERVER_ID,
    WIDGET_SERVER,
    WidgetTurn,
)

logger = logging.getLogger(__name__)

# Locations of the module root, its bundled tool servers and the worker script that hosts them.
TOOLS_DIR = Path(__file__).resolve().parent.parent / "Tools"
MODULE_ROOT = Path(__file__).resolve().parent.parent
SERVER_FILENAME = "mcp-server.py"
WORKER_FILE = Path(__file__).resolve().parent.parent / "Services" / "tool_worker.py"

# Attribute names probed on a tool server module: the dispatcher function, the metadata object,
# the per-tool handler table and the per-tool argument preparer table. The first name found wins.
SERVER_DISPATCHER_NAMES = ("call_tool", "run_tool", "execute_tool", "execute")
SERVER_METADATA_NAMES = ("MCP_SERVER", "SERVER")
TOOL_HANDLER_NAMES = ("TOOL_HANDLERS", "TOOL_EXECUTORS")
TOOL_PREPARER_NAMES = ("TOOL_PREPARERS", "TOOL_ARGUMENT_PREPARERS")

# Timeouts of the isolated tool worker, in seconds: how long a worker may stay silent before its
# progress is considered stalled, the extra buffer added on top of a tool's own timeout, the
# default per-request timeout and the hard upper bound.
WORKER_RESPONSE_IDLE_TIMEOUT_SECONDS = 20.0
WORKER_TIMEOUT_BUFFER_SECONDS = 45.0
WORKER_DEFAULT_TIMEOUT_SECONDS = 180.0
WORKER_MAX_TIMEOUT_SECONDS = 7200.0
WORKER_DISCOVERY_TIMEOUT_SECONDS = 15.0
DISCOVERY_RETRY_SECONDS = 15

# Scoped discovery caches invalidated with their tool sources.
_REGISTRY_LOCK = threading.Lock()
_SCOPED_REGISTRY_CACHE: dict[str, _RegistryDiscovery] = {}

# Persistent worker processes keyed by server, guarded by a lock.
_WORKER_SESSION_LOCK = threading.Lock()
_WORKER_SESSIONS: dict[str, "ExternalWorkerSession"] = {}

# Lazily created shared event loop runner for async tool handlers, guarded by a lock.
_ASYNC_CALLABLE_RUNNER: "AsyncCallableRunner | None" = None
_ASYNC_CALLABLE_RUNNER_LOCK = threading.Lock()

# Debug log of the queries the model sent to web search and what came back, with its write lock.
_SEARCH_IO_LOG_LOCK = threading.Lock()
_SEARCH_IO_LOG_PATH = TOOLS_DIR / "mcp-web-search" / "logs" / "model_search_io.json"

# Cooldown that blocks repeating a search or page read: its length in seconds and the expiry time
# (monotonic clock) per call key, guarded by a lock.
_TOOL_COOLDOWN_SECONDS = 30.0
_TOOL_COOLDOWN_LOCK = threading.Lock()
_TOOL_COOLDOWNS: dict[str, float] = {}

# Tool invocations currently running, so a stopped generation can cancel them; guarded by a lock.
_ACTIVE_TOOL_EXECUTIONS_LOCK = threading.Lock()
_ACTIVE_TOOL_EXECUTIONS: set["ActiveToolExecution"] = set()

# Maximum calls per tool within one response, and the web search limit for high effort searches.
TOOL_CALL_QUOTAS = {
    "web_search": 15,
    "read_page": 10,
}
HIGH_EFFORT_WEB_SEARCH_QUOTA = 3

# The same per-tool limits for instant mode, and how many queries one instant search may batch.
INSTANT_TOOL_CALL_QUOTAS = {
    "web_search": 2,
    "read_page": 2,
}
INSTANT_SEARCH_BATCH_LIMIT = 3

# Tool description and JSON schema shown to the model for the instant web search tool.
INSTANT_WEB_SEARCH_DESCRIPTION = (
    "Fast low-effort web lookup. Each call accepts one query or a batch of up to three. "
    "The description is the only search text shown to the user."
)
INSTANT_WEB_SEARCH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "query": {
            "oneOf": [
                {"type": "string", "minLength": 1, "maxLength": 220},
                {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": INSTANT_SEARCH_BATCH_LIMIT,
                    "items": {"type": "string", "minLength": 1, "maxLength": 220},
                },
            ],
            "description": "One web query or up to three independent queries.",
        },
        "description": {
            "type": "string",
            "minLength": 1,
            "maxLength": 80,
            "description": "Short user-facing action label in the user's language.",
        },
        "operators": {
            "type": "object",
            "description": (
                "Optional shared constraints: exact_phrases, or_terms, or_groups, exclude_terms, "
                "site_include, site_exclude, file_types, title_terms, url_terms, after, before."
            ),
        },
    },
    "required": ["query", "description"],
}


# Return the instant search description and schema for this generation request. A forced batch of
# exactly INSTANT_SEARCH_BATCH_LIMIT queries swaps in a stricter variant; both are fresh copies.
def _instant_web_search_contract(required_batch_size: int | None = None) -> tuple[str, dict[str, Any]]:
    if required_batch_size != INSTANT_SEARCH_BATCH_LIMIT:
        return INSTANT_WEB_SEARCH_DESCRIPTION, copy.deepcopy(INSTANT_WEB_SEARCH_SCHEMA)

    # Forced batch: the query must be an array of exactly three strings.
    schema = copy.deepcopy(INSTANT_WEB_SEARCH_SCHEMA)
    schema["properties"]["query"] = {
        "type": "array",
        "minItems": INSTANT_SEARCH_BATCH_LIMIT,
        "maxItems": INSTANT_SEARCH_BATCH_LIMIT,
        "items": {"type": "string", "minLength": 1, "maxLength": 220},
        "description": (
            "Exactly three complementary web queries. They run concurrently in one forced "
            "instant search call."
        ),
    }
    description = (
        "Forced instant web lookup. Every call must contain exactly three complementary query "
        "strings. Effort is fixed to low. The description is the only search text shown to the user."
    )
    return description, schema


# System prompts injected after the tool loop is stopped: calls were blocked by the loop guard,
# or the user cancelled the active tool call. Both tell the model to answer without more tools.
TOOL_BLOCK_FINAL_PROMPT = (
    "Tool loop guard: repeated tool calls were blocked because they duplicate recent work, "
    "hit a quota, or are in cooldown. Do not call tools again. Use the evidence already "
    "present in the conversation and answer the user now. If the collected evidence is "
    "insufficient for a claim, say that clearly instead of searching again."
)
TOOL_CANCEL_FINAL_PROMPT = (
    "The user stopped the active tool call. Do not call any tool again in this response "
    "and do not restart the cancelled work under a new session. Briefly acknowledge the stop "
    "or answer only from evidence already present in the conversation."
)

# Tool servers that are not offered to the model as callable tools.
NON_MODEL_TOOL_SERVER_IDS = {"deep_research"}


# Exception raised inside a tool runner after its owning generation is stopped.
class ToolExecutionCancelled(Exception):
    pass


# Sentinel result marking a streamed tool call that ended because generation was stopped.
TOOL_EXECUTION_CANCELLED = object()


# Track and cancel one in-flight tool invocation.
class ActiveToolExecution:
    # Bind the execution to its generation and, for Deep Research, to its research session.
    def __init__(self, generation_id: str = "", *, research_session_id: str = "") -> None:
        # Owners used to select which executions an abort request cancels.
        self.generation_id = str(generation_id or "")
        self.research_session_id = str(research_session_id or "").strip()

        # Cancellation state: the event is set once, and the callback (guarded by the lock) stops
        # the underlying resource such as a future or a subprocess.
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._cancel_callback = None

    # Register the callback that stops the running resource, or invoke it right away when the
    # execution was already cancelled.
    def set_cancel_callback(self, callback) -> None:
        call_immediately = False
        with self._lock:
            if self.cancelled.is_set():
                call_immediately = True
            else:
                self._cancel_callback = callback
        if call_immediately and callable(callback):
            callback()

    # Drop the cancel callback once the resource it stops has finished.
    def clear_cancel_callback(self) -> None:
        with self._lock:
            self._cancel_callback = None

    # Mark the execution cancelled and run the cancel callback once; later calls do nothing.
    def cancel(self) -> None:
        with self._lock:
            if self.cancelled.is_set():
                return
            self.cancelled.set()
            callback = self._cancel_callback
        if callable(callback):
            try:
                callback()
            except Exception as exc:  # noqa: BLE001 - cancellation remains best effort
                logger.warning("Failed to stop active tool resource: %s", exc)


# Active tool executions

# Add an execution to the set that abort requests can reach.
def _register_active_tool(execution: ActiveToolExecution) -> None:
    with _ACTIVE_TOOL_EXECUTIONS_LOCK:
        _ACTIVE_TOOL_EXECUTIONS.add(execution)


# Remove a finished execution from the abortable set.
def _unregister_active_tool(execution: ActiveToolExecution) -> None:
    with _ACTIVE_TOOL_EXECUTIONS_LOCK:
        _ACTIVE_TOOL_EXECUTIONS.discard(execution)


# Cancel tool invocations owned by one generation, or all of them when no id is given. Return the
# number of executions that were asked to cancel.
def abort_active_tools(generation_id: str | None = None) -> int:
    requested_id = str(generation_id or "")
    with _ACTIVE_TOOL_EXECUTIONS_LOCK:
        executions = [
            execution
            for execution in _ACTIVE_TOOL_EXECUTIONS
            if not requested_id or execution.generation_id == requested_id
        ]
    for execution in executions:
        execution.cancel()
    return len(executions)


# Cancel only the active tool invocation for one Deep Research session. Return the number of
# executions that were asked to cancel.
def abort_active_research(session_id: str) -> int:
    requested_id = str(session_id or "").strip()
    if not requested_id:
        return 0
    with _ACTIVE_TOOL_EXECUTIONS_LOCK:
        executions = [
            execution
            for execution in _ACTIVE_TOOL_EXECUTIONS
            if execution.research_session_id == requested_id
        ]
    for execution in executions:
        execution.cancel()
    return len(executions)


# Return whether a streamed tool call ended because generation was stopped.
def is_tool_execution_cancelled(result: Any) -> bool:
    return result is TOOL_EXECUTION_CANCELLED


# Async tool runner

# Runner that executes async tool handlers on one persistent event loop in a background thread.
class AsyncCallableRunner:
    # Initialize the shared runner state.
    def __init__(self) -> None:
        # Background loop and its thread; the event is set once the loop exists, the lock
        # serializes starting the thread.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    # Host the dedicated asyncio loop on a background thread.
    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    # Start the background loop thread when it is not already running.
    def ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive() and self._loop is not None:
            return

        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._loop is not None:
                return

            self._ready.clear()
            self._thread = threading.Thread(
                target=self._thread_main,
                name="aslm-async-tool-runner",
                daemon=True,
            )
            self._thread.start()
            self._ready.wait()

    # Run one coroutine on the shared loop and wait for its result.
    def run(
        self,
        coro: Any,
        *,
        timeout: float | None = None,
        cancellation: ActiveToolExecution | None = None,
    ) -> Any:
        self.ensure_started()
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        if cancellation is not None:
            cancellation.set_cancel_callback(future.cancel)
        try:
            return future.result(timeout=timeout)
        finally:
            if cancellation is not None:
                cancellation.clear_cancel_callback()

    # Stop the background loop and join its thread.
    def close(self) -> None:
        loop = self._loop
        thread = self._thread
        self._loop = None
        self._thread = None
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3)


# Return the process-wide async callable runner singleton.
def _get_async_callable_runner() -> AsyncCallableRunner:
    global _ASYNC_CALLABLE_RUNNER
    with _ASYNC_CALLABLE_RUNNER_LOCK:
        if _ASYNC_CALLABLE_RUNNER is None:
            _ASYNC_CALLABLE_RUNNER = AsyncCallableRunner()
        return _ASYNC_CALLABLE_RUNNER


# Worker processes

# Build the subprocess environment aligned with the selected isolated Python venv.
def _venv_subprocess_env(python_path: Path) -> dict[str, str]:
    from Services import venv_manager

    # Partial module updates can pair this file with an older venv_manager that
    # lacks the helper; a plain environment keeps tool workers spawning instead
    # of dropping every module tool from the registry.
    build_environment = getattr(venv_manager, "get_subprocess_environment", None)
    env = build_environment(python_path) if callable(build_environment) else os.environ.copy()
    apply_loopback_proxy_bypass(env)

    # Point the process at the venv and force UTF-8 for the worker's pipes.
    venv_path = python_path.parent.parent
    env["VIRTUAL_ENV"] = str(venv_path)
    env["PATH"] = str(python_path.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.pop("PYTHONHOME", None)

    # Let the sandbox tool auto-launch Docker on demand when the model calls it.
    # Only the sandbox worker reads this; other tools ignore it.
    env["SANDBOX_AUTO_START_DOCKER"] = "1"

    # Hand the ASLM-assigned warm-browser daemon port to the tool venv (only web-search
    # reads it). Lets ASLM place the daemon in its chosen port range; the tool defaults to
    # the same value if the var is absent.
    try:
        env["ASLM_BROWSER_DAEMON_PORT"] = str(runtime_settings.get("browser-daemon-port", 20010))
    except Exception:  # noqa: BLE001 — never let settings access block a tool launch
        pass
    return env


# One isolated tool worker process kept alive for stateful servers.
class ExternalWorkerSession:
    # Bind one worker process to a server entrypoint and venv Python.
    def __init__(self, server_file: Path, python_path: Path) -> None:
        # What to launch: the server entrypoint and the venv interpreter that runs it.
        self.server_file = server_file
        self.python_path = python_path

        # The running worker, if any; the lock serializes requests over its stdin/stdout.
        self.process: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()

    # Spawn the worker process when it is missing or has exited.
    def _start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return

        self.close()
        self.process = subprocess.Popen(
            [str(self.python_path), str(WORKER_FILE), "serve", str(self.server_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.server_file.parent),
            env=_venv_subprocess_env(self.python_path),
            bufsize=1,
            **_tool_process_group_kwargs(),
        )

    # Send one JSON request to the worker process and return the result of its response envelope.
    # A worker that dies before answering is restarted once; a timeout kills the worker and is not
    # retried. Raise ToolExecutionCancelled when the cancellation fires, and RuntimeError for a
    # stopped worker, an invalid response or an error reported by the worker.
    def request(
        self,
        operation: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        cancellation: ActiveToolExecution | None = None,
    ) -> Any:
        with self.lock:
            request_payload = {
                "operation": operation,
                "payload": payload or {},
            }

            # Send the request, starting the worker if needed and retrying once after a crash.
            raw_response = ""
            last_error: Exception | None = None
            for attempt in range(2):
                if cancellation is not None and cancellation.cancelled.is_set():
                    raise ToolExecutionCancelled()
                self._start()

                # Cancellation may arrive while a new persistent worker is
                # spawning.  Do not let that worker survive long enough to
                # receive the request or be mistaken for a retry candidate.
                if cancellation is not None and cancellation.cancelled.is_set():
                    self.close()
                    raise ToolExecutionCancelled()
                assert self.process is not None
                assert self.process.stdin is not None
                assert self.process.stdout is not None

                try:
                    self.process.stdin.write(json.dumps(request_payload, ensure_ascii=False) + "\n")
                    self.process.stdin.flush()
                    raw_response = self._read_response_line(timeout_s or _worker_timeout_seconds(operation, payload))
                except TimeoutError as exc:
                    last_error = exc
                    raw_response = ""
                    self.close()
                    break
                except (BrokenPipeError, OSError) as exc:
                    last_error = exc
                    raw_response = ""

                if raw_response:
                    break

                self.close()
                if cancellation is not None and cancellation.cancelled.is_set():
                    raise ToolExecutionCancelled()
                if attempt == 0:
                    logger.warning("Tool worker stopped before response; restarting once for %s", self.server_file)
                    continue

            # No response after the attempts: the worker is gone.
            if not raw_response:
                self.close()
                if last_error is not None:
                    raise RuntimeError(f"Tool worker stopped for {self.server_file}: {last_error}")
                raise RuntimeError(f"Tool worker stopped for {self.server_file}.")

            # Validate the response envelope and unwrap its result.
            try:
                envelope = json.loads(raw_response)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Tool worker returned invalid JSON: {raw_response[:500]}") from exc

            if not isinstance(envelope, dict):
                raise RuntimeError(f"Tool worker returned invalid envelope: {raw_response[:500]}")

            if not envelope.get("ok"):
                raise RuntimeError(str(envelope.get("error") or "Unknown tool worker error."))

            return envelope.get("result")

    # Read worker protocol lines until a final JSON envelope arrives. Heartbeat events keep the wait
    # alive; an empty string means the worker closed its stdout. Raise TimeoutError (after killing
    # the worker) when the overall deadline passes or no line arrives within the idle window.
    def _read_response_line(self, timeout_s: float) -> str:
        process = self.process
        if process is None or process.stdout is None:
            return ""

        deadline = time.monotonic() + max(1.0, float(timeout_s))
        while True:
            lines: Queue[str] = Queue()

            # Read one stdout line in a background thread.
            def reader() -> None:
                try:
                    lines.put(process.stdout.readline())
                except Exception:
                    # A closed or broken pipe is reported as an empty line, which means worker exit.
                    lines.put("")

            # Wait for the line, bounded by both the idle window and the remaining deadline.
            thread = threading.Thread(target=reader, name="aslm-tool-worker-readline", daemon=True)
            thread.start()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError(f"Tool worker timed out after {timeout_s:.0f}s for {self.server_file}.")
            wait_s = min(WORKER_RESPONSE_IDLE_TIMEOUT_SECONDS, remaining)
            thread.join(timeout=wait_s)
            if thread.is_alive():
                self.close()
                raise TimeoutError(
                    f"Tool worker produced no heartbeat or result within {wait_s:.0f}s for {self.server_file}."
                )

            # Skip heartbeats; anything else (a result envelope or a non-JSON line) is the answer.
            raw_line = lines.get()
            if not raw_line:
                return ""
            try:
                envelope = json.loads(raw_line)
            except json.JSONDecodeError:
                return raw_line
            if isinstance(envelope, dict) and envelope.get("event") == "heartbeat":
                continue
            return raw_line

    # Stop the worker process if it is running.
    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return

        try:
            if process.poll() is None:
                _terminate_tool_process(process)
        finally:
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    # The worker is already being discarded; a stream that fails to close is harmless.
                    pass


# Return the Popen keyword arguments that start a tool worker in its own process group, so it can be
# terminated together with its descendants.
def _tool_process_group_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


# Terminate a tool worker and any child processes it launched: taskkill on Windows, SIGTERM on the
# process group elsewhere, escalating to a forced kill when the worker does not exit in time.
def _terminate_tool_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return

    # Ask the whole process tree to stop.
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=3,
            )
        except (OSError, subprocess.TimeoutExpired):
            # taskkill is best effort; the wait and forced kill below cover a worker that survives.
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            # The process group is already gone, so there is nothing left to signal.
            pass

    # Escalate to a forced kill when the worker does not exit in time.
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                # The process group exited between the wait and the kill.
                pass
        else:
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=1)


# Tool event channel

# Local TCP server that receives structured worker events without multiplexing them onto stdout.
# It listens on a loopback port and accepts only lines that carry the channel's secret token.
class ToolEventSocketChannel:
    # Open the loopback listener on a free port and start the accept thread.
    def __init__(self, callback) -> None:
        # Callback invoked with each valid event dictionary, and the secret events must carry.
        self.callback = callback
        self.token = secrets.token_urlsafe(24)

        # Loopback listener on an OS-assigned port; the short timeout lets the accept loop notice
        # the stop event.
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(2)
        self.server.settimeout(0.2)

        # Accept thread and the event that stops it.
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._serve,
            name="aslm-tool-event-channel",
            daemon=True,
        )
        self.thread.start()

    # Return the host, port and token a worker needs to connect to this channel.
    @property
    def config(self) -> dict[str, Any]:
        return {
            "host": "127.0.0.1",
            "port": int(self.server.getsockname()[1]),
            "token": self.token,
        }

    # Accept worker connections and forward each valid JSON event line to the callback until the
    # channel is closed.
    def _serve(self) -> None:
        while not self.stop_event.is_set():
            try:
                connection, _address = self.server.accept()
            except socket.timeout:
                # No connection within the poll interval; loop to re-check the stop event.
                continue
            except OSError:
                return
            with connection:
                stream = connection.makefile("r", encoding="utf-8", errors="replace")
                with stream:
                    for raw_line in stream:
                        if self.stop_event.is_set():
                            return

                        # Drop malformed lines and anything without the channel token.
                        try:
                            envelope = json.loads(raw_line)
                        except json.JSONDecodeError:
                            # A garbled line is not an event; skip it and read the next one.
                            continue
                        if not isinstance(envelope, dict) or envelope.get("token") != self.token:
                            continue
                        event = envelope.get("event")
                        if not isinstance(event, dict):
                            continue
                        try:
                            self.callback(event)
                        except Exception as exc:  # noqa: BLE001 - observers cannot break tools
                            logger.warning("Tool event callback failed: %s", exc)

    # Stop the accept thread and close the listener.
    def close(self) -> None:
        self.stop_event.set()
        with contextlib.suppress(OSError):
            self.server.close()
        self.thread.join(timeout=1)


# Runtime logging

# Print one console-visible runtime event.
def _print_runtime_event(message: str) -> None:
    print(f"[ASLM-Chat] {message}", flush=True)


# Bound metadata checks independently of execution. Calls use their own timeout plus a buffer, up to the cap.
def _worker_timeout_seconds(operation: str, payload: dict[str, Any] | None = None) -> float:
    if operation in ("describe", "supports"):
        return WORKER_DISCOVERY_TIMEOUT_SECONDS
    timeout_s = WORKER_DEFAULT_TIMEOUT_SECONDS
    payload = payload if isinstance(payload, dict) else {}
    if operation == "call":
        arguments = payload.get("arguments")
        if isinstance(arguments, dict):
            try:
                timeout_s = float(arguments.get("timeout_s") or timeout_s)
            except (TypeError, ValueError):
                timeout_s = WORKER_DEFAULT_TIMEOUT_SECONDS
    return min(WORKER_MAX_TIMEOUT_SECONDS, max(1.0, timeout_s + WORKER_TIMEOUT_BUFFER_SECONDS))


# Return whether debug-or-higher MCP events should be printed.
def _is_debug_logging_enabled() -> bool:
    return runtime_settings.is_console_debug_enabled()


# Return whether trace-level MCP events should be printed.
def _is_trace_logging_enabled() -> bool:
    return runtime_settings.is_console_trace_enabled()


# Return a compact one-line preview of arguments or results, truncated to the given length.
def _preview_jsonish(value: Any, limit: int = 240) -> str:
    try:
        if isinstance(value, str):
            rendered = value
        else:
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
    except TypeError:
        rendered = str(value)

    rendered = re.sub(r"\s+", " ", str(rendered or "")).strip()
    if len(rendered) <= limit:
        return rendered
    return f"{rendered[:max(0, limit - 3)].rstrip()}..."


# Return a short textual summary of a tool result payload.
def _summarize_tool_result(result: Any) -> str:
    if isinstance(result, dict) and "_image_b64" in result:
        return f"image:{result.get('_mime_type', 'image')} path={result.get('_path', '') or '(inline)'}"
    if result is None:
        return "empty"
    if isinstance(result, str):
        return f"text chars={len(result)} preview={_preview_jsonish(result, limit=140)}"
    if isinstance(result, (dict, list, tuple)):
        try:
            size_hint = len(result)
        except TypeError:
            size_hint = "?"
        return f"{type(result).__name__} size={size_hint} preview={_preview_jsonish(result, limit=140)}"
    return f"{type(result).__name__} value={_preview_jsonish(result, limit=140)}"


# Return a compact summary of the runtime context passed into a tool. File and directory paths are
# included only when trace logging is enabled.
def _summarize_tool_context(context: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("engine", "model_name", "chat_id", "tool_round_index", "tool_call_index"):
        value = context.get(key)
        if value not in {None, ""}:
            parts.append(f"{key}={value}")

    # Paths are noisy, so they appear only in trace mode.
    if _is_trace_logging_enabled():
        for key in ("server_file", "tools_dir"):
            value = context.get(key)
            if value not in {None, ""}:
                parts.append(f"{key}={value}")

    return ", ".join(parts) if parts else "none"


# Tool quotas and cooldowns

# Return the canonical tool id used for per-response quotas, or an empty string when the event is
# not a quota-limited tool. A tool matches by its id or by an alias that ends in the quota id.
def _quota_tool_id(tool_event: dict[str, Any] | None) -> str:
    if not isinstance(tool_event, dict):
        return ""
    tool_id = _slugify(str(tool_event.get("tool_id") or ""))
    alias = _slugify(str(tool_event.get("alias") or ""))
    for quota_tool_id in TOOL_CALL_QUOTAS:
        if tool_id == quota_tool_id or alias == quota_tool_id or alias.endswith(f"__{quota_tool_id}"):
            return quota_tool_id
    return ""


# Return the normalized web-search effort value from tool arguments. The value may sit at the top
# level or inside a query object.
def _search_effort(arguments: dict[str, Any] | None) -> str:
    if not isinstance(arguments, dict):
        return ""

    value = arguments.get("effort")
    if value is None and isinstance(arguments.get("query"), dict):
        value = arguments["query"].get("effort")
    return str(value or "").strip().lower()


# Return the per-response quota for one tool call: the instant mode quota, the reduced quota for
# high effort web searches, or the default quota of the tool.
def _tool_quota_limit(
    quota_tool_id: str,
    arguments: dict[str, Any] | None = None,
    tool_event: dict[str, Any] | None = None,
) -> int:
    if bool((tool_event or {}).get("instant_mode")):
        return INSTANT_TOOL_CALL_QUOTAS.get(quota_tool_id, TOOL_CALL_QUOTAS[quota_tool_id])
    if quota_tool_id == "web_search" and _search_effort(arguments) == "high":
        return HIGH_EFFORT_WEB_SEARCH_QUOTA
    return TOOL_CALL_QUOTAS[quota_tool_id]


# Append complete model/search tool IO as one timestamped record of a readable JSON array. Logging
# failures are swallowed so they can never break a tool call.
def _write_search_io_event(event: dict[str, Any]) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        **dict(event or {}),
    }
    record = _without_duplicate_preview(record)
    try:
        _SEARCH_IO_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Read the existing array, append the record and rewrite the whole file under the lock.
        with _SEARCH_IO_LOG_LOCK:
            entries: list[Any] = []
            if _SEARCH_IO_LOG_PATH.exists():
                try:
                    loaded = json.loads(_SEARCH_IO_LOG_PATH.read_text(encoding="utf-8") or "[]")
                    if isinstance(loaded, list):
                        entries = loaded
                except Exception:
                    # An unreadable or corrupt log is discarded and started over.
                    entries = []
            entries.append(record)
            _SEARCH_IO_LOG_PATH.write_text(
                json.dumps(entries, ensure_ascii=False, default=str, indent=2),
                encoding="utf-8",
            )
    except Exception:
        logger.debug("Failed to write search IO JSON event.", exc_info=True)


# Remove preview fields from diagnostics when they exactly duplicate the snippet text, recursing
# through lists and dictionaries.
def _without_duplicate_preview(value: Any) -> Any:
    if isinstance(value, list):
        return [_without_duplicate_preview(item) for item in value]
    if not isinstance(value, dict):
        return value

    cleaned = {
        key: _without_duplicate_preview(item)
        for key, item in value.items()
    }
    snippet = cleaned.get("snippet")
    preview = cleaned.get("preview")
    if isinstance(snippet, str) and isinstance(preview, str) and snippet == preview:
        cleaned.pop("preview", None)
    return cleaned


# Log exactly what search and read-page tools receive from and return to the model. Other tools
# are ignored.
def log_search_tool_io(
    phase: str,
    tool_event: dict[str, Any] | None,
    arguments: Any = None,
    context: dict[str, Any] | None = None,
    result: Any = None,
    error: Any = None,
    elapsed_seconds: float | None = None,
) -> None:
    quota_tool_id = _quota_tool_id(tool_event)
    if not quota_tool_id:
        return
    _write_search_io_event(
        {
            "layer": "api_tool_bridge",
            "phase": phase,
            "tool_id": quota_tool_id,
            "tool_event": tool_event or {},
            "context": context or {},
            "arguments": arguments,
            "result": result,
            "error": str(error) if error is not None else None,
            "elapsed_seconds": elapsed_seconds,
        }
    )


# Increment one quota counter and return an error message when the call is over its limit. Return
# None when the call is allowed or the tool has no quota.
def consume_tool_quota(
    tool_event: dict[str, Any] | None,
    counters: dict[str, int],
    arguments: dict[str, Any] | None = None,
) -> str | None:
    quota_tool_id = _quota_tool_id(tool_event)
    if not quota_tool_id:
        return None

    limit = _tool_quota_limit(quota_tool_id, arguments, tool_event)
    current = int(counters.get(quota_tool_id, 0) or 0)
    if current >= limit:
        display_name = str((tool_event or {}).get("tool_name") or quota_tool_id).strip() or quota_tool_id
        if quota_tool_id == "web_search" and _search_effort(arguments) == "high":
            return (
                f"Tool quota exceeded: {display_name} high mode is unavailable "
                "for the rest of this assistant response; use medium or low."
            )
        return (
            f"Tool quota exceeded: {display_name} can be used at most {limit} times "
            "in one assistant response. Stop calling this tool and answer with the evidence already collected."
        )

    counters[quota_tool_id] = current + 1
    return None


# Return whether a tool result is a guardrail or block message rather than fresh evidence. The
# prefixes below are the ones the blocking checks in this module produce.
def is_blocking_tool_result(result: Any) -> bool:
    if is_tool_execution_cancelled(result):
        return True
    if isinstance(result, dict):
        text = str(
            result.get("model_context")
            or result.get("content")
            or result.get("error")
            or ""
        ).strip()
    else:
        text = str(result or "").strip()
    return text.startswith(
        (
            "INVALID_SEARCH_PLAN:",
            "PARALLEL_SEARCH_BATCH_REJECTED:",
            "Duplicate tool call blocked:",
            "Duplicate web_search blocked:",
            "Duplicate read_page blocked:",
            "Tool quota exceeded:",
            "TOOL_EXECUTION_CANCELLED:",
            "SANDBOX_UNAVAILABLE:",
            "INVALID_TOOL_ARGUMENTS:",
        )
    )


# Tool loop limits

# Return the instruction used when the tool loop must stop retrying tools.
def forced_final_prompt_after_tool_blocks() -> str:
    return TOOL_BLOCK_FINAL_PROMPT


# Return the instruction for the immediate tool-free round after a user stop.
def forced_final_prompt_after_tool_cancellation() -> str:
    return TOOL_CANCEL_FINAL_PROMPT


# How many times the tool loop re-prompts a model that ignored user-required tools.
MAX_REQUIRED_TOOL_NUDGES = 2


# Return a bounded number of model/tool rounds for this generation: the optional per-session limit
# from the tool context, never above the adapter cap and never below one.
def tool_round_limit_from_context(
    tool_context: dict[str, Any] | None,
    adapter_limit: int,
) -> int:
    raw_limit = tool_context.get("max_tool_rounds") if isinstance(tool_context, dict) else None
    try:
        requested_limit = int(raw_limit)
    except (TypeError, ValueError):
        requested_limit = adapter_limit
    return min(max(1, requested_limit), max(1, int(adapter_limit)))


# Bound one assistant turn's parallel calls before its transcript is canonicalized. Apply the
# optional global limit first, then the optional per-server limits; excess calls are dropped in
# order, keeping the earliest ones.
def limit_tool_calls_from_context(
    tool_context: dict[str, Any] | None,
    tool_calls: list[dict[str, Any]],
    tool_lookup: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    # Read the global limit; an invalid value means no global limit.
    raw_limit = tool_context.get("max_parallel_tool_calls") if isinstance(tool_context, dict) else None
    try:
        global_limit = max(1, int(raw_limit)) if raw_limit not in (None, "") else None
    except (TypeError, ValueError):
        global_limit = None

    # Read the per-server limits, skipping entries that are not numbers.
    raw_server_limits = (
        tool_context.get("max_parallel_tool_calls_by_server")
        if isinstance(tool_context, dict)
        else None
    )
    server_limits: dict[str, int] = {}
    if isinstance(raw_server_limits, dict):
        for raw_server_id, raw_server_limit in raw_server_limits.items():
            try:
                server_limits[str(raw_server_id).strip()] = max(1, int(raw_server_limit))
            except (TypeError, ValueError):
                # A non-numeric limit for one server is ignored; that server stays unlimited.
                continue

    # Apply the global limit, then drop calls beyond each server's limit.
    limited = tool_calls[:global_limit] if global_limit is not None else list(tool_calls)
    if not server_limits:
        return limited

    server_counts: dict[str, int] = {}
    output: list[dict[str, Any]] = []
    for tool_call in limited:
        alias = str(tool_call.get("name") or "")
        server_id = tool_server_id_for_alias(tool_lookup, alias)
        server_limit = server_limits.get(server_id)
        if server_limit is not None and server_counts.get(server_id, 0) >= server_limit:
            continue
        output.append(tool_call)
        if server_limit is not None:
            server_counts[server_id] = server_counts.get(server_id, 0) + 1
    return output


# Tool conversation compaction

# Return the serialized size of a conversation in characters.
def _conversation_char_count(conversation: list[dict[str, Any]]) -> int:
    try:
        return len(json.dumps(conversation, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return sum(len(str(message)) for message in conversation)


# Return whether a message carries a tool call, in the provider's native message shape.
def _message_contains_tool_call(message: dict[str, Any], provider_format: str) -> bool:
    if message.get("tool_calls"):
        return True
    if provider_format != "google":
        return False
    parts = message.get("parts") if isinstance(message.get("parts"), list) else []
    return any(isinstance(part, dict) and isinstance(part.get("function_call"), dict) for part in parts)


# Compact completed tool history into one memory message while retaining the newest
# provider-native tool pair. Return the conversation unchanged when no compactor is configured,
# the size is below the trigger, nothing can be compacted or the compactor fails.
def maybe_compact_tool_conversation(
    tool_context: dict[str, Any] | None,
    conversation: list[dict[str, Any]],
    *,
    provider_format: str = "standard",
) -> list[dict[str, Any]]:
    # Skip unless a compactor is configured and the conversation exceeds the size trigger.
    if not isinstance(tool_context, dict):
        return conversation
    compactor = tool_context.get("conversation_compactor")
    if not callable(compactor):
        return conversation
    try:
        trigger_chars = max(1, int(tool_context.get("compression_trigger_chars") or 0))
    except (TypeError, ValueError):
        return conversation
    if trigger_chars <= 0 or _conversation_char_count(conversation) < trigger_chars:
        return conversation

    # Keep the leading prefix untouched, shrinking it so it never ends on a tool call.
    try:
        prefix_count = max(0, int(tool_context.get("compression_prefix_messages") or 0))
    except (TypeError, ValueError):
        prefix_count = 0
    prefix_count = min(prefix_count, len(conversation))
    while (
        prefix_count > 0
        and isinstance(conversation[prefix_count - 1], dict)
        and _message_contains_tool_call(conversation[prefix_count - 1], provider_format)
    ):
        prefix_count -= 1

    # Find the newest tool call; everything from it onward stays verbatim.
    keep_from = len(conversation)
    for index in range(len(conversation) - 1, prefix_count - 1, -1):
        message = conversation[index]
        if isinstance(message, dict) and _message_contains_tool_call(message, provider_format):
            keep_from = index
            break
    if keep_from <= prefix_count:
        return conversation

    # Summarize the span between the prefix and the kept tail.
    compacted_span = [dict(message) for message in conversation[prefix_count:keep_from]]
    if not compacted_span:
        return conversation
    try:
        summary = str(compactor(compacted_span, provider_format=provider_format) or "").strip()
    except Exception as exc:  # noqa: BLE001 - compression must not break the active tool loop
        logger.warning("Tool conversation compression failed: %s", exc)
        return conversation
    if not summary:
        return conversation

    # Replace the span with one user message holding the summary.
    memory_text = "[deep research memory]\n" + summary
    if provider_format == "google":
        memory_message = {"role": "user", "parts": [{"text": memory_text}]}
    else:
        memory_message = {"role": "user", "content": memory_text}
    return [
        *conversation[:prefix_count],
        memory_message,
        *conversation[keep_from:],
    ]


# Tool prompts

# Return the owning tool-server id for one public tool alias, or an empty string when unknown.
def tool_server_id_for_alias(tool_lookup: dict[str, dict[str, Any]] | None, alias: str) -> str:
    entry = (tool_lookup or {}).get(str(alias or "")) or {}
    server = entry.get("server") if isinstance(entry, dict) else None
    if not isinstance(server, dict):
        return ""
    return str(server.get("id") or "")


# Describe only the tools actually exposed for this generation, including alias filters. Add the
# live model context of each tool server that provides one.
def available_tools_prompt(tool_lookup: dict[str, dict[str, Any]]) -> str:
    if not tool_lookup:
        return ""

    # Start with the instructions, the call-format contract and one summary line per exposed tool.
    lines = [
        "Available tools for this request (use their supplied parameter schemas):",
        TOOL_CALL_INSTRUCTIONS.strip(),
    ]
    if any(not (entry.get("tool") or {}).get("optional_for_answers") for entry in tool_lookup.values()):
        lines.append(
            "For tasks beyond basic conversation, you MUST call the relevant tools the task depends on before answering. "
            "Tools marked optional are discretionary. "
            "Inspect this list before claiming a capability is unavailable. "
            "Do not call unrelated tools just to satisfy the requirement."
        )
    for alias, entry in tool_lookup.items():
        tool = entry.get("tool") or {}
        description = str(tool.get("description") or tool.get("name") or "").strip()
        summary = description.splitlines()[0][:200] if description else ""
        optional = " (optional)" if tool.get("optional_for_answers") else ""

        # Name the required keys so the model sees the call contract before reading the schema.
        required = [
            str(name)
            for name in (tool.get("parameters") or {}).get("required") or []
            if str(name or "").strip()
        ]
        required_text = f" (required: {', '.join(required)})" if required else ""
        lines.append(f"- {alias}{optional}{required_text}: {summary}")

    # Append each server's model context once; external servers are asked through their worker.
    seen_servers: set[str] = set()
    for entry in tool_lookup.values():
        server = entry.get("server") or {}
        server_id = str(server.get("server_file") or server.get("id") or "")
        if server_id in seen_servers or not server.get("has_model_context"):
            continue
        seen_servers.add(server_id)
        try:
            if server.get("external"):
                # A fresh process reads current sandbox.env values, independent of discovery caches.
                context = _run_worker(server["server_file"], "model_context", {})
            else:
                provider = getattr(server.get("module"), "get_model_context", None)
                context = provider() if callable(provider) else ""
            if isinstance(context, str) and context.strip():
                lines.append(context.strip()[:8000])
        except Exception:
            logger.warning("Could not read model context for tool server %s", server.get("id"))
            lines.append("Tool environment details unavailable; inspect the environment before heavy work.")
    return "\n".join(lines)


# Add live capability context to the conversation without mutating the caller's history.
def with_available_tools_prompt(
    conversation: list[dict[str, Any]], tool_lookup: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    prompt = available_tools_prompt(tool_lookup)
    if not prompt:
        return conversation
    messages = [dict(message) for message in conversation]

    # Merge into the existing system message for backends with one system slot.
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        messages[0]["content"] = messages[0]["content"] + "\n\n" + prompt
    else:
        messages.insert(0, {"role": "system", "content": prompt})
    return messages


# Return the user-required tool-server ids from the generation context that actually expose tools
# in this loop, without duplicates.
def required_tool_server_ids_from_context(
    tool_context: dict[str, Any] | None,
    tool_lookup: dict[str, dict[str, Any]] | None,
) -> list[str]:
    raw_ids = tool_context.get("required_tool_server_ids") if isinstance(tool_context, dict) else None
    if isinstance(raw_ids, str):
        raw_ids = [raw_ids]
    if not isinstance(raw_ids, list):
        return []

    available_server_ids = {
        tool_server_id_for_alias(tool_lookup, alias)
        for alias in (tool_lookup or {})
    }
    required: list[str] = []
    for raw_id in raw_ids:
        server_id = str(raw_id or "").strip()
        if server_id and server_id not in required and server_id in available_server_ids:
            required.append(server_id)
    return required


# Build the supervisor prompt sent to a model that answered without calling the required tools.
def required_tools_reminder_prompt(
    unmet_server_ids: list[str],
    tool_lookup: dict[str, dict[str, Any]] | None,
) -> str:
    aliases_by_server: dict[str, list[str]] = {}
    for alias in tool_lookup or {}:
        server_id = tool_server_id_for_alias(tool_lookup, alias)
        if server_id in unmet_server_ids:
            aliases_by_server.setdefault(server_id, []).append(alias)

    listing = "; ".join(
        f"'{server_id}' (tools: {', '.join(sorted(aliases_by_server.get(server_id, []))) or server_id})"
        for server_id in unmet_server_ids
    )
    return (
        "[command supervisor] The user explicitly requested these tool servers for this message, "
        f"but you have not called any of their tools yet: {listing}. Do not answer from memory. "
        "Call the most relevant of these tools now, then continue your answer using the results."
    )


# Duplicate call detection

# Return a stable representation of tool arguments for duplicate detection: whitespace collapsed,
# JSON-looking strings parsed and dictionary keys sorted, recursively.
def _canonical_tool_arguments(value: Any) -> Any:
    if isinstance(value, str):
        text = re.sub(r"\s+", " ", value).strip()
        if text and text[0] in "[{":
            try:
                return _canonical_tool_arguments(json.loads(text))
            except Exception:
                # Not valid JSON after all, so it stays an ordinary string.
                return text
        return text
    if isinstance(value, dict):
        return {
            str(key): _canonical_tool_arguments(value[key])
            for key in sorted(value.keys(), key=str)
        }
    if isinstance(value, list):
        return [_canonical_tool_arguments(item) for item in value]
    return value


# Return an error message when the same quota-controlled tool call repeats with identical
# arguments within one response; otherwise record its signature and return None.
def consume_duplicate_tool_call(
    tool_event: dict[str, Any] | None,
    arguments: dict[str, Any] | None,
    seen_signatures: set[str],
) -> str | None:
    quota_tool_id = _quota_tool_id(tool_event)
    if not quota_tool_id:
        return None

    canonical_args = _canonical_tool_arguments(arguments or {})
    try:
        args_key = json.dumps(canonical_args, ensure_ascii=False, sort_keys=True, default=str)
    except TypeError:
        args_key = str(canonical_args)
    signature = f"{quota_tool_id}:{args_key}"

    if signature in seen_signatures:
        display_name = str((tool_event or {}).get("tool_name") or quota_tool_id).strip() or quota_tool_id
        return (
            f"Duplicate tool call blocked: {display_name} was already called with the same arguments "
            "in this assistant response. Do not retry identical searches or page reads; use the existing result."
        )

    seen_signatures.add(signature)
    return None


# Cooldown keys

# Extract the stripped read_page URLs from one tool payload; the url argument may be a single
# string, a JSON array in a string, or a list.
def _read_page_urls(arguments: dict[str, Any] | None) -> list[str]:
    if not isinstance(arguments, dict):
        return []
    raw_url = arguments.get("url", "")
    if isinstance(raw_url, str):
        text = raw_url.strip()
        if text and text[0] == "[":
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    raw_url = parsed
                else:
                    raw_url = text
            except Exception:
                # Not valid JSON, so the bracketed text is treated as a plain URL string.
                raw_url = text
        else:
            raw_url = text
    if isinstance(raw_url, list):
        return [str(item).strip() for item in raw_url if str(item or "").strip()]
    return [str(raw_url).strip()] if str(raw_url or "").strip() else []


# Normalize one read_page URL for cooldown comparison: collapse whitespace, lowercase the scheme and
# host, drop a trailing slash from the path and drop the fragment.
def _normalize_read_page_url(url: str) -> str:
    text = re.sub(r"\s+", " ", str(url or "").strip())
    if not text:
        return ""
    try:
        parsed = urlsplit(text)
    except Exception:
        return text.lower()
    if not parsed.scheme or not parsed.netloc:
        return text.rstrip("/").lower()
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or ""
    if path != "/":
        path = path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


# Normalize one cooldown key payload for stable comparison: canonicalize it and lowercase every
# string, recursively.
def _normalize_cooldown_value(value: Any) -> Any:
    canonical = _canonical_tool_arguments(value)
    if isinstance(canonical, str):
        return re.sub(r"\s+", " ", canonical).strip().lower()
    if isinstance(canonical, dict):
        return {
            str(key): _normalize_cooldown_value(canonical[key])
            for key in sorted(canonical.keys(), key=str)
        }
    if isinstance(canonical, list):
        return [_normalize_cooldown_value(item) for item in canonical]
    return canonical


# Resolve the conversation boundary for cooldown bookkeeping: one scope per chat id.
def _tool_cooldown_scope(context: dict[str, Any] | None) -> str:
    chat_id = str((context or {}).get("chat_id") or "").strip().lower()
    return f"chat:{chat_id}" if chat_id else "chat:<unknown>"


# Return the normalized read_page find phrase for cooldown keys (empty when no find is given).
def _normalize_read_page_find(arguments: dict[str, Any] | None) -> str:
    if not isinstance(arguments, dict):
        return ""
    value = arguments.get("find")
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).casefold()


# Build cooldown keys for one search or read_page tool invocation. Each entry is a key unique per
# chat, tool and normalized URL or arguments, paired with a label shown to the model.
def _tool_cooldown_keys(
    tool_event: dict[str, Any] | None,
    arguments: dict[str, Any] | None,
    *,
    context: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    tool_id = _quota_tool_id(tool_event)
    scope = _tool_cooldown_scope(context)
    if tool_id == "read_page":
        urls = [_normalize_read_page_url(url) for url in _read_page_urls(arguments)]
        find_key = _normalize_read_page_find(arguments)
        raw_find = arguments.get("find") if isinstance(arguments, dict) else None
        label_suffix = ""
        if find_key and isinstance(raw_find, str):
            label_suffix = f" (find: {' '.join(raw_find.split())[:80]})"
        return [
            (f"{scope}:{tool_id}:url:{url}" + (f":find:{find_key}" if find_key else ""), f"{url}{label_suffix}")
            for url in dict.fromkeys(url for url in urls if url)
        ]
    if tool_id == "web_search":
        canonical = _normalize_cooldown_value(arguments or {})
        try:
            key = json.dumps(canonical, ensure_ascii=False, sort_keys=True, default=str)
        except TypeError:
            key = str(canonical)
        label = _preview_jsonish(canonical, limit=220)
        return [(f"{scope}:{tool_id}:args:{key}", label)] if key and key != "{}" else []
    return []


# Format the duplicate-tool cooldown message shown to the model, listing each entry with its
# remaining seconds.
def _tool_cooldown_message(tool_id: str, entries: list[tuple[str, int]]) -> str:
    display = "web_search" if tool_id == "web_search" else "read_page"
    thing = "query" if tool_id == "web_search" else "URL"
    lines = [
        f"Duplicate {display} blocked: this {thing} was already used in the last 30 seconds.",
        f"Do not call {display} for it again right now; use the content already returned by the previous tool result.",
        "Repeated calls waste tool calls and add no new evidence.",
        "",
        "Cooldown entries:",
    ]
    for label, remaining in entries:
        lines.append(f"- {label} ({remaining}s remaining)")
    return "\n".join(lines)


# Block repeated search and read-page calls within a short cooldown window. Return the cooldown
# message when every key of the call is still cooling down, otherwise None.
def consume_tool_cooldown(
    tool_event: dict[str, Any] | None,
    arguments: dict[str, Any] | None,
    *,
    context: dict[str, Any] | None = None,
) -> str | None:
    tool_id = _quota_tool_id(tool_event)
    entries = _tool_cooldown_keys(tool_event, arguments, context=context)
    if not tool_id or not entries:
        return None

    # Purge expired cooldowns, then collect the keys of this call that are still active.
    now = time.monotonic()
    with _TOOL_COOLDOWN_LOCK:
        expired = [key for key, expires_at in _TOOL_COOLDOWNS.items() if expires_at <= now]
        for key in expired:
            _TOOL_COOLDOWNS.pop(key, None)

        duplicate_entries: list[tuple[str, int]] = []
        for key, label in entries:
            expires_at = _TOOL_COOLDOWNS.get(key)
            if expires_at and expires_at > now:
                duplicate_entries.append((label, max(1, int(round(expires_at - now)))))

    if len(duplicate_entries) == len(entries):
        return _tool_cooldown_message(tool_id, duplicate_entries)
    return None


# Mark search and read-page calls as recently used, starting their cooldown.
def remember_tool_cooldown(
    tool_event: dict[str, Any] | None,
    arguments: dict[str, Any] | None,
    *,
    context: dict[str, Any] | None = None,
) -> None:
    entries = _tool_cooldown_keys(tool_event, arguments, context=context)
    if not entries:
        return
    expires_at = time.monotonic() + _TOOL_COOLDOWN_SECONDS
    with _TOOL_COOLDOWN_LOCK:
        for key, _label in entries:
            _TOOL_COOLDOWNS[key] = expires_at


# Remove the in-memory tool bookkeeping (cooldowns) owned by one isolated conversation.
def clear_tool_runtime_scope(context: dict[str, Any] | None) -> None:
    scope_prefix = f"{_tool_cooldown_scope(context)}:"
    with _TOOL_COOLDOWN_LOCK:
        scoped_keys = [key for key in _TOOL_COOLDOWNS if key.startswith(scope_prefix)]
        for key in scoped_keys:
            _TOOL_COOLDOWNS.pop(key, None)


# Server discovery cache

# The shared result and retry state for one tools directory and module directory.
@dataclass
class _RegistryDiscovery:
    lock: LockType = field(default_factory=threading.Lock)
    signature: tuple[tuple[str, int], ...] | None = None
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    retry_files: tuple[Path, ...] = ()
    retry_at: float = 0.0


# Compatibility results for one discovered worker, with a shared cooldown after a worker failure.
@dataclass
class _WorkerSupport:
    lock: LockType = field(default_factory=threading.Lock)
    results: dict[tuple[str | None, str | None], bool] = field(default_factory=dict)
    retry_at: float = 0.0


# Clear the discovery cache and shut down the sessions behind it so edits are picked up immediately.
def reset_cache() -> None:
    with _REGISTRY_LOCK:
        _SCOPED_REGISTRY_CACHE.clear()
        user_mcp_client.shutdown_all()
        close_external_workers()


# Normalize one optional module directory path; None means the default module root.
def _normalize_module_dir(module_dir: str | Path | None) -> Path:
    if module_dir is None:
        return MODULE_ROOT
    return Path(module_dir).resolve()


# Build a stable cache key for one tools/module directory pair.
def _registry_scope_key(tools_dir: Path, module_dir: Path) -> str:
    return f"{tools_dir.resolve()}|{module_dir.resolve()}"


# Resolve the tools directory for one registry scope; None means the default tools directory.
def _resolve_tools_dir(tools_dir: str | Path | None = None) -> Path:
    if tools_dir is None:
        return TOOLS_DIR
    return Path(tools_dir).resolve()


# Yield the source files (.py and .json, without bytecode caches) of one local MCP server in a
# stable order.
def _iter_server_source_files(server_dir: Path):
    # A sandbox command can write Python and JSON inside its workspace, which is not tool source.
    roots = (server_dir,)
    if server_dir.name == "mcp-sandbox":
        yield from (path for path in (server_dir / SERVER_FILENAME, server_dir / "sandbox.json") if path.is_file())
        roots = (server_dir / "src", server_dir / "supervisor")
    for root in roots:
        for path in sorted(root.rglob("*"), key=lambda item: str(item).casefold()):
            if path.suffix.lower() in {".py", ".json"} and "__pycache__" not in path.parts and path.is_file():
                yield path


# Build a stable cache signature for one scope: the path and modification time of every local MCP
# server source file, plus the signature of the user mcp.json when present.
def _server_signature_for(tools_dir: Path, module_dir: Path) -> tuple[tuple[str, int], ...]:
    if not tools_dir.exists():
        return ()

    entries: list[tuple[str, int]] = []
    for child in sorted(tools_dir.iterdir(), key=lambda item: item.name.casefold()):
        server_file = child / SERVER_FILENAME
        if not child.is_dir() or not server_file.is_file():
            continue

        for source_file in _iter_server_source_files(child):
            try:
                stat = source_file.stat()
            except OSError:
                # A file that vanished mid-scan simply does not contribute to the signature.
                continue

            entries.append((str(source_file), stat.st_mtime_ns))

    # The user MCP configuration also invalidates the cache when it changes.
    mcp_sig = mcp_json.mcp_json_signature_for(module_dir)
    if mcp_sig is not None:
        entries.append(mcp_sig)

    return tuple(entries)


# Yield the top-level MCP server entrypoints (one mcp-server.py per directory) of one Tools
# directory.
def _iter_server_files_for(tools_dir: Path):
    if not tools_dir.exists():
        return

    for child in sorted(tools_dir.iterdir(), key=lambda item: item.name.casefold()):
        server_file = child / SERVER_FILENAME
        if child.is_dir() and server_file.is_file():
            yield server_file


# Server loading

# Normalize folder and public identifiers into a stable lowercase slug; fall back to "tool".
def _slugify(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    return normalized or "tool"


# Drop previously imported modules loaded from one tool directory, so the next import reads the
# current files.
def _purge_modules_under(server_root: Path) -> None:
    resolved_root = server_root.resolve()
    stale_module_names: list[str] = []

    for module_name, module in list(sys.modules.items()):
        module_file = getattr(module, "__file__", None)
        if not module_file:
            continue

        try:
            module_path = Path(module_file).resolve()
        except OSError:
            # A module whose file path cannot be resolved cannot belong to this tool directory.
            continue

        if module_path.is_relative_to(resolved_root):
            stale_module_names.append(module_name)

    for module_name in stale_module_names:
        sys.modules.pop(module_name, None)


# Load one mcp-server.py file into an isolated Python module under a unique module name.
def _load_module(server_file: Path) -> ModuleType:
    _purge_modules_under(server_file.parent)

    module_name = f"aslm_chat_mcp_server_{_slugify(server_file.parent.name)}"
    spec = importlib.util.spec_from_file_location(module_name, server_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load MCP server module from {server_file}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Return the isolated Python executable assigned to one tool server, or None when it cannot be
# resolved.
def _get_worker_python(server_file: Path) -> Path | None:
    try:
        from Services import venv_manager

        return venv_manager.get_tool_python(server_file.parent.name)
    except Exception as exc:
        logger.warning("Could not resolve tool venv for %s: %s", server_file, exc)
        return None


# Stop all persistent external tool workers owned by this process, and the shared async runner.
def close_external_workers() -> None:
    with _WORKER_SESSION_LOCK:
        sessions = list(_WORKER_SESSIONS.values())
        _WORKER_SESSIONS.clear()

    for session in sessions:
        session.close()

    # Drop the async runner too; it is recreated on the next async tool call.
    global _ASYNC_CALLABLE_RUNNER
    with _ASYNC_CALLABLE_RUNNER_LOCK:
        runner = _ASYNC_CALLABLE_RUNNER
        _ASYNC_CALLABLE_RUNNER = None
    if runner is not None:
        runner.close()


# Make sure no tool worker processes outlive the application.
atexit.register(close_external_workers)


# Return the long-lived worker session for one external tool server, replacing it when the server's
# Python changed.
def _get_worker_session(server_file: Path) -> ExternalWorkerSession:
    python_path = _get_worker_python(server_file)
    if python_path is None:
        raise RuntimeError(f"No isolated Python environment is available for {server_file.parent.name}.")

    session_key = str(server_file.resolve())
    with _WORKER_SESSION_LOCK:
        session = _WORKER_SESSIONS.get(session_key)
        if session is None or session.python_path != python_path:
            if session is not None:
                session.close()
            session = ExternalWorkerSession(server_file, python_path)
            _WORKER_SESSIONS[session_key] = session
        return session


# Run one tool worker operation and return its result payload. A persistent call goes through the
# server's long-lived session; otherwise a fresh worker process handles exactly this operation.
# Raise RuntimeError when the worker fails or returns no valid envelope.
def _run_worker(
    server_file: Path,
    operation: str,
    payload: dict[str, Any] | None = None,
    *,
    persistent: bool = False,
    cancellation: ActiveToolExecution | None = None,
) -> Any:
    # Persistent mode: the session closes its worker when the execution is cancelled.
    if persistent:
        session = _get_worker_session(server_file)
        if cancellation is not None:
            cancellation.set_cancel_callback(session.close)
        try:
            return session.request(
                operation,
                payload,
                timeout_s=_worker_timeout_seconds(operation, payload),
                cancellation=cancellation,
            )
        finally:
            if cancellation is not None:
                cancellation.clear_cancel_callback()

    # One-shot mode: spawn a worker, send the payload on stdin and wait for it to finish.
    python_path = _get_worker_python(server_file)
    if python_path is None:
        raise RuntimeError(f"No isolated Python environment is available for {server_file.parent.name}.")

    request_payload = json.dumps(payload or {}, ensure_ascii=False)
    process = subprocess.Popen(
        [str(python_path), str(WORKER_FILE), operation, str(server_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(server_file.parent),
        env=_venv_subprocess_env(python_path),
        **_tool_process_group_kwargs(),
    )
    if cancellation is not None:
        cancellation.set_cancel_callback(lambda: _terminate_tool_process(process))
    try:
        stdout, stderr = process.communicate(
            input=request_payload,
            timeout=_worker_timeout_seconds(operation, payload),
        )
    except subprocess.TimeoutExpired:
        _terminate_tool_process(process)
        raise
    finally:
        if cancellation is not None:
            cancellation.clear_cancel_callback()

    # The envelope is the last JSON line of stdout; earlier lines may be incidental output.
    stdout = (stdout or "").strip()
    stderr = (stderr or "").strip()
    if not stdout:
        raise RuntimeError(stderr or f"Tool worker returned no output for {server_file}.")

    envelope = None
    for line in reversed(stdout.splitlines()):
        try:
            envelope = json.loads(line)
            break
        except json.JSONDecodeError:
            # Not the envelope; keep looking at earlier lines.
            continue
    if not isinstance(envelope, dict):
        raise RuntimeError(f"Tool worker returned invalid JSON: {stdout[:500]}")

    if not envelope.get("ok"):
        error = str(envelope.get("error") or stderr or "Unknown tool worker error.")
        raise RuntimeError(error)

    return envelope.get("result")


# Load one server definition through its isolated worker, without importing the server into the
# Django process.
def _load_external_server(server_file: Path) -> dict[str, Any]:
    description = _run_worker(server_file, "describe", {})
    if not isinstance(description, dict):
        raise ValueError("Tool worker describe response must be a dictionary.")

    server_id = _slugify(str(description.get("id") or server_file.parent.name))
    tools = description.get("tools")
    if not isinstance(tools, list) or not tools:
        raise ValueError("Tool worker did not return any tools.")

    return {
        "id": server_id,
        "name": str(description.get("name") or server_file.parent.name).strip() or server_file.parent.name,
        "description": str(description.get("description") or "").strip(),
        "requires_docker": bool(description.get("requires_docker")),
        "fresh_process_per_call": bool(description.get("fresh_process_per_call")),
        "has_model_context": bool(description.get("has_model_context")),
        "tools": tools,
        "module": None,
        "supports": None,
        "server_callable": None,
        "tool_handlers": {},
        "server_file": server_file,
        "external": True,
        "worker_support": _WorkerSupport(),
    }


# Return a JSON-schema-like mapping suitable for tool payloads; anything that is not a dictionary
# becomes an empty object schema.
def _normalize_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    normalized = dict(schema)
    normalized.setdefault("type", "object")
    normalized.setdefault("properties", {})
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}

    return normalized


# Return the generic server dispatcher when the module exports one, else None.
def _resolve_server_callable(module: ModuleType):
    for attr_name in SERVER_DISPATCHER_NAMES:
        candidate = getattr(module, attr_name, None)
        if callable(candidate):
            return candidate

    return None


# Return the explicit per-tool handlers exported by a server module, keyed by tool id slug.
def _normalize_tool_handlers(module: ModuleType) -> dict[str, Any]:
    raw_handlers: Any = None
    for attr_name in TOOL_HANDLER_NAMES:
        raw_handlers = getattr(module, attr_name, None)
        if raw_handlers is not None:
            break

    if not isinstance(raw_handlers, dict):
        return {}

    normalized_handlers: dict[str, Any] = {}
    for raw_key, raw_value in raw_handlers.items():
        if callable(raw_value):
            normalized_handlers[_slugify(str(raw_key or ""))] = raw_value

    return normalized_handlers


# Collect the optional argument-only preflight handlers (preparers) of an in-process server, keyed
# by tool id slug.
def _normalize_tool_preparers(module: ModuleType) -> dict[str, Any]:
    raw_preparers: Any = None
    for attr_name in TOOL_PREPARER_NAMES:
        raw_preparers = getattr(module, attr_name, None)
        if raw_preparers is not None:
            break
    if not isinstance(raw_preparers, dict):
        return {}
    return {
        _slugify(str(raw_key or "")): raw_value
        for raw_key, raw_value in raw_preparers.items()
        if callable(raw_value)
    }


# Validate and normalize the tool definitions exposed by one server, giving each tool a unique slug
# id and a public alias of the form "<server_id>__<tool_id>". Raise ValueError for an empty list,
# a non-dictionary tool or a duplicate tool id.
def _normalize_server_tools(raw_tools: Any, server_id: str) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list) or not raw_tools:
        raise ValueError("MCP server module must expose a non-empty TOOLS list")

    normalized_tools: list[dict[str, Any]] = []
    seen_tool_ids: set[str] = set()

    # Give every tool a unique id, a name, a normalized parameter schema and its public alias.
    for index, raw_tool in enumerate(raw_tools, start=1):
        if not isinstance(raw_tool, dict):
            raise ValueError("Each MCP server tool definition must be a dictionary")

        tool_id = _slugify(str(raw_tool.get("id") or f"tool_{index}"))
        if tool_id in seen_tool_ids:
            raise ValueError(f"Duplicate tool id '{tool_id}' in server '{server_id}'")

        seen_tool_ids.add(tool_id)

        name = str(raw_tool.get("name") or tool_id).strip() or tool_id
        description = str(raw_tool.get("description") or "").strip()
        parameters = _normalize_schema(raw_tool.get("parameters"))

        normalized_tools.append(
            {
                "id": tool_id,
                "alias": f"{server_id}__{tool_id}",
                "name": name,
                "description": description,
                "parameters": parameters,
                "prepares_arguments": bool(raw_tool.get("prepares_arguments")),
            }
        )

    return normalized_tools


# Append the servers configured in MCP/mcp.json to the registry payload. A failure is logged and
# leaves the already discovered servers untouched.
def _merge_user_mcp_servers(
    discovered: dict[str, dict[str, Any]],
    *,
    module_dir: Path | None = None,
) -> None:
    try:
        resolved_module_dir = _normalize_module_dir(module_dir)
        if resolved_module_dir == MODULE_ROOT:
            mcp_json.ensure_default_mcp_json()
        reserved = set(discovered.keys())
        entries = (
            mcp_json.iter_user_mcp_entries(reserved)
            if resolved_module_dir == MODULE_ROOT
            else mcp_json.iter_user_mcp_entries_for(resolved_module_dir, reserved)
        )

        # Keep the connection outcome distinct from a successful empty tool list.
        for entry in entries:
            tools, err = user_mcp_client.fetch_tool_definitions(entry)
            placeholder = resolved_module_dir / "MCP" / f".user_mcp_{entry.server_id}"
            discovered[entry.server_id] = {
                "id": entry.server_id,
                "name": entry.display_name,
                "description": f"User MCP server ({entry.transport})",
                "tools": tools,
                "user_mcp": True,
                "connection_error": err,
                "user_mcp_entry": entry,
                "module": None,
                "supports": None,
                "server_callable": None,
                "tool_handlers": {},
                "server_file": placeholder,
                "external": False,
                "source_tools_dir": str(_resolve_tools_dir(resolved_module_dir / "Tools")),
                "source_module_dir": str(resolved_module_dir),
            }
    except Exception as exc:
        logger.warning("Failed to merge user MCP servers: %s", exc)


# Validate a local MCP module and build its normalized server definition. Raise ValueError when the
# metadata is invalid or the module exports neither per-tool handlers nor a generic dispatcher.
def _extract_server_definition(module: ModuleType, folder_name: str, server_file: Path) -> dict[str, Any]:
    raw_server: Any = {}

    # Support both current and legacy metadata export names.
    for attr_name in SERVER_METADATA_NAMES:
        raw_server = getattr(module, attr_name, None)
        if raw_server is not None:
            break

    if raw_server is None:
        raw_server = {}
    if not isinstance(raw_server, dict):
        raise ValueError("MCP server module must expose an MCP_SERVER dictionary")

    # Accept the legacy single TOOL export when TOOLS is absent.
    raw_tools = getattr(module, "TOOLS", None)
    if raw_tools is None:
        legacy_tool = getattr(module, "TOOL", None)
        if isinstance(legacy_tool, dict):
            raw_tools = [legacy_tool]

    # Collect the metadata, handlers and tools; tools with a preparer are marked as preparing arguments.
    server_id = _slugify(str(raw_server.get("id") or folder_name))
    server_name = str(raw_server.get("name") or folder_name).strip() or folder_name
    description = str(raw_server.get("description") or "").strip()
    supports_fn = getattr(module, "supports", None)
    tool_handlers = _normalize_tool_handlers(module)
    tool_preparers = _normalize_tool_preparers(module)
    server_callable = _resolve_server_callable(module)
    tools = _normalize_server_tools(raw_tools, server_id)
    for tool_definition in tools:
        if tool_definition["id"] in tool_preparers:
            tool_definition["prepares_arguments"] = True

    # A server is valid only if it exposes either dedicated handlers per tool
    # or one generic dispatcher that can receive tool invocations.
    if not tool_handlers and server_callable is None:
        raise ValueError(
            "MCP server module must expose TOOL_HANDLERS or a generic call_tool/tool dispatcher"
        )

    return {
        "id": server_id,
        "name": server_name,
        "description": description,
        "requires_docker": bool(raw_server.get("requires_docker")),
        "fresh_process_per_call": bool(raw_server.get("fresh_process_per_call")),
        "has_model_context": callable(getattr(module, "get_model_context", None)),
        "tools": tools,
        "module": module,
        "supports": supports_fn if callable(supports_fn) else None,
        "server_callable": server_callable,
        "tool_handlers": tool_handlers,
        "tool_preparers": tool_preparers,
        "server_file": server_file,
        "external": False,
        "source_tools_dir": str(server_file.parent.parent),
        "source_module_dir": str(server_file.parent.parent.parent),
    }


# Share discovery across requests for one scope and retry failed workers without discarding healthy servers.
def _ensure_registry_loaded_for(
    tools_dir: str | Path | None = None,
    module_dir: str | Path | None = None,
) -> tuple[dict[str, dict[str, Any]], bool]:
    resolved_tools_dir = _resolve_tools_dir(tools_dir)
    resolved_module_dir = _normalize_module_dir(module_dir)
    scope_key = _registry_scope_key(resolved_tools_dir, resolved_module_dir)
    with _REGISTRY_LOCK:
        discovery = _SCOPED_REGISTRY_CACHE.get(scope_key)
        if discovery is None:
            discovery = _RegistryDiscovery()
            _SCOPED_REGISTRY_CACHE[scope_key] = discovery

    # Keep one discovery pass in flight for this scope, even when several HTTP requests arrive together.
    with discovery.lock:
        if resolved_module_dir == MODULE_ROOT and mcp_json.mcp_json_signature_for(resolved_module_dir) is None:
            try:
                mcp_json.ensure_default_mcp_json()
            except OSError as exc:
                logger.warning("Could not prepare default MCP configuration: %s", exc)
        signature = _server_signature_for(resolved_tools_dir, resolved_module_dir)
        reload_sources = signature != discovery.signature
        if reload_sources or (discovery.retry_files and time.monotonic() >= discovery.retry_at):
            _discover_registry(discovery, signature, resolved_tools_dir, resolved_module_dir, reload_sources)
        return discovery.servers, bool(discovery.retry_files)


# Publish a new registry after a source change, or replace only the entries whose workers recover.
def _discover_registry(
    discovery: _RegistryDiscovery,
    signature: tuple[tuple[str, int], ...],
    tools_dir: Path,
    module_dir: Path,
    reload_sources: bool,
) -> None:
    if reload_sources:
        if discovery.signature is not None:
            close_external_workers()
            user_mcp_client.shutdown_all()
        server_files = _iter_server_files_for(tools_dir)
        discovered: dict[str, dict[str, Any]] = {}
    else:
        server_files = iter(discovery.retry_files)
        discovered = dict(discovery.servers)

    # Isolated workers describe their tools through the subprocess protocol.
    failed_workers = []
    for server_file in server_files:
        external = _get_worker_python(server_file) is not None
        try:
            if external:
                server_definition = _load_external_server(server_file)
            else:
                module = _load_module(server_file)
                server_definition = _extract_server_definition(module, server_file.parent.name, server_file)
            server_definition["source_tools_dir"] = str(tools_dir)
            server_definition["source_module_dir"] = str(module_dir)
            discovered[server_definition["id"]] = server_definition
        except Exception as exc:
            logger.warning("Skipping invalid MCP server module %s: %s", server_file, exc)
            if external:
                failed_workers.append(server_file)

    # A worker retry must reuse existing user MCP sessions and the successful local descriptions.
    if reload_sources:
        _merge_user_mcp_servers(discovered, module_dir=module_dir)
    discovery.signature = signature
    discovery.servers = discovered
    discovery.retry_files = tuple(failed_workers)
    discovery.retry_at = time.monotonic() + DISCOVERY_RETRY_SECONDS


# Discover and cache the valid local MCP-style server modules of the default scope.
def _ensure_registry_loaded() -> dict[str, dict[str, Any]]:
    registry, _ = _ensure_registry_loaded_for(TOOLS_DIR, MODULE_ROOT)
    return registry


# Server lookup

# Return the worker's compatibility result, or None while it is unavailable after a failed check.
def _check_worker_support(
    server_definition: dict[str, Any],
    engine: str | None,
    model_name: str | None,
) -> bool | None:
    support: _WorkerSupport = server_definition["worker_support"]
    key = (engine, model_name)
    with support.lock:
        if key in support.results:
            return support.results[key]
        if time.monotonic() < support.retry_at:
            return None
        try:
            result = bool(_run_worker(
                Path(server_definition["server_file"]),
                "supports",
                {"engine": engine, "model_name": model_name},
            ))
        except Exception as exc:
            support.retry_at = time.monotonic() + DISCOVERY_RETRY_SECONDS
            logger.warning("Server %s support check failed: %s", server_definition["id"], exc)
            return None
        support.results[key] = result
        return result


# Return whether a server supports the current engine and model, with None for a failed worker check.
def _server_is_supported(
    server_definition: dict[str, Any],
    engine: str | None,
    model_name: str | None,
) -> bool | None:
    if server_definition.get("user_mcp"):
        return True
    if server_definition.get("external"):
        return _check_worker_support(server_definition, engine, model_name)

    supports_fn = server_definition.get("supports")
    if not callable(supports_fn):
        return True

    try:
        return bool(supports_fn(engine=engine, model_name=model_name))
    except TypeError:
        # Older handlers may still accept only positional arguments.
        try:
            return bool(supports_fn(engine, model_name))
        except Exception as exc:
            logger.warning("Server %s support check failed: %s", server_definition["id"], exc)
            return False
    except Exception as exc:
        logger.warning("Server %s support check failed: %s", server_definition["id"], exc)
        return False


# Return the discovered servers (serialized for the frontend) that support the current engine and
# model, leaving out servers that are not offered to the model.
def list_servers(
    engine: str | None = None,
    model_name: str | None = None,
    *,
    tools_dir: str | Path | None = None,
    module_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    servers, _ = list_server_catalog(engine, model_name, tools_dir=tools_dir, module_dir=module_dir)
    return servers


# Use the original local discovery order and keep user MCP servers in configuration order.
def _server_catalog_order(server_definition: dict[str, Any]) -> tuple[int, str]:
    if server_definition.get("user_mcp"):
        return (1, "")
    return (0, server_definition["server_file"].parent.name.casefold())


# Return the available tools and whether a worker failure left the catalog incomplete.
def list_server_catalog(
    engine: str | None = None,
    model_name: str | None = None,
    *,
    tools_dir: str | Path | None = None,
    module_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    registry, incomplete = _ensure_registry_loaded_for(tools_dir, module_dir)
    servers = []
    for server_definition in sorted(registry.values(), key=_server_catalog_order):
        if server_definition.get("id") in NON_MODEL_TOOL_SERVER_IDS:
            continue
        supported = _server_is_supported(server_definition, engine, model_name)
        if supported:
            servers.append(_serialize_server(server_definition))
        incomplete |= supported is None
    return servers, incomplete


# Return one discovered server when it is available in the current context, else None. The scope
# comes from tool_source_map when it names the server, and a scoped miss falls back to the default
# registry.
def get_server(
    server_id: str | None,
    engine: str | None = None,
    model_name: str | None = None,
    *,
    tools_dir: str | Path | None = None,
    module_dir: str | Path | None = None,
    tool_source_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    normalized_id = _slugify(str(server_id or ""))
    if not normalized_id or normalized_id in NON_MODEL_TOOL_SERVER_IDS:
        return None

    # Pick the registry scope the server was registered from.
    source = (tool_source_map or {}).get(normalized_id) or {}
    scoped_tools_dir = source.get("tools_dir") or tools_dir
    scoped_module_dir = source.get("module_dir") or module_dir

    registry, _ = _ensure_registry_loaded_for(scoped_tools_dir, scoped_module_dir)
    server_definition = registry.get(normalized_id)
    if not server_definition:
        if scoped_tools_dir is not None or scoped_module_dir is not None:
            registry = _ensure_registry_loaded()
            server_definition = registry.get(normalized_id)
        if not server_definition:
            return None
    if not _server_is_supported(server_definition, engine, model_name):
        return None

    return server_definition


# Registry serialization

# Return the frontend-facing representation of one tool.
def _serialize_tool(tool_definition: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": tool_definition["id"],
        "name": tool_definition["name"],
        "description": tool_definition["description"],
    }


# Return the frontend-facing representation of one server.
def _serialize_server(server_definition: dict[str, Any]) -> dict[str, Any]:
    tools = [_serialize_tool(tool_definition) for tool_definition in server_definition["tools"]]
    payload: dict[str, Any] = {
        "id": server_definition["id"],
        "name": server_definition["name"],
        "description": server_definition["description"],
        "tool_count": len(tools),
        "tools": tools,
    }
    if server_definition.get("requires_docker"):
        payload["requires_docker"] = True
    if server_definition.get("user_mcp"):
        payload["user_mcp"] = True
        payload["config_key"] = server_definition["user_mcp_entry"].config_key
        payload["connection_error"] = server_definition["connection_error"]
    return payload


# Ollama tool definitions

# Tools offered only to multimodal (vision-capable) models. The image vertical is
# useless to a text-only model — it cannot look at what it found — so it stays out
# of the tool list entirely instead of wasting a call round.
VISION_ONLY_TOOL_IDS = frozenset({"image_search"})


# Return whether the model supports vision, read from the shared runtime metadata file. Without a
# usable record the answer is False; the active model is used only when none is passed.
def model_supports_vision(engine: str | None, model_name: str | None) -> bool:
    try:
        payload = json.loads((TOOLS_DIR / "model_runtime_metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    active = payload.get("active")
    active = active if isinstance(active, dict) else {}
    engine = str(engine or active.get("engine") or "").strip()
    model_name = str(model_name or active.get("model") or "").strip()
    models = payload.get("models")
    if not engine or not model_name or not isinstance(models, dict):
        return False

    # An explicit model must never inherit capabilities from a different active model.
    record = models.get(f"{engine}:{model_name}")
    capabilities = record.get("capabilities") if isinstance(record, dict) else None
    return isinstance(capabilities, dict) and capabilities.get("vision") is True


# Build Ollama-compatible tool payloads for one or more selected servers. Return the payload list
# and a lookup from public alias to its server and tool definitions. In instant mode the web
# search and read_page definitions are replaced by their restricted public variants.
def build_ollama_tools(
    server_ids: str | list[str] | None,
    engine: str | None = None,
    model_name: str | None = None,
    *,
    tool_source_map: dict[str, dict[str, Any]] | None = None,
    allowed_tool_aliases: list[str] | set[str] | tuple[str, ...] | None = None,
    instant_mode: bool = False,
    instant_search_batch_size: int | None = None,
    model_vision: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if isinstance(server_ids, str):
        server_ids = [server_ids] if server_ids else []
    elif not server_ids:
        server_ids = []

    if model_vision is None:
        model_vision = model_supports_vision(engine, model_name)

    tools: list[dict[str, Any]] = []
    tool_lookup: dict[str, dict[str, Any]] = {}
    allowed_aliases = {
        str(alias).strip()
        for alias in (allowed_tool_aliases or [])
        if str(alias).strip()
    }

    # Collect the tools of each selected server, applying the alias, vision and duplicate filters.
    for server_id in server_ids:
        server_definition = WIDGET_SERVER if server_id == WIDGET_SERVER_ID else get_server(
            server_id, engine=engine, model_name=model_name, tool_source_map=tool_source_map,
        )
        if not server_definition:
            continue

        for tool_definition in server_definition["tools"]:
            alias = tool_definition["alias"]
            if allowed_aliases and alias not in allowed_aliases:
                continue

            # Vision gate: unknown capabilities (None) fail CLOSED — a text-only
            # model must never see the image tools by accident.
            if tool_definition.get("id") in VISION_ONLY_TOOL_IDS and model_vision is not True:
                continue

            # Tool aliases are global in the conversation, so skip duplicates
            # when multiple selected servers resolve to the same public alias.
            if alias in tool_lookup:
                continue

            # Instant mode: give the model the restricted copy of the web search tools; the
            # shared definition stays untouched.
            public_tool_definition = tool_definition
            if instant_mode and server_definition.get("id") == "web_search":
                public_tool_definition = copy.deepcopy(tool_definition)
                public_tool_definition["instant_mode"] = True
                if public_tool_definition.get("id") == "web_search":
                    required_batch_size = (
                        INSTANT_SEARCH_BATCH_LIMIT
                        if instant_search_batch_size == INSTANT_SEARCH_BATCH_LIMIT
                        else None
                    )
                    description, parameters = _instant_web_search_contract(required_batch_size)
                    public_tool_definition["description"] = description
                    public_tool_definition["parameters"] = parameters
                    if required_batch_size is not None:
                        public_tool_definition["instant_search_batch_size"] = required_batch_size
                elif public_tool_definition.get("id") == "read_page":
                    parameters = copy.deepcopy(public_tool_definition.get("parameters") or {})
                    url_schema = (parameters.get("properties") or {}).get("url")
                    if isinstance(url_schema, dict):
                        for option in url_schema.get("oneOf") or []:
                            if isinstance(option, dict) and option.get("type") == "array":
                                option["maxItems"] = INSTANT_SEARCH_BATCH_LIMIT
                    public_tool_definition["parameters"] = parameters

            # Publish the tool to the model and register it in the alias lookup.
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": alias,
                        "description": public_tool_definition["description"] or public_tool_definition["name"],
                        "parameters": public_tool_definition["parameters"],
                    },
                }
            )
            tool_lookup[alias] = {"server": server_definition, "tool": public_tool_definition}

    # Debug output: which servers and tools ended up in the registry for this request.
    if tools and _is_debug_logging_enabled():
        selected_servers = []
        for server_id in server_ids:
            server_definition = WIDGET_SERVER if server_id == WIDGET_SERVER_ID else get_server(
                server_id,
                engine=engine,
                model_name=model_name,
                tool_source_map=tool_source_map,
            )
            if server_definition:
                selected_servers.append(server_definition["id"])

        _print_runtime_event(
            "Tool registry prepared: "
            f"engine={engine or 'unknown'}, "
            f"model={model_name or '(auto)'}, "
            f"servers={selected_servers or list(server_ids)}, "
            f"tools={len(tools)}"
        )
        if _is_trace_logging_enabled():
            aliases = ", ".join(sorted(tool_lookup.keys(), key=str.casefold))
            _print_runtime_event(f"Tool aliases: {aliases}")

    return tools, tool_lookup


# Tool callables

# Await an async callable with the provided arguments.
async def _run_async_callable(callable_fn, *args: Any) -> Any:
    return await callable_fn(*args)


# Call a synchronous callable with the provided arguments.
def _run_sync_callable(callable_fn, *args: Any) -> Any:
    return callable_fn(*args)


# Execute sync and async callables behind one shared helper; an async callable runs on the shared
# event loop and can be cancelled through the execution handle.
def _execute_callable(
    callable_fn,
    *args: Any,
    cancellation: ActiveToolExecution | None = None,
) -> Any:
    if inspect.iscoroutinefunction(callable_fn):
        return _get_async_callable_runner().run(
            _run_async_callable(callable_fn, *args),
            cancellation=cancellation,
        )

    return _run_sync_callable(callable_fn, *args)


# Call a generic server dispatcher with a tolerant signature strategy: the number of parameters
# decides whether it receives the arguments only, the arguments and context, or the tool id too.
def _dispatch_server_callable(
    callable_fn,
    tool_id: str,
    arguments: dict[str, Any],
    context: dict[str, Any],
    cancellation: ActiveToolExecution | None = None,
) -> Any:
    parameter_names = list(inspect.signature(callable_fn).parameters)

    # Accept older dispatchers that still use positional signatures instead of
    # the newer ``(tool_id, arguments, context)`` convention.
    if len(parameter_names) <= 1:
        return _execute_callable(callable_fn, arguments, cancellation=cancellation)

    if len(parameter_names) == 2:
        first_name = parameter_names[0].lower()
        if first_name in {"tool_id", "tool", "name", "tool_name"}:
            return _execute_callable(callable_fn, tool_id, arguments, cancellation=cancellation)

        return _execute_callable(callable_fn, arguments, context, cancellation=cancellation)

    return _execute_callable(callable_fn, tool_id, arguments, context, cancellation=cancellation)


# Tool results

# Convert a tool result into text suitable for a model tool message. Shared files and results with
# a model_context use that text; other structured values become indented JSON.
def _serialize_tool_result(result: Any) -> str:
    if result is None:
        return "Tool returned no content."

    if isinstance(result, str):
        return result

    shared_file = _extract_shared_file_payload(result)
    if shared_file is not None:
        filename = str(shared_file.get("filename") or shared_file.get("name") or shared_file.get("path") or "file")
        return str(shared_file.get("model_context") or f"Shared file ready for download: {filename}")

    if isinstance(result, dict) and isinstance(result.get("model_context"), str):
        return result["model_context"]

    if isinstance(result, (dict, list, tuple, int, float, bool)):
        return json.dumps(result, ensure_ascii=False, indent=2)

    return str(result)


# Parse a JSON object that a tool returned as a plain string; anything else is returned unchanged.
def _coerce_tool_result_object(result: Any) -> Any:
    if not isinstance(result, str):
        return result
    text = result.strip()
    if not text.startswith("{"):
        return result
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return result
    return parsed if isinstance(parsed, dict) else result


# Return a normalized shared-file payload from direct or sandbox-wrapped results, or None when the
# result does not describe a shared file with a path.
def _extract_shared_file_payload(result: Any) -> dict[str, Any] | None:
    result = _coerce_tool_result_object(result)
    if not isinstance(result, dict):
        return None

    # Find the shared-file dictionary: the result itself, a share_file result or a nested file.
    candidate: Any = result
    sandbox_share = result.get("tool") == "share_file" and isinstance(result.get("result"), dict)
    if sandbox_share:
        candidate = result["result"]
    elif result.get("kind") != "shared_file" and isinstance(result.get("file"), dict):
        candidate = result["file"]

    if not isinstance(candidate, dict) or candidate.get("kind") != "shared_file":
        return None

    path = str(candidate.get("path") or candidate.get("file") or "").strip()
    if not path:
        return None

    # Keep one download URL for both the live tool result and the stored message.
    filename = str(
        candidate.get("filename")
        or candidate.get("name")
        or Path(path).name
        or "download"
    )
    payload = dict(candidate)
    payload["kind"] = "shared_file"
    payload["path"] = path
    payload["filename"] = filename
    if not payload.get("download_url") and not payload.get("downloadUrl"):
        download_path = str(payload.get("host_path") or "").strip() or (path if sandbox_share else "")
        if download_path:
            payload["download_url"] = "/api/shared-file/download/?" + urlencode(
                {"path": download_path, "name": filename}
            )
    return payload


# Return frontend metadata for rich structured tool results: a shared file, or a result that has a
# model_context together with ui or sources. Return None for any other result.
def _extract_structured_tool_result(result: Any) -> dict[str, Any] | None:
    result = _coerce_tool_result_object(result)
    if not isinstance(result, dict):
        return None
    shared_file = _extract_shared_file_payload(result)
    if shared_file is not None:
        return {
            "kind": "shared_file",
            "file": shared_file,
            "ui": {
                "kind": "shared_file",
                "status": "done",
                "file": shared_file,
            },
        }
    if not isinstance(result.get("model_context"), str):
        return None
    if not isinstance(result.get("ui"), dict) and not isinstance(result.get("sources"), list):
        return None
    return result


# Split one tool result into model-visible text and UI-only metadata (structured content and the
# tool UI state for the frontend).
def split_tool_result_payload(content: Any) -> tuple[str, dict[str, Any]]:
    # A cancelled execution becomes a text the model must not retry, with a cancelled UI state.
    if is_tool_execution_cancelled(content):
        model_context = (
            "TOOL_EXECUTION_CANCELLED: The user stopped this tool call. "
            "Do not retry it unless the user explicitly asks you to start again."
        )
        structured = {
            "model_context": model_context,
            "sources": [],
            "ui": {
                "kind": "tool_execution",
                "status": "cancelled",
                "cancelled": True,
            },
        }
        return model_context, {
            "structured_content": structured,
            "tool_ui": structured["ui"],
        }

    # An inline image shows only a placeholder to the model; the image goes to the UI.
    if isinstance(content, dict) and "_image_b64" in content:
        return f"[Image: {content.get('_path', 'image')}]", _image_tool_result_extras(content)

    # A structured result keeps its metadata for the frontend.
    structured = _extract_structured_tool_result(content)
    if isinstance(structured, dict):
        extras: dict[str, Any] = {"structured_content": structured}
        ui_payload = structured.get("ui")
        if isinstance(ui_payload, dict):
            extras["tool_ui"] = ui_payload
        return _serialize_tool_result(content), extras

    # A wrapped result carries its own model text and optional structured metadata.
    if isinstance(content, dict) and "_tool_result_content" in content:
        extras: dict[str, Any] = {}
        wrapped_structured = content.get("_tool_result_structured")
        if isinstance(wrapped_structured, dict):
            extras["structured_content"] = wrapped_structured
            ui_payload = wrapped_structured.get("ui")
            if isinstance(ui_payload, dict):
                extras["tool_ui"] = ui_payload
        return str(content.get("_tool_result_content") or ""), extras

    return _serialize_tool_result(content), {}


# Build UI-only metadata for an inline image tool result, with a base64 preview and the
# optional size and dimension fields. Return an empty dictionary when there is no image data.
def _image_tool_result_extras(content: dict[str, Any]) -> dict[str, Any]:
    data_base64 = content.get("_image_b64")
    if not data_base64:
        return {}

    mime_type = str(content.get("_mime_type") or "image/png").strip().lower()
    if not mime_type or mime_type == "image":
        mime_type = "image/png"
    elif "/" not in mime_type:
        mime_type = f"image/{mime_type}"

    # Inline preview payload for the UI, plus the optional size and dimension fields.
    payload: dict[str, Any] = {
        "path": content.get("_path", ""),
        "kind": "image",
        "mime": mime_type,
        "preview": {
            "type": "inline_base64",
            "mime_type": mime_type,
            "data_base64": data_base64,
        },
    }
    for source_key, target_key in (
        ("_size_bytes", "size_bytes"),
        ("_width", "width"),
        ("_height", "height"),
    ):
        value = content.get(source_key)
        if value is not None:
            payload[target_key] = value

    return {
        "structured_content": payload,
        "tool_ui": {
            "image": payload,
        },
    }


# Extract an Ollama image payload from the sandbox v2 read envelope, or None when the envelope has
# no inline base64 preview.
def _extract_inline_image_payload(result: Any) -> dict[str, Any] | None:
    if not isinstance(result, dict) or not result.get("ok"):
        return None

    payload = result.get("result")
    if not isinstance(payload, dict):
        return None

    preview = payload.get("preview")
    if not isinstance(preview, dict):
        return None

    data_base64 = preview.get("data_base64")
    if not data_base64:
        return None

    return {
        "_image_b64": data_base64,
        "_mime_type": preview.get("mime_type", payload.get("mime", "image/png")),
        "_path": payload.get("path", ""),
        "_size_bytes": payload.get("size_bytes"),
        "_width": payload.get("width"),
        "_height": payload.get("height"),
    }


# Tool call repair

# Leading provider-side prefixes models sometimes attach to a tool name, such as
# "functions.sandbox__bash" or "tool:bash".
_TOOL_NAME_PREFIX_RE = re.compile(r"^(?:functions?|tools?|tool_call|mcp)[.:/]+", re.IGNORECASE)

# Single-key wrappers models use around the real argument object.
_ARGUMENT_WRAPPER_KEYS = frozenset({
    "arguments", "input", "inputs", "params", "parameters", "args", "tool_input",
    "tool_arguments", "function", "payload", "request",
})

# Per-tool argument alias keys mapped onto the schema property names of the tool id.
_TOOL_ARGUMENT_ALIASES: dict[str, dict[str, str]] = {
    "web_search": {
        "search_query": "query", "query_text": "query", "search_terms": "query", "queries": "query",
        "keywords": "query", "search": "query", "question": "query", "text": "query",
        "label": "description", "purpose": "description", "title": "description",
        "type": "vertical", "mode": "vertical", "depth": "effort", "power": "effort",
    },
    "image_search": {
        "search_query": "query", "queries": "query", "q": "query",
        "label": "description", "purpose": "description",
    },
    "read_page": {
        "urls": "url", "links": "url", "link": "url", "address": "url", "page": "url",
        "query": "find", "search": "find",
    },
    "bash": {
        "cmd": "command", "command_line": "command", "shell": "command", "script": "command",
        "timeout": "timeout_s", "timeout_seconds": "timeout_s", "time_limit": "timeout_s",
        "input": "stdin", "dir": "cwd", "directory": "cwd", "working_directory": "cwd",
        "desc": "description", "label": "description", "purpose": "description", "title": "description",
    },
    "write": {
        "file_path": "path", "file": "path", "target": "path",
        "text": "content", "data": "content", "body": "content", "file_content": "content",
    },
    "edit": {
        "file_path": "path", "file": "path", "target": "path",
        "old": "old_str", "old_text": "old_str", "old_string": "old_str", "find": "old_str",
        "new": "new_str", "new_text": "new_str", "new_string": "new_str", "replacement": "new_str",
        "line_range": "range",
    },
    "view_image": {"file_path": "path", "file": "path"},
    "share_file": {"file_path": "path", "file": "path"},
}

# How long a generation keeps its sandbox blocked after a cold-start failure, so the model cannot
# loop the preparation call every few seconds while Docker or the image is still coming up.
SANDBOX_COLD_SUPPRESS_SECONDS = 600.0

# Blocking tool result the model gets instead of a repeated cold-start attempt.
SANDBOX_COLD_RETRY_MESSAGE = (
    "SANDBOX_UNAVAILABLE: the sandbox failed to start earlier in this response and its preparation "
    "may still be running. Do not call sandbox tools again in this response; continue with other "
    "tools or answer without the sandbox, and tell the user the sandbox is still starting and can be "
    "retried in the next message."
)

# Generation id -> monotonic deadline of the sandbox cold-start suppression, guarded by a lock.
_sandbox_cold_deadlines: dict[str, float] = {}
_sandbox_cold_lock = threading.Lock()


# Return the separator-insensitive lookup key of one tool name or alias segment.
def _tool_name_key(value: Any) -> str:
    text = _TOOL_NAME_PREFIX_RE.sub("", str(value or "").strip())
    text = re.sub(r"[-./ ]+", "_", text.casefold())
    return re.sub(r"_+", "_", text).strip("_")


# Resolve a model-supplied tool name to a canonical alias of the lookup: an exact match wins, then a
# unique normalized match on the full alias, the "<server>__<tool>" form or the bare tool id, then a
# unique close match above the ratio floor. Return an empty string when the name is unknown or
# ambiguous, so a wrong guess never silently runs a different tool.
def resolve_tool_alias(tool_lookup: dict[str, dict[str, Any]] | None, raw_name: str) -> str:
    name = str(raw_name or "").strip()
    lookup = tool_lookup or {}
    if not name:
        return ""
    if name in lookup:
        return name

    target = _tool_name_key(name)
    if not target:
        return ""

    matches: set[str] = set()
    scored: list[tuple[float, str]] = []
    for alias, entry in lookup.items():
        alias_key = _tool_name_key(alias)
        tool_key = _tool_name_key(((entry or {}).get("tool") or {}).get("id"))
        server_key = _tool_name_key(((entry or {}).get("server") or {}).get("id"))
        keys = {alias_key, tool_key}
        if server_key and tool_key:
            keys.add(f"{server_key}__{tool_key}")
        if target in keys:
            matches.add(alias)
        scored.append((SequenceMatcher(None, target, alias_key).ratio(), alias))

    if not matches:
        scored.sort(key=lambda item: (-item[0], item[1]))
        if scored and scored[0][0] >= 0.75 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
            matches.add(scored[0][1])

    return matches.pop() if len(matches) == 1 else ""


# Parse a JSON object out of a string blob the model wrapped around the arguments; return None when
# the text is not an object after a possible markdown fence.
def _parse_arguments_json(text: str) -> dict[str, Any] | None:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9._+-]*[ \t]*\n?", "", stripped)
        stripped = stripped.removesuffix("```").strip()
    if not stripped or stripped[0] != "{":
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


# Fold a camelCase or spaced model key into its snake_case form for comparison.
def _snake_fold(key: str) -> str:
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key or "")).strip()
    normalized = re.sub(r"[ -]+", "_", normalized).casefold()
    return re.sub(r"_+", "_", normalized).strip("_")


# Return the schema property name a model key folds to, only when exactly one property matches.
def _snake_case_property(key: str, properties: dict[str, Any]) -> str:
    folded = _snake_fold(key)
    matches = [name for name in properties if str(name).casefold() == folded]
    return matches[0] if len(matches) == 1 else ""


# Repair model-supplied tool arguments before validation: unwrap a whole argument object that came
# as one JSON string, unwrap single-key wrapper objects, and map alias or case-variant keys onto the
# schema property names of the tool. A canonical key already present always wins over an alias.
def _normalize_tool_arguments(arguments: Any, tool_definition: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments) if isinstance(arguments, dict) else {}
    properties = (tool_definition.get("parameters") or {}).get("properties") or {}

    # {"value": "<json>"} arrives when the backend handed the payload over as raw text.
    if set(args) == {"value"} and isinstance(args["value"], str):
        unwrapped = _parse_arguments_json(args["value"])
        if unwrapped is not None:
            args = unwrapped

    # A lone wrapper key around the real object: unwrap it unless it names a schema property.
    if len(args) == 1:
        only_key = next(iter(args))
        if only_key.casefold() in _ARGUMENT_WRAPPER_KEYS and only_key not in properties:
            inner = args[only_key]
            if isinstance(inner, str):
                inner = _parse_arguments_json(inner)
            if isinstance(inner, dict):
                args = dict(inner)

    # Alias renames apply only when the schema confirms the canonical property exists, so tools
    # without a parameter schema keep the model's keys untouched.
    aliases = _TOOL_ARGUMENT_ALIASES.get(str(tool_definition.get("id") or "")) or {}
    for key in list(args):
        canonical = aliases.get(key.casefold()) or aliases.get(_snake_fold(key)) or ""
        if not canonical and key not in properties:
            canonical = _snake_case_property(key, properties)
        if not canonical or canonical == key or canonical in args or canonical not in properties:
            continue
        args[canonical] = args.pop(key)
    return args


# Return True when this generation must not retry sandbox tools after a cold-start failure.
def _sandbox_cold_blocked(generation_id: str) -> bool:
    if not generation_id:
        return False
    now = time.monotonic()
    with _sandbox_cold_lock:
        deadline = _sandbox_cold_deadlines.get(generation_id)
        if deadline is None:
            return False
        if deadline <= now:
            _sandbox_cold_deadlines.pop(generation_id, None)
            return False
        return True


# Remember a sandbox cold-start failure for this generation, pruning expired entries first.
def _remember_sandbox_cold_failure(generation_id: str) -> None:
    if not generation_id:
        return
    now = time.monotonic()
    with _sandbox_cold_lock:
        for stale in [key for key, deadline in _sandbox_cold_deadlines.items() if deadline <= now]:
            _sandbox_cold_deadlines.pop(stale, None)
        _sandbox_cold_deadlines[generation_id] = now + SANDBOX_COLD_SUPPRESS_SECONDS


# Return True when a sandbox result reports a container cold-start failure worth suppressing retries for.
def _is_sandbox_cold_failure(result: Any) -> bool:
    return "SANDBOX_UNAVAILABLE:" in str(result or "")


# Build the short schema contract appended after a tool raised on the argument shape, in the style
# of a rejected widget call. Return an empty string when the tool exposes no usable schema.
def _schema_hint_for_failure(tool_definition: dict[str, Any], arguments: dict[str, Any]) -> str:
    parameters = tool_definition.get("parameters") if isinstance(tool_definition, dict) else None
    if not isinstance(parameters, dict):
        return ""
    required = [str(name) for name in parameters.get("required") or [] if str(name or "").strip()]
    properties = sorted(str(name) for name in (parameters.get("properties") or {}))
    if not required and not properties:
        return ""
    received = ", ".join(sorted(str(key) for key in arguments)) or "none"
    parts = [f"Received keys: {received}."]
    if required:
        parts.append(f"Required keys: {', '.join(required)}.")
    if properties:
        parts.append(f"Schema keys: {', '.join(properties[:12])}.")
    parts.append("Correct the argument shape against the supplied schema before retrying.")
    return " " + " ".join(parts)


# Return the rejection copy for a call whose arguments never formed a usable object, mirroring the
# actionable widget rejection. Return None when the call has arguments or the tool requires nothing.
def _invalid_arguments_rejection(
    alias: str, tool_definition: dict[str, Any], raw_arguments: dict[str, Any]
) -> dict[str, Any] | None:
    required = [
        str(name)
        for name in (tool_definition.get("parameters") or {}).get("required") or []
        if str(name or "").strip()
    ]
    if raw_arguments or not required:
        return None
    message = (
        f"INVALID_TOOL_ARGUMENTS: {alias} received no usable arguments. "
        f"Send one flat JSON object that fills the required keys: {', '.join(required)}. "
        "Use only the parameter names from the supplied schema; never wrap them under input, params "
        "or arguments and never pass JSON-encoded text as a string."
    )
    return {
        "model_context": message,
        "ui": {
            "kind": str(tool_definition.get("id") or "tool"),
            "status": "rejected",
        },
    }


# Return True when a failed sandbox call looks like a cold start that outlived the worker budget:
# a killed or silent worker, not a user cancellation, with no serving container to answer the next
# attempt. A confirmed running container means the failure was an ordinary execution error.
def _sandbox_worker_lost_before_start(exc: Exception, cancellation: ActiveToolExecution | None) -> bool:
    if cancellation is not None and cancellation.cancelled.is_set():
        return False
    text = str(exc)
    if not any(fragment in text for fragment in ("Tool worker timed out", "no heartbeat", "Tool worker stopped")):
        return False
    return not sandbox_lifecycle.container_is_serving()


# Tool call preparation

# Run the optional argument-only preflight before a tool event is published. Return a copy of the
# call with the arguments to execute, the raw model arguments, an optional tool UI state and, when
# the call is rejected before execution, a preflight_error_result that replaces the tool run.
def prepare_tool_call(
    tool_lookup: dict[str, dict[str, Any]], tool_call: dict[str, Any]
) -> dict[str, Any]:
    prepared_call = dict(tool_call or {})
    model_arguments = prepared_call.get("arguments") if isinstance(prepared_call.get("arguments"), dict) else {}

    # Recover the canonical alias when the model misnamed the tool; unknown names pass through
    # unchanged so the call fails later with the full available-tool listing.
    raw_name = str(prepared_call.get("name") or "")
    alias = resolve_tool_alias(tool_lookup, raw_name)
    if alias and alias != raw_name:
        prepared_call["name"] = alias
        prepared_call["raw_name"] = raw_name
    lookup_entry = tool_lookup.get(alias or raw_name)
    if not isinstance(lookup_entry, dict):
        prepared_call["arguments"] = model_arguments
        prepared_call["raw_arguments"] = model_arguments
        return prepared_call

    # Repair the argument object (wrapper unwraps and alias keys) before any validation reads it.
    raw_arguments = _normalize_tool_arguments(model_arguments, lookup_entry.get("tool") or {})
    prepared_call["raw_arguments"] = raw_arguments
    tool_definition = lookup_entry.get("tool") if isinstance(lookup_entry.get("tool"), dict) else {}
    server_definition = lookup_entry.get("server") if isinstance(lookup_entry.get("server"), dict) else {}
    instant_mode = bool(tool_definition.get("instant_mode"))
    required_search_batch_size = int(tool_definition.get("instant_search_batch_size", 0) or 0)

    # Instant web search with a forced batch size: reject calls with a different number of queries.
    if instant_mode and tool_definition.get("id") == "web_search" and required_search_batch_size:
        raw_queries = raw_arguments.get("query")
        query_count = len(raw_queries) if isinstance(raw_queries, list) else 0
        if query_count != required_search_batch_size:
            description = str(raw_arguments.get("description") or "").strip()
            message = (
                "INVALID_INSTANT_SEARCH_BATCH: this slash-command search requires exactly "
                f"{required_search_batch_size} query strings in one web_search call."
            )
            prepared_call["arguments"] = {}
            prepared_call["tool_ui"] = {
                "kind": "web_search",
                "status": "rejected",
                "instant_mode": True,
                "description": description,
                "query_count": query_count,
                "error": {"code": "INVALID_INSTANT_SEARCH_BATCH"},
                "rejected_arguments": copy.deepcopy(model_arguments),
            }
            prepared_call["preflight_error_result"] = {
                "sources": [],
                "model_context": message,
                "ui": dict(prepared_call["tool_ui"]),
            }
            return prepared_call

    # Instant read_page: accept one to three URLs and normalize them, or reject the call.
    if instant_mode and tool_definition.get("id") == "read_page":
        raw_urls = raw_arguments.get("url")
        urls = raw_urls if isinstance(raw_urls, list) else [raw_urls]
        urls = [str(url or "").strip() for url in urls if str(url or "").strip()]
        prepared_call["tool_ui"] = {
            "kind": "read_page",
            "status": "pending",
            "instant_mode": True,
        }
        if not urls or len(urls) > INSTANT_SEARCH_BATCH_LIMIT:
            message = (
                "INVALID_READ_PAGE_BATCH: instant mode requires one to three exact URLs "
                "in a single read_page call."
            )
            prepared_call["arguments"] = {}
            prepared_call["tool_ui"] = {
                "kind": "read_page",
                "status": "rejected",
                "instant_mode": True,
                "rejected_arguments": copy.deepcopy(model_arguments),
            }
            prepared_call["preflight_error_result"] = {
                "sources": [],
                "model_context": message,
                "ui": dict(prepared_call["tool_ui"]),
            }
            return prepared_call
        prepared_call["arguments"] = {"url": urls[0] if len(urls) == 1 else urls}
        return prepared_call

    # Tools without a preparer keep the model's arguments; a call that carried no object at all
    # while the schema requires fields is rejected upfront in the actionable widget style.
    if not tool_definition.get("prepares_arguments"):
        rejection = _invalid_arguments_rejection(
            str(tool_definition.get("alias") or prepared_call.get("name") or ""),
            tool_definition,
            raw_arguments,
        )
        if rejection is not None:
            prepared_call["arguments"] = {}
            prepared_call["tool_ui"] = dict(rejection["ui"])
            prepared_call["tool_ui"]["rejected_arguments"] = copy.deepcopy(model_arguments)
            prepared_call["preflight_error_result"] = {
                "model_context": rejection["model_context"],
                "ui": dict(prepared_call["tool_ui"]),
            }
            return prepared_call
        prepared_call["arguments"] = raw_arguments
        return prepared_call

    # Run the tool's preparer, in its worker or in-process; a failure becomes an error result.
    try:
        worker_arguments = dict(raw_arguments)
        if instant_mode and tool_definition.get("id") == "web_search":
            worker_arguments["_instant_mode"] = True
        if server_definition.get("external"):
            result = _run_worker(
                Path(server_definition["server_file"]),
                "prepare",
                {"tool_id": tool_definition.get("id"), "arguments": worker_arguments},
                persistent=not bool(server_definition.get("fresh_process_per_call")),
            )
        else:
            preparers = server_definition.get("tool_preparers")
            preparer = preparers.get(tool_definition.get("id")) if isinstance(preparers, dict) else None
            if not callable(preparer):
                raise RuntimeError("tool argument preparer is not registered")
            result = _execute_callable(preparer, worker_arguments)
        if not isinstance(result, dict):
            raise RuntimeError("tool preparer returned a non-object response")
    except Exception as exc:  # noqa: BLE001
        message = f"Tool preparation failed: {type(exc).__name__}: {exc}"
        result = {
            "ok": False,
            "arguments": {},
            "tool_ui": {"kind": str(tool_definition.get("id") or "tool"), "status": "error"},
            "error_result": {
                "sources": [],
                "model_context": message,
                "ui": {"kind": str(tool_definition.get("id") or "tool"), "status": "error"},
            },
        }

    # Apply the preparer's arguments and tool UI state, flagging instant and collapsed parallel calls.
    prepared_call["arguments"] = result.get("arguments") if isinstance(result.get("arguments"), dict) else {}
    parallel_batch_size = int(prepared_call.get("parallel_batch_size", 0) or 0)
    if isinstance(result.get("tool_ui"), dict):
        prepared_call["tool_ui"] = copy.deepcopy(result["tool_ui"])
        if instant_mode:
            prepared_call["tool_ui"]["instant_mode"] = True
        if parallel_batch_size > 1:
            prepared_call["tool_ui"]["collapsed_parallel_calls"] = parallel_batch_size

    # A rejected preparation becomes the call's preflight error result, so the tool never runs.
    if not bool(result.get("ok", True)):
        if isinstance(prepared_call.get("tool_ui"), dict):
            prepared_call["tool_ui"]["rejected_arguments"] = copy.deepcopy(model_arguments)
        error_result = copy.deepcopy(result.get("error_result") or "Tool preparation failed.")
        if parallel_batch_size > 1 and isinstance(error_result, dict):
            existing_context = str(error_result.get("model_context") or "").strip()
            prefix = (
                f"PARALLEL_SEARCH_BATCH_REJECTED: {parallel_batch_size} parallel web_search calls "
                "were collapsed into one atomic batch before execution. "
            )
            error_result["model_context"] = prefix + existing_context
            if isinstance(error_result.get("ui"), dict):
                error_result["ui"]["collapsed_parallel_calls"] = parallel_batch_size
        if instant_mode and isinstance(error_result, dict) and isinstance(error_result.get("ui"), dict):
            error_result["ui"]["instant_mode"] = True
        prepared_call["preflight_error_result"] = error_result
    return prepared_call


# Parallel call coalescing

# Return the tool id (not the public alias) of a tool call, or an empty string when unknown.
def _tool_definition_id(
    tool_lookup: dict[str, dict[str, Any]], tool_call: dict[str, Any]
) -> str:
    lookup_entry = tool_lookup.get(str((tool_call or {}).get("name") or ""))
    if not isinstance(lookup_entry, dict):
        return ""
    tool_definition = lookup_entry.get("tool")
    if not isinstance(tool_definition, dict):
        return ""
    return str(tool_definition.get("id") or "").strip()


# Return the normalized search effort of a call, defaulting to medium.
def _normalized_batch_effort(arguments: dict[str, Any]) -> str:
    return str(arguments.get("effort") or "medium").strip().lower()


# Return a boolean argument, accepting common truthy strings such as "true" or "yes".
def _normalized_batch_bool(arguments: dict[str, Any], key: str) -> bool:
    value = arguments.get(key, False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


# Argument names that mark the advanced web search shape, one per search vertical.
_ADVANCED_SEARCH_VERTICAL_KEYS = ("web", "academic", "shopping", "onion")


# Classify the argument shape of a web_search call: "advanced" when it names a vertical key,
# "legacy" when it only has a query, or an empty string when it is neither.
def _web_search_call_mode(arguments: dict[str, Any]) -> str:
    if any(key in arguments for key in _ADVANCED_SEARCH_VERTICAL_KEYS):
        return "advanced"
    if "query" in arguments:
        return "legacy"
    return ""


# Return a copy of the call that is rejected before execution: it has no arguments and carries a
# preflight error result explaining why the parallel calls cannot be batched.
def _rejected_parallel_search_call(
    tool_call: dict[str, Any], *, message: str, call_count: int
) -> dict[str, Any]:
    rejected = dict(tool_call)
    rejected["arguments"] = {}
    rejected["tool_ui"] = {
        "kind": "web_search",
        "status": "rejected",
        "result_count": 0,
        "query_count": call_count,
        "collapsed_parallel_calls": call_count,
        "error": {"code": "INCOMPATIBLE_PARALLEL_SEARCH_BATCH"},
        "rejected_arguments": copy.deepcopy(
            tool_call.get("arguments") if isinstance(tool_call.get("arguments"), dict) else {}
        ),
    }
    rejected["preflight_error_result"] = {
        "error": {"code": "INCOMPATIBLE_PARALLEL_SEARCH_BATCH"},
        "sources": [],
        "model_context": f"INCOMPATIBLE_PARALLEL_SEARCH_BATCH: {message}",
        "ui": dict(rejected["tool_ui"]),
    }
    return rejected


# Merge several parallel web_search calls of one alias into one atomic batch call, built on the
# first call; the others are recorded as absorbed. The calls must share the same argument shape
# and effort (and, per shape, operators, vertical or routing flags), otherwise the batch is rejected.
def _merge_parallel_web_search_calls(tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
    first = dict(tool_calls[0])
    first["absorbed_tool_calls"] = [dict(call) for call in tool_calls[1:]]
    first["parallel_batch_size"] = len(tool_calls)

    # Reject mixed advanced and legacy shapes, or calls with different efforts.
    raw_arguments = [
        dict(call.get("arguments") or {})
        if isinstance(call.get("arguments"), dict)
        else {}
        for call in tool_calls
    ]
    modes = {_web_search_call_mode(arguments) for arguments in raw_arguments}
    if len(modes) != 1 or not modes or "" in modes:
        first["raw_arguments"] = raw_arguments
        return _rejected_parallel_search_call(
            first,
            message="parallel web_search calls must all use the same advanced or legacy argument shape",
            call_count=len(tool_calls),
        )

    efforts = {_normalized_batch_effort(arguments) for arguments in raw_arguments}
    if len(efforts) != 1:
        first["raw_arguments"] = raw_arguments
        return _rejected_parallel_search_call(
            first,
            message="parallel web_search calls must use the same effort before they can be batched",
            call_count=len(tool_calls),
        )

    # Instant-style legacy calls (query plus description) must share operators; their descriptions
    # are joined into one label.
    mode = next(iter(modes))
    merged_arguments = copy.deepcopy(raw_arguments[0])
    instant_shape = mode == "legacy" and all(
        "description" in arguments and "query" in arguments
        for arguments in raw_arguments
    )
    if instant_shape:
        operator_values = [
            _canonical_tool_arguments(arguments.get("operators") or {})
            for arguments in raw_arguments
        ]
        if any(value != operator_values[0] for value in operator_values[1:]):
            first["raw_arguments"] = raw_arguments
            return _rejected_parallel_search_call(
                first,
                message="parallel instant searches must use the same operators",
                call_count=len(tool_calls),
            )
        descriptions: list[str] = []
        for arguments in raw_arguments:
            description = str(arguments.get("description") or "").strip()
            if description and description not in descriptions:
                descriptions.append(description)
        merged_arguments["description"] = " · ".join(descriptions)[:80]

    # Advanced shape: concatenate the values of each vertical across the calls.
    if mode == "advanced":
        for vertical in _ADVANCED_SEARCH_VERTICAL_KEYS:
            merged_values: list[Any] = []
            for arguments in raw_arguments:
                if vertical not in arguments:
                    continue
                value = arguments.get(vertical)
                if isinstance(value, list):
                    merged_values.extend(copy.deepcopy(value))
                else:
                    merged_values.append(copy.deepcopy(value))
            if not merged_values:
                merged_arguments.pop(vertical, None)
            elif len(merged_values) == 1:
                merged_arguments[vertical] = merged_values[0]
            else:
                merged_arguments[vertical] = merged_values
    else:
        # Legacy shape: all calls must target the same vertical and routing flags, and their
        # queries are concatenated into one list.
        verticals = {arguments.get("vertical", "web") for arguments in raw_arguments
                     if isinstance(arguments.get("vertical", "web"), str)}
        if len(verticals) != 1 or any(
            not isinstance(arguments.get("vertical", "web"), str) for arguments in raw_arguments
        ):
            return _rejected_parallel_search_call(
                first,
                message="parallel searches must use the same vertical; call different verticals separately",
                call_count=len(tool_calls),
            )
        routing_keys = ("shopping", "academic", "onion")
        for key in routing_keys:
            values = {_normalized_batch_bool(arguments, key) for arguments in raw_arguments}
            if len(values) != 1:
                first["raw_arguments"] = raw_arguments
                return _rejected_parallel_search_call(
                    first,
                    message=f"parallel legacy web_search calls must use the same {key} routing value",
                    call_count=len(tool_calls),
                )
        merged_queries: list[Any] = []
        for arguments in raw_arguments:
            value = arguments.get("query")
            if isinstance(value, list):
                merged_queries.extend(copy.deepcopy(value))
            else:
                merged_queries.append(copy.deepcopy(value))
        merged_arguments["query"] = merged_queries

    first["arguments"] = merged_arguments
    return first


# Merge parallel web_search calls that share an alias into one call placed where the first of them
# stood; calls of other tools and single web_search calls keep their order.
def _coalesce_parallel_web_search_calls(
    tool_lookup: dict[str, dict[str, Any]], tool_calls: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    # Group the web_search calls by alias.
    groups: dict[str, list[dict[str, Any]]] = {}
    for tool_call in tool_calls:
        if _tool_definition_id(tool_lookup, tool_call) != "web_search":
            continue
        alias = str(tool_call.get("name") or "")
        groups.setdefault(alias, []).append(tool_call)

    # Emit each multi-call group once, at the position of its first call.
    emitted_aliases: set[str] = set()
    output: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        alias = str(tool_call.get("name") or "")
        group = groups.get(alias, [])
        if len(group) < 2:
            output.append(tool_call)
            continue
        if alias in emitted_aliases:
            continue
        emitted_aliases.add(alias)
        output.append(_merge_parallel_web_search_calls(group))
    return output


# Return whether the tool behind a call runs in instant mode.
def _tool_definition_is_instant(
    tool_lookup: dict[str, dict[str, Any]], tool_call: dict[str, Any]
) -> bool:
    lookup_entry = tool_lookup.get(str((tool_call or {}).get("name") or "")) or {}
    tool_definition = lookup_entry.get("tool") if isinstance(lookup_entry, dict) else {}
    return bool(isinstance(tool_definition, dict) and tool_definition.get("instant_mode"))


# Merge parallel instant read_page calls that share an alias into one call whose url argument is
# the combined list, placed where the first of them stood.
def _coalesce_parallel_instant_read_page_calls(
    tool_lookup: dict[str, dict[str, Any]], tool_calls: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    # Group the instant read_page calls by alias.
    groups: dict[str, list[dict[str, Any]]] = {}
    for tool_call in tool_calls:
        if (
            _tool_definition_id(tool_lookup, tool_call) == "read_page"
            and _tool_definition_is_instant(tool_lookup, tool_call)
        ):
            groups.setdefault(str(tool_call.get("name") or ""), []).append(tool_call)

    # Emit each multi-call group once, with the URLs of all its calls.
    emitted_aliases: set[str] = set()
    output: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        alias = str(tool_call.get("name") or "")
        group = groups.get(alias, [])
        if len(group) < 2:
            output.append(tool_call)
            continue
        if alias in emitted_aliases:
            continue
        emitted_aliases.add(alias)
        merged = dict(group[0])
        merged["absorbed_tool_calls"] = [dict(call) for call in group[1:]]
        merged["parallel_batch_size"] = len(group)
        urls: list[Any] = []
        for call in group:
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            value = arguments.get("url")
            urls.extend(value if isinstance(value, list) else [value])
        merged["arguments"] = {"url": urls}
        output.append(merged)
    return output


# Coalesce the parallel calls of one assistant turn, then run the preflight of each call. Calls that
# were already rejected during coalescing are not prepared again.
def prepare_tool_calls(
    tool_lookup: dict[str, dict[str, Any]], tool_calls: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    coalesced = _coalesce_parallel_web_search_calls(tool_lookup, list(tool_calls or []))
    coalesced = _coalesce_parallel_instant_read_page_calls(tool_lookup, coalesced)
    return [
        tool_call
        if tool_call.get("preflight_error_result") is not None
        else prepare_tool_call(tool_lookup, tool_call)
        for tool_call in coalesced
    ]


# Tool events

# Build the shared canonical tool event used by every model adapter.
def build_tool_event(
    tool_lookup: dict[str, dict[str, Any]], tool_call: dict[str, Any]
) -> dict[str, Any]:
    alias = str(tool_call.get("name") or "")
    lookup_entry = tool_lookup.get(alias, {})
    server_definition = lookup_entry.get("server", {})
    tool_definition = lookup_entry.get("tool", {})

    # Identify the call by server, tool and alias; unknown aliases fall back to the alias itself.
    event = {
        "alias": alias,
        "server_id": server_definition.get("id") or "",
        "server_name": server_definition.get("name") or server_definition.get("id") or "",
        "tool_id": tool_definition.get("id") or alias,
        "tool_name": tool_definition.get("name") or alias,
        "arguments": tool_call.get("arguments") or {},
    }

    # Carry the tool UI state from the prepared call, or start a pending one for instant tools.
    if tool_definition.get("instant_mode"):
        event["instant_mode"] = True
    if isinstance(tool_call.get("tool_ui"), dict):
        event["tool_ui"] = tool_call["tool_ui"]
    elif tool_definition.get("instant_mode"):
        event["tool_ui"] = {
            "kind": str(tool_definition.get("id") or "tool"),
            "status": "pending",
            "instant_mode": True,
        }
    return event


# Replace the provider tool arguments in a transcript message with the prepared (canonical)
# arguments before the transcript is persisted or published. Each transcript call is matched to a
# prepared call by id, or by the call name (the model's original name for a repaired call) when
# either side has no id; unmatched calls are dropped.
def canonicalize_transcript_tool_calls(
    transcript_message: dict[str, Any], tool_calls: list[dict[str, Any]]
) -> dict[str, Any]:
    message = copy.deepcopy(transcript_message or {})
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return message

    remaining = list(tool_calls or [])
    canonical_calls: list[dict[str, Any]] = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict):
            continue
        function_payload = raw_call.get("function")
        if not isinstance(function_payload, dict):
            continue

        # Find (and consume) the first prepared call that matches this transcript call.
        name = str(function_payload.get("name") or "")
        raw_id = str(raw_call.get("id") or "")
        match_index = next(
            (
                index
                for index, prepared in enumerate(remaining)
                if (
                    (
                        bool(raw_id)
                        and bool(str(prepared.get("id") or ""))
                        and str(prepared.get("id") or "") == raw_id
                    )
                    or (
                        (not raw_id or not str(prepared.get("id") or ""))
                        and bool(name)
                        and name in {str(prepared.get("name") or ""), str(prepared.get("raw_name") or "")}
                    )
                )
            ),
            None,
        )
        if match_index is None:
            continue

        # Write the canonical arguments back in the same form (JSON string or object) as the original.
        prepared = remaining.pop(match_index)
        canonical = prepared.get("arguments")
        canonical = canonical if isinstance(canonical, dict) else {}
        if isinstance(function_payload.get("arguments"), str):
            function_payload["arguments"] = json.dumps(
                canonical,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        else:
            function_payload["arguments"] = canonical
        canonical_calls.append(raw_call)
    message["tool_calls"] = canonical_calls

    # Keep only the Google function-call parts that still have a prepared call, matched by name.
    google_parts = message.get("google_parts")
    if isinstance(google_parts, list):
        remaining_names = [
            {str(call.get("name") or ""), str(call.get("raw_name") or "")}
            for call in tool_calls or []
        ]
        filtered_parts: list[Any] = []
        for raw_part in google_parts:
            if not isinstance(raw_part, dict) or not isinstance(raw_part.get("function_call"), dict):
                filtered_parts.append(raw_part)
                continue
            function_name = str(raw_part["function_call"].get("name") or "")
            name_index = next(
                (
                    index
                    for index, names in enumerate(remaining_names)
                    if function_name and function_name in names
                ),
                None,
            )
            if name_index is None:
                # No prepared call remains for this function call, so its part is dropped.
                continue
            remaining_names.pop(name_index)

            # Keep the provider-native signed function-call part byte-for-byte apart
            # from the surrounding deepcopy. Gemini may reject altered signed parts.
            filtered_parts.append(raw_part)
        message["google_parts"] = filtered_parts
    return message


# Tool execution

# Initialize widget ownership for direct adapter calls while preserving a resumed turn's state.
def with_widget_turn(context: dict[str, Any], tool_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if isinstance(context.get("widget_turn"), WidgetTurn):
        return context
    if any(tool_server_id_for_alias(tool_lookup, alias) == WIDGET_SERVER_ID for alias in tool_lookup):
        return {**context, "widget_turn": WidgetTurn()}
    return context


# Execute a local tool and serialize its result for Ollama. Return a str for normal results, or a
# dict with _image_b64 and _mime_type keys when the tool returns an image payload (or a dict with
# _tool_result_content for structured results). Errors never raise; they come back as text.
# User MCP servers go through their client, external servers through their worker (a stopped
# persistent worker is retried once in one-shot mode), and in-process servers through their handler.
def call_ollama_tool(
    tool_lookup: dict[str, dict[str, Any]],
    alias: str,
    arguments: dict[str, Any] | None,
    context: dict[str, Any] | None = None,
    event_callback=None,
    cancellation: ActiveToolExecution | None = None,
) -> str | dict:
    lookup_entry = tool_lookup.get(alias)
    if not lookup_entry:
        # Direct callers bypass the preflight repair, so retry the alias resolution here once.
        resolved_alias = resolve_tool_alias(tool_lookup, alias)
        if resolved_alias:
            alias = resolved_alias
            lookup_entry = tool_lookup.get(alias)
    if not lookup_entry:
        available = ", ".join(sorted(tool_lookup, key=str.casefold)) or "none"
        return (
            f"Unknown tool: {alias}. Call one of the available tools by its exact name: "
            f"{available[:800]}"
        )

    server_definition = lookup_entry["server"]
    tool_definition = lookup_entry["tool"]
    call_arguments = arguments if isinstance(arguments, dict) else {}
    call_context = dict(context or {})
    if server_definition["id"] != WIDGET_SERVER_ID:
        call_context.pop("widget_turn", None)

    # Fill the standard context expected by local tool handlers.
    call_context.setdefault("server_id", server_definition["id"])
    call_context.setdefault("server_name", server_definition["name"])
    call_context.setdefault("tool_id", tool_definition["id"])
    call_context.setdefault("tool_name", tool_definition["name"])
    call_context.setdefault("tool_alias", tool_definition["alias"])
    if not server_definition.get("user_mcp"):
        call_context.setdefault("server_file", str(server_definition["server_file"]))
    call_context.setdefault(
        "tools_dir",
        str(server_definition.get("source_tools_dir") or TOOLS_DIR),
    )
    call_context.setdefault(
        "module_dir",
        str(server_definition.get("source_module_dir") or MODULE_ROOT),
    )
    started_at = time.perf_counter()

    # Announce the call in the debug console output.
    if _is_debug_logging_enabled():
        _print_runtime_event(
            "Tool starting: "
            f"server={server_definition['id']}, "
            f"tool={tool_definition['id']}, "
            f"alias={tool_definition['alias']}, "
            f"context={_summarize_tool_context(call_context)}, "
            f"args={_preview_jsonish(call_arguments, limit=180)}"
        )

    # Keep the shared container in use across worker retries. Deep Research owns its temporary container.
    tracks_sandbox = (
        server_definition.get("server_file") == sandbox_lifecycle.SANDBOX_SERVER
        and not isinstance(call_context.get("temporal_sandbox"), dict)
    )

    # A sandbox that already failed its cold start in this generation stays blocked, so the model
    # cannot keep re-triggering the Docker and image preparation while it may still be running.
    generation_id = str(call_context.get("generation_id") or "")
    if tracks_sandbox and _sandbox_cold_blocked(generation_id):
        return SANDBOX_COLD_RETRY_MESSAGE

    if tracks_sandbox:
        sandbox_lifecycle.idle_timer.begin()
    try:
        # The sandbox needs the current skills synced in before it runs anything.
        if server_definition["id"] == "sandbox":
            skills_config.sync_skills_to_sandbox()

        # User MCP server: call the tool through its client; cancellation closes the client entry.
        if server_definition.get("user_mcp"):
            entry = server_definition["user_mcp_entry"]
            mcp_tool_name = str(tool_definition.get("mcp_tool_name") or tool_definition["id"] or "").strip()
            if not mcp_tool_name:
                return "Tool execution failed: missing MCP tool name"
            if cancellation is not None:
                cancellation.set_cancel_callback(lambda: user_mcp_client.cancel_entry(entry))
            try:
                result = user_mcp_client.call_user_mcp_tool(entry, mcp_tool_name, call_arguments)
            finally:
                if cancellation is not None:
                    cancellation.clear_cancel_callback()
            if _is_debug_logging_enabled():
                _print_runtime_event(
                    "Tool completed: "
                    f"server={server_definition['id']}, "
                    f"tool={tool_definition['id']}, "
                    f"status=ok, "
                    f"took={time.perf_counter() - started_at:.2f}s, "
                    f"result={_summarize_tool_result(result)}"
                )
            return result

        # External server: run the call in its isolated worker, streaming worker events to the
        # callback through a local socket channel when one is provided.
        if server_definition.get("external"):
            worker_context = json.loads(json.dumps(call_context, ensure_ascii=False, default=str))
            event_channel = ToolEventSocketChannel(event_callback) if callable(event_callback) else None
            if event_channel is not None:
                worker_context["_event_channel"] = event_channel.config
            worker_payload = {
                "tool_id": tool_definition["id"],
                "arguments": call_arguments,
                "context": worker_context,
            }
            server_file = Path(server_definition["server_file"])
            try:
                try:
                    result = _run_worker(
                        server_file,
                        "call",
                        worker_payload,
                        persistent=not bool(server_definition.get("fresh_process_per_call")),
                        cancellation=cancellation,
                    )
                except RuntimeError as worker_exc:
                    # Only a stopped worker that was not cancelled is retried, once and one-shot.
                    if (
                        "Tool worker stopped" not in str(worker_exc)
                        or (cancellation is not None and cancellation.cancelled.is_set())
                    ):
                        raise
                    logger.warning(
                        "Persistent tool worker stopped for %s; retrying call in one-shot mode.",
                        server_file,
                    )
                    result = _run_worker(
                        server_file,
                        "call",
                        worker_payload,
                        persistent=False,
                        cancellation=cancellation,
                    )
            finally:
                if event_channel is not None:
                    event_channel.close()
        else:
            # In-process server: expose the cancel event to the handler and find it by id or alias.
            if cancellation is not None:
                call_context["cancel_event"] = cancellation.cancelled
            handler = server_definition["tool_handlers"].get(tool_definition["id"])
            if handler is None:
                handler = server_definition["tool_handlers"].get(tool_definition["alias"])

            # Prefer a dedicated handler when present, then fall back to the
            # generic dispatcher exported by the server module.
            if handler is not None:
                signature = inspect.signature(handler)
                if len(signature.parameters) <= 1:
                    result = _execute_callable(handler, call_arguments, cancellation=cancellation)
                else:
                    result = _execute_callable(
                        handler,
                        call_arguments,
                        call_context,
                        cancellation=cancellation,
                    )
            elif server_definition["server_callable"] is not None:
                result = _dispatch_server_callable(
                    server_definition["server_callable"],
                    tool_definition["id"],
                    call_arguments,
                    call_context,
                    cancellation=cancellation,
                )
            else:
                return f"Tool execution failed: no handler registered for {tool_definition['id']}"

        # A container cold-start failure blocks further sandbox attempts for the rest of this generation.
        if tracks_sandbox and _is_sandbox_cold_failure(result):
            _remember_sandbox_cold_failure(generation_id)

        # Instant mode results are flagged in their UI state; the original result is not mutated.
        if tool_definition.get("instant_mode") and isinstance(result, dict):
            result = copy.deepcopy(result)
            result_ui = result.get("ui") if isinstance(result.get("ui"), dict) else {}
            result_ui["instant_mode"] = True
            result["ui"] = result_ui

        # Register successful image search references for widgets in this reply.
        widget_turn = (context or {}).get("widget_turn")
        if (isinstance(widget_turn, WidgetTurn) and server_definition["id"] == "web_search"
                and tool_definition["id"] == "image_search" and isinstance(result, dict)):
            image_ui = result.get("ui")
            if isinstance(image_ui, dict) and image_ui.get("kind") == "image_search":
                widget_turn.remember_images(image_ui)

        # Image payloads stay structured so multimodal adapters can feed them
        # back to the model without flattening them into plain text.
        image_payload = _extract_inline_image_payload(result)
        if image_payload is not None:
            if _is_debug_logging_enabled():
                _print_runtime_event(
                    "Tool completed: "
                    f"server={server_definition['id']}, "
                    f"tool={tool_definition['id']}, "
                    f"status=ok, "
                    f"took={time.perf_counter() - started_at:.2f}s, "
                    f"result={_summarize_tool_result(image_payload)}"
                )
            return image_payload

        # Log completion, then return structured results together with their metadata, or plain text.
        if _is_debug_logging_enabled():
            _print_runtime_event(
                "Tool completed: "
                f"server={server_definition['id']}, "
                f"tool={tool_definition['id']}, "
                f"status=ok, "
                f"took={time.perf_counter() - started_at:.2f}s, "
                f"result={_summarize_tool_result(result)}"
            )
        structured_result = _extract_structured_tool_result(_coerce_tool_result_object(result))
        if structured_result is not None:
            return {
                "_tool_result_content": _serialize_tool_result(result),
                "_tool_result_structured": structured_result,
            }
        return _serialize_tool_result(result)
    except Exception as exc:
        # Report the failure to the model as text instead of raising into the tool loop.
        logger.exception("Tool execution failed for %s.%s", server_definition["id"], tool_definition["id"])
        _print_runtime_event(
            "Tool failed: "
            f"server={server_definition['id']}, "
            f"tool={tool_definition['id']}, "
            f"status=error, "
            f"took={time.perf_counter() - started_at:.2f}s, "
            f"error={exc}"
        )
        # A worker killed while the sandbox was still coming up blocks further attempts for this
        # generation, so the model cannot restart an image download by retrying every round.
        if tracks_sandbox and _sandbox_worker_lost_before_start(exc, cancellation):
            _remember_sandbox_cold_failure(generation_id)

        # Argument-shaped failures get the schema contract appended so the model fixes the exact keys.
        hint = ""
        if isinstance(exc, (KeyError, TypeError, ValueError)):
            hint = _schema_hint_for_failure(tool_definition, call_arguments)
        return f"Tool execution failed: {exc}{hint}"
    finally:
        if tracks_sandbox:
            sandbox_lifecycle.idle_timer.end()


# Limits of one streamed progress batch: flush after this many seconds, events or serialized bytes,
# whichever comes first.
TOOL_EVENT_BATCH_INTERVAL_SECONDS = 3.0
TOOL_EVENT_BATCH_MAX_EVENTS = 64
TOOL_EVENT_BATCH_MAX_BYTES = 64 * 1024


# Generator that yields realtime activity events (batched tool_progress dictionaries) and returns
# the final tool result. Tool execution runs on a background thread so adapters can immediately
# forward side-channel events while the normal worker response is pending. An error raised by the
# tool is re-raised on the generator thread unless the execution was cancelled.
def stream_ollama_tool(
    tool_lookup: dict[str, dict[str, Any]],
    alias: str,
    arguments: dict[str, Any] | None,
    context: dict[str, Any] | None = None,
):
    # Prepare the shared state and register the execution so a stop request can cancel it. A Deep
    # Research session id (deep-research: prefix) additionally lets that session be stopped alone.
    updates: Queue[dict[str, Any]] = Queue()
    finished = threading.Event()
    outcome: dict[str, Any] = {}
    lookup_entry = tool_lookup.get(alias) or {}
    server_definition = lookup_entry.get("server") or {}
    tool_definition = lookup_entry.get("tool") or {}
    call_context = dict(context or {})
    call_arguments = arguments if isinstance(arguments, dict) else {}
    research_session_id = str(call_arguments.get("session_id") or "").strip()
    if not research_session_id.startswith("deep-research:"):
        research_session_id = ""
    execution = ActiveToolExecution(
        str(call_context.get("generation_id") or ""),
        research_session_id=research_session_id,
    )
    _register_active_tool(execution)

    # Run the tool on a background thread, storing its result or error for the generator.
    def execute() -> None:
        try:
            outcome["result"] = call_ollama_tool(
                tool_lookup,
                alias,
                arguments,
                context=call_context,
                event_callback=updates.put,
                cancellation=execution,
            )
            if execution.cancelled.is_set():
                outcome["result"] = TOOL_EXECUTION_CANCELLED
        except BaseException as exc:  # noqa: BLE001 - re-raised on generator thread
            if execution.cancelled.is_set():
                outcome["result"] = TOOL_EXECUTION_CANCELLED
            else:
                outcome["error"] = exc
        finally:
            _unregister_active_tool(execution)
            finished.set()

    thread = threading.Thread(
        target=execute,
        name=f"aslm-tool-stream-{alias}",
        daemon=True,
    )
    thread.start()

    # For Deep Research, watch for the durable stop command and cancel the blocking tool call.
    if research_session_id:
        # Bridge the durable UI stop command to the blocking tool call: poll the research state until
        # the tool finishes, and on a stop request cancel the execution and mark the session cancelled.
        def watch_research_stop() -> None:
            try:
                from Tools.deep_research import control as deep_research_control
            except Exception as exc:  # pragma: no cover - project import guard
                logger.warning("Could not start Deep Research stop monitor: %s", exc)
                return
            while not finished.wait(0.25):
                try:
                    if deep_research_control.latest_cancel_requested(research_session_id):
                        execution.cancel()
                        cancelled_at = time.time()
                        deep_research_control.update_state(
                            research_session_id,
                            status="cancelled",
                            phase="cancelled",
                            latest_action="Research stopped by user",
                            can_approve=False,
                            can_edit=False,
                            can_stop=False,
                            cancelled_at=cancelled_at,
                            completed_at=cancelled_at,
                        )
                        return
                except Exception as exc:  # noqa: BLE001 - transient state reads are retried
                    logger.debug("Deep Research stop monitor could not read state: %s", exc)

        threading.Thread(
            target=watch_research_stop,
            name=f"aslm-research-stop-{research_session_id.rsplit(':', 1)[-1][:8]}",
            daemon=True,
        ).start()

    # Pending events of the current batch, their serialized size and when the batch started.
    batch: list[dict[str, Any]] = []
    batch_bytes = 0
    batch_started_at: float | None = None

    # Wrap a list of side-channel events into one tool_progress payload for the adapters.
    def progress_batch(events: list[dict[str, Any]]) -> dict[str, Any]:
        first_sequence = events[0].get("sequence") if events else None
        last_sequence = events[-1].get("sequence") if events else None
        return {
            "tool_progress": {
                "alias": alias,
                "server_id": server_definition.get("id"),
                "tool_id": tool_definition.get("id"),
                "event": {
                    "type": "event_batch",
                    "count": len(events),
                    "first_sequence": first_sequence,
                    "last_sequence": last_sequence,
                    "events": events,
                },
            }
        }

    # Collect events until the tool finishes and everything is flushed. The wait is short, and never
    # longer than the time left before the batch interval expires.
    while not finished.is_set() or not updates.empty() or batch:
        now = time.monotonic()
        timeout = 0.05
        if batch_started_at is not None:
            timeout = min(
                timeout,
                max(0.0, TOOL_EVENT_BATCH_INTERVAL_SECONDS - (now - batch_started_at)),
            )
        try:
            event = updates.get(timeout=timeout)
        except Empty:
            event = None

        # Add the event to the batch, flushing the current batch first when it would exceed the size cap.
        if event is not None:
            event_bytes = len(
                json.dumps(event, ensure_ascii=False, default=str).encode("utf-8")
            )
            if batch and batch_bytes + event_bytes > TOOL_EVENT_BATCH_MAX_BYTES:
                yield progress_batch(batch)
                batch = []
                batch_bytes = 0
                batch_started_at = None
            if not batch:
                batch_started_at = time.monotonic()
            batch.append(event)
            batch_bytes += event_bytes

        # Flush when the batch is full, too large, old enough, or the tool finished with nothing queued.
        now = time.monotonic()
        should_flush = bool(batch) and (
            len(batch) >= TOOL_EVENT_BATCH_MAX_EVENTS
            or batch_bytes >= TOOL_EVENT_BATCH_MAX_BYTES
            or (
                batch_started_at is not None
                and now - batch_started_at >= TOOL_EVENT_BATCH_INTERVAL_SECONDS
            )
            or (finished.is_set() and updates.empty())
        )
        if should_flush:
            yield progress_batch(batch)
            batch = []
            batch_bytes = 0
            batch_started_at = None

    # Surface the tool's error, or return its result as the generator's return value.
    thread.join(timeout=1)
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("result")
