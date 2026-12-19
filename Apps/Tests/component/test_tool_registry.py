# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import pytest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch
from API import mcp as tool_registry
from Apps.Tests.support import ToolRegistryTestCase


pytestmark = [pytest.mark.component]


# Cover discovery and execution of local MCP-style server modules written into a temporary tools folder.
class LocalServerRegistryTests(ToolRegistryTestCase):
    # Verify that a valid server module is listed once with its id, tool count and tool ids.
    def test_list_servers_discovers_valid_server_modules(self):
        # Arrange: a server module that declares two tools.
        self.write_server(
            "time_suite",
            """
            MCP_SERVER = {
                "id": "time_suite",
                "name": "Time Suite",
                "description": "Time helpers",
            }

            TOOLS = [
                {
                    "id": "time_now",
                    "name": "Current Time",
                    "description": "Return the current time.",
                    "parameters": {"type": "object", "properties": {}},
                },
                {
                    "id": "timezone_name",
                    "name": "Timezone Name",
                    "description": "Return the active timezone name.",
                    "parameters": {"type": "object", "properties": {}},
                },
            ]

            def call_tool(tool_id, arguments, context=None):
                return {"tool_id": tool_id}
            """,
        )

        # Act and assert: the listing reports exactly this server.
        payload = tool_registry.list_servers()
        self.assertEqual(len(payload), 1)
        self.assertEqual(payload[0]["id"], "time_suite")
        self.assertEqual(payload[0]["tool_count"], 2)
        self.assertEqual(payload[0]["tools"][0]["id"], "time_now")

    # Verify that a server whose supports() hook rejects an engine is hidden from the listing for that
    # engine and shown for the engine it accepts.
    def test_supports_filter_hides_servers_for_unsupported_engines(self):
        self.write_server(
            "ollama_only",
            """
            MCP_SERVER = {"id": "ollama_only", "name": "Ollama Only"}
            TOOLS = [{"id": "echo", "name": "Echo", "parameters": {"type": "object", "properties": {}}}]

            def supports(engine=None, model_name=None):
                return engine == "ollama-service"

            def call_tool(tool_id, arguments, context=None):
                return "ok"
            """,
        )

        self.assertEqual(tool_registry.list_servers(engine="openai"), [])
        self.assertEqual(tool_registry.list_servers(engine="ollama-service")[0]["id"], "ollama_only")

    # Verify that one OpenAI-style tool entry is built per server tool, named "<server>__<tool>", and
    # that the lookup maps each alias to its tool definition.
    def test_build_ollama_tools_registers_multiple_tools(self):
        self.write_server(
            "multi",
            """
            MCP_SERVER = {"id": "multi", "name": "Multi"}
            TOOLS = [
                {"id": "alpha", "name": "Alpha", "parameters": {"type": "object", "properties": {}}},
                {"id": "beta", "name": "Beta", "parameters": {"type": "object", "properties": {}}},
            ]

            def call_tool(tool_id, arguments, context=None):
                return {"tool_id": tool_id}
            """,
        )

        tools, lookup = tool_registry.build_ollama_tools("multi", engine="ollama-service", model_name="llama3")
        aliases = [tool["function"]["name"] for tool in tools]

        self.assertEqual(len(tools), 2)
        self.assertIn("multi__alpha", aliases)
        self.assertIn("multi__beta", aliases)
        self.assertIn("multi__alpha", lookup)
        self.assertEqual(lookup["multi__alpha"]["tool"]["id"], "alpha")

    # Verify that calling a tool alias passes the caller context (plus the server name) to the tool
    # and returns the tool result serialized as JSON text.
    def test_call_ollama_tool_serializes_results_and_passes_context(self):
        # Arrange: a server whose tool echoes the argument and the context values.
        self.write_server(
            "context_suite",
            """
            MCP_SERVER = {"id": "context_suite", "name": "Context Suite"}
            TOOLS = [{
                "id": "context_echo",
                "name": "Context Echo",
                "parameters": {"type": "object", "properties": {"value": {"type": "string"}}},
            }]

            def call_tool(tool_id, arguments, context=None):
                return {
                    "tool_id": tool_id,
                    "value": arguments.get("value"),
                    "chat_id": context.get("chat_id"),
                    "server_name": context.get("server_name"),
                }
            """,
        )

        tools, lookup = tool_registry.build_ollama_tools("context_suite", engine="ollama-service", model_name="llama3")
        self.assertEqual(len(tools), 1)

        # Act: call the tool through its alias with a chat id in the context.
        payload = tool_registry.call_ollama_tool(
            lookup,
            "context_suite__context_echo",
            {"value": "hello"},
            context={"chat_id": "chat-1"},
        )

        # Assert: the serialized result carries the tool id, argument and both context values.
        self.assertIn('"tool_id": "context_echo"', payload)
        self.assertIn('"value": "hello"', payload)
        self.assertIn('"chat_id": "chat-1"', payload)
        self.assertIn('"server_name": "Context Suite"', payload)

    # Verify that a server module without a call_tool entry point or tool handlers is skipped and the
    # listing stays empty instead of failing.
    def test_invalid_server_modules_are_skipped(self):
        self.write_server(
            "invalid",
            """
            MCP_SERVER = {"id": "invalid", "name": "Invalid"}
            TOOLS = [{"id": "echo", "name": "Echo", "parameters": {"type": "object", "properties": {}}}]
            """,
        )

        self.assertEqual(tool_registry.list_servers(), [])

    # Verify that a server exposing a TOOL_HANDLERS mapping, without a generic call_tool dispatcher,
    # can be called and that the handler receives the arguments and the tool alias in its context.
    def test_tool_handlers_are_supported_without_generic_dispatcher(self):
        # Arrange: a server that registers one handler function for its tool.
        self.write_server(
            "handler_suite",
            """
            MCP_SERVER = {"id": "handler_suite", "name": "Handler Suite"}
            TOOLS = [{"id": "echo", "name": "Echo", "parameters": {"type": "object", "properties": {}}}]

            def echo(arguments, context=None):
                return {
                    "value": arguments.get("value"),
                    "alias": context.get("tool_alias"),
                }

            TOOL_HANDLERS = {"echo": echo}
            """,
        )

        # Act: call the handler through its alias.
        _tools, lookup = tool_registry.build_ollama_tools("handler_suite")
        payload = tool_registry.call_ollama_tool(
            lookup,
            "handler_suite__echo",
            {"value": "hello"},
        )

        self.assertIn('"value": "hello"', payload)
        self.assertIn('"alias": "handler_suite__echo"', payload)

    # Verify that an async tool handler is awaited by the synchronous registry call and its result is
    # returned.
    def test_async_tool_handlers_are_supported(self):
        self.write_server(
            "async_suite",
            """
            MCP_SERVER = {"id": "async_suite", "name": "Async Suite"}
            TOOLS = [{"id": "echo", "name": "Echo", "parameters": {"type": "object", "properties": {}}}]

            async def echo(arguments, context=None):
                return {"value": arguments.get("value")}

            TOOL_HANDLERS = {"echo": echo}
            """,
        )

        _tools, lookup = tool_registry.build_ollama_tools("async_suite")
        payload = tool_registry.call_ollama_tool(
            lookup,
            "async_suite__echo",
            {"value": "async"},
        )

        self.assertIn('"value": "async"', payload)

    # Verify that concurrent requests share discovery and compatibility checks for the same worker.
    def test_concurrent_catalog_requests_share_worker_checks(self):
        self.write_server("suite", "")
        start = Barrier(4, timeout=5)
        describe_started = Event()
        release_describe = Event()

        # Keep discovery in flight long enough for the other requests to join it.
        def run_worker(server_file, operation, payload):
            if operation == "describe":
                describe_started.set()
                if not release_describe.wait(5):
                    raise AssertionError("Description was not released")
                return {"id": "suite", "tools": [{"id": "echo", "name": "Echo", "description": ""}]}
            return True

        # Begin the catalog requests at the same time.
        def request_catalog():
            start.wait()
            return tool_registry.list_server_catalog("ollama-service", "model", module_dir=self.tools_dir)

        with (
            patch.object(tool_registry, "_get_worker_python", return_value=Path(sys.executable)),
            patch.object(tool_registry, "_run_worker", side_effect=run_worker) as worker,
            ThreadPoolExecutor(max_workers=4) as executor,
        ):
            requests = [executor.submit(request_catalog) for _ in range(4)]
            try:
                self.assertTrue(describe_started.wait(5))
            finally:
                release_describe.set()
            for request in requests:
                servers, incomplete = request.result(timeout=5)
                self.assertEqual([server["id"] for server in servers], ["suite"])
                self.assertFalse(incomplete)

        self.assertEqual([call.args[1] for call in worker.call_args_list], ["describe", "supports"])

    # Verify that a recovered worker returns to its original position without restarting healthy workers.
    def test_catalog_retries_only_failed_workers(self):
        self.write_server("healthy", "")
        self.write_server("first", "")
        elapsed = 0.0

        # Time out the slow worker during its first description and first compatibility check.
        def run_worker(server_file, operation, payload):
            server_id = server_file.parent.name
            retry = tool_registry.DISCOVERY_RETRY_SECONDS
            if server_id == "first" and (elapsed == 0 or operation == "supports" and elapsed == retry):
                raise subprocess.TimeoutExpired(operation, 15)
            if operation == "describe":
                return {"id": server_id, "tools": [{"id": "echo", "name": "Echo", "description": ""}]}
            return True

        # Read the catalog in an isolated module scope.
        def catalog():
            servers, incomplete = tool_registry.list_server_catalog(
                "ollama-service", "model", module_dir=self.tools_dir,
            )
            return [server["id"] for server in servers], incomplete

        with (
            patch.object(tool_registry, "_get_worker_python", return_value=Path(sys.executable)),
            patch.object(tool_registry, "_run_worker", side_effect=run_worker) as worker,
            patch.object(tool_registry.time, "monotonic", side_effect=lambda: elapsed),
        ):
            self.assertEqual(catalog(), (["healthy"], True))
            self.assertEqual(catalog(), (["healthy"], True))
            self.assertEqual(worker.call_count, 3)

            elapsed += tool_registry.DISCOVERY_RETRY_SECONDS
            self.assertEqual(catalog(), (["healthy"], True))
            self.assertEqual(catalog(), (["healthy"], True))
            self.assertEqual(worker.call_count, 5)

            elapsed += tool_registry.DISCOVERY_RETRY_SECONDS
            self.assertEqual(catalog(), (["first", "healthy"], False))
            self.assertEqual(worker.call_count, 6)

    # Verify that a persistent worker session skips heartbeat lines and returns the first line that
    # carries the final response envelope.
    def test_external_worker_session_skips_heartbeat_lines(self):
        session = tool_registry.ExternalWorkerSession(Path("dummy-server.py"), Path(sys.executable))
        session.process = type(
            "FakeProcess",
            (),
            {"stdout": io.StringIO('{"event": "heartbeat"}\n{"ok": true, "result": "done"}\n')},
        )()

        self.assertEqual(session._read_response_line(timeout_s=1), '{"ok": true, "result": "done"}\n')

    # Verify that a persistent worker that stays silent past the idle timeout makes the request fail
    # with a "Tool worker stopped" error instead of blocking until the tool finishes.
    def test_external_worker_session_times_out_silent_worker(self):
        # Arrange: a server whose tool sleeps far longer than the request timeout.
        server_file = self.tools_dir / "slow_suite" / "mcp-server.py"
        server_file.parent.mkdir(parents=True, exist_ok=True)
        server_file.write_text(
            textwrap.dedent(
                """
                import time

                MCP_SERVER = {"id": "slow_suite", "name": "Slow Suite"}
                TOOLS = [{"id": "slow", "name": "Slow", "parameters": {"type": "object", "properties": {}}}]

                def call_tool(tool_id, arguments, context=None):
                    time.sleep(10)
                    return "late"
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        session = tool_registry.ExternalWorkerSession(server_file, Path(sys.executable))

        # Act and assert: the call fails once the shortened idle timeout expires, and the session is
        # always closed afterwards.
        try:
            with (
                patch.object(tool_registry, "WORKER_RESPONSE_IDLE_TIMEOUT_SECONDS", 0.2),
                self.assertRaisesRegex(RuntimeError, "Tool worker stopped"),
            ):
                session.request("call", {"tool_id": "slow", "arguments": {}}, timeout_s=0.3)
        finally:
            session.close()

    # Verify that calling an alias missing from the lookup returns, instead of raising, an
    # "Unknown tool: <alias>" text that lists the exact names the model may call.
    def test_call_ollama_tool_returns_error_for_unknown_alias(self):
        payload = tool_registry.call_ollama_tool({}, "missing__tool", {})

        self.assertTrue(payload.startswith("Unknown tool: missing__tool"))
        self.assertIn("Call one of the available tools by its exact name: none", payload)

        lookup = {
            "sandbox__bash": {"server": {"id": "sandbox"}, "tool": {"id": "bash", "alias": "sandbox__bash"}}
        }
        listed = tool_registry.call_ollama_tool(lookup, "bash_run", {})
        self.assertIn("sandbox__bash", listed)
