# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json

import httpx
import ollama
import pytest

from API import ollama as ollama_api
from Apps.Tests.fakes.ollama_server import ollama_server  # noqa: F401 - registers the fixture
from Services import ollama_inventory
from Settings import settings as project_settings
from Tools.generative_ui import SERVER_ID as WIDGET_SERVER_ID, TOOL_NAME as WIDGET_TOOL_NAME, WIDGET_REJECTED


pytestmark = [pytest.mark.integration]


# Provide the fake Ollama server with the Ollama service enabled in the isolated settings and
# pointed at the fake server's port.
@pytest.fixture
def ollama_endpoint(ollama_server, isolated_settings):
    from Settings import settings as project_settings

    project_settings.save_settings(
        {"ollama-service": True, "ollama-service_port": ollama_server.port},
        sync_tool_configs=False,
    )
    return ollama_server


# Read the visible content from one adapter chunk stream.
def _chunk_text(chunks) -> str:
    parts = []
    for chunk in chunks:
        message = chunk.get("message", {}) if isinstance(chunk, dict) else getattr(chunk, "message", None)
        content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
        parts.append(str(content or ""))
    return "".join(parts)


# Read one field from the final stream chunk.
def _chunk_value(chunks, key):
    value = chunks[-1]
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


# Model discovery

# Verify that model discovery returns the models listed in the /api/tags payload.
def test_get_models_reads_tag_payload(ollama_endpoint):
    ollama_endpoint.tags_payload = {
        "models": [
            {"name": "llama3:latest", "model": "llama3:latest", "size": 4_000_000_000, "details": {"parameter_size": "8B"}},
            {"name": "qwen3:8b", "model": "qwen3:8b", "size": 5_000_000_000, "details": {"parameter_size": "8B"}},
        ]
    }

    models = ollama_api.get_models()

    # The SDK returns Model records keyed by the "model" field.
    assert [getattr(model, "model", "") for model in models] == ["llama3:latest", "qwen3:8b"]


# Verify that model discovery returns an empty list when the Ollama server is no longer reachable.
def test_get_models_survives_server_outage(ollama_server, isolated_settings):
    from Settings import settings as project_settings

    project_settings.save_settings(
        {"ollama-service_port": ollama_server.port},
        sync_tool_configs=False,
    )
    ollama_server.stop()

    assert ollama_api.get_models() == []


# Verify that chat reuses a warmed catalog and requests fresh data on a directory change or forced refresh.
def test_get_models_shares_inventory_scoped_to_models_directory(ollama_endpoint):
    ollama_endpoint.tags_payload = {"models": [{"model": "first"}]}
    assert ollama_inventory.read_model_entries(refresh=True) == [{"model": "first"}]

    ollama_endpoint.tags_payload = {"models": []}
    assert [entry.model for entry in ollama_api.get_models()] == ["first"]
    assert ollama_api.get_models(raise_on_error=True, refresh=True) == []

    ollama_endpoint.tags_payload = {"models": [{"model": "second"}]}
    assert ollama_api.get_models() == []
    project_settings.save_settings({
        "ollama-service": True, "ollama-service_port": ollama_endpoint.port, "ollama-service_models": "other-models",
    }, sync_tool_configs=False)
    assert [entry.model for entry in ollama_api.get_models(raise_on_error=True)] == ["second"]


# Streaming generation

# Verify that plain generation streams the NDJSON chunks through the SDK and ends with the final done
# chunk carrying the eval count.
def test_generate_streams_content_chunks(ollama_endpoint):
    ollama_endpoint.enqueue_text("Hello ", "from fake Ollama")

    chunks = list(ollama_api.generate("fake-model", [{"role": "user", "content": "hi"}], stream=True))

    assert _chunk_text(chunks) == "Hello from fake Ollama"
    assert _chunk_value(chunks, "done") is True
    assert _chunk_value(chunks, "eval_count") == 22


# Verify that the model, messages, runtime options and thinking flag reach the chat request payload.
def test_generate_forwards_options_and_messages(ollama_endpoint):
    ollama_endpoint.enqueue_text("ok")

    list(
        ollama_api.generate(
            "fake-model",
            [{"role": "user", "content": "hi"}],
            stream=True,
            options={"num_ctx": 8192, "num_predict": 128},
            think=True,
            think_param_name="think",
        )
    )

    request = ollama_endpoint.chat_requests[0]
    assert request["model"] == "fake-model"
    assert request["messages"] == [{"role": "user", "content": "hi"}]
    assert request["options"]["num_ctx"] == 8192
    assert request["options"]["num_predict"] == 128
    assert request["think"] is True


# Verify that an HTTP 500 answer from the engine raises an exception for the caller.
def test_generate_error_response_raises(ollama_endpoint):
    ollama_endpoint.chat_status = 500

    with pytest.raises(Exception):
        list(ollama_api.generate("fake-model", [{"role": "user", "content": "hi"}], stream=True))


# Verify that an optional widget rejected during decoding, cut short, or returned with invalid
# arguments leaves a plain-text answer instead of an aborted generation or repeated tool loop.
@pytest.mark.parametrize("failure", ["sdk", "runtime", "length", "validation"])
def test_generate_continues_after_widget_failure(monkeypatch, isolated_settings, failure):
    requests = []
    empty_message = {"role": "assistant", "content": ""}
    invalid_call = {"function": {"name": WIDGET_TOOL_NAME, "arguments": {}}}
    rounds = {
        "sdk": [[{"message": {**empty_message, "tool_calls": [
            {"function": {"name": WIDGET_TOOL_NAME, "arguments": "unfinished"}},
        ]}, "done": False}]],
        "runtime": [[{"message": {**empty_message, "content": "The setup.\n\n"}, "done": False},
                     {"error": "error parsing tool call: incomplete arguments"}]],
        "length": [[{"message": {**empty_message, "thinking": "Planning the figure."}, "done": True,
                     "done_reason": "length"}]],
        "validation": [[{"message": {**empty_message, "tool_calls": [invalid_call]}, "done": True}]] * 2,
    }[failure]
    rounds.append([{"message": {"role": "assistant", "content": "Here is the result."}, "done": True}])

    # Return one canned NDJSON stream per SDK call and retain its outgoing request for assertions.
    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, text="\n".join(json.dumps(chunk) for chunk in rounds[len(requests) - 1]))

    client = ollama.Client(host="http://ollama.test", transport=httpx.MockTransport(respond))
    monkeypatch.setattr(ollama_api, "get_client", lambda: client)
    chunks = list(ollama_api.generate(
        "fake-model", [{"role": "user", "content": "Show the result."}],
        stream=True, tool_server_ids=[WIDGET_SERVER_ID],
    ))

    expected_prefix = "The setup.\n\n" if failure == "runtime" else ""
    assert _chunk_text(chunks) == expected_prefix + "Here is the result."
    assert requests[0]["tools"][0]["function"]["name"] == WIDGET_TOOL_NAME
    assert not requests[-1].get("tools")
    if expected_prefix:
        assert requests[-1]["messages"][-2]["content"] == expected_prefix
    if failure == "validation":
        results = [chunk["tool_result"]["content"] for chunk in chunks if "tool_result" in chunk]
        assert len(results) == 2 and all(result.startswith(WIDGET_REJECTED) for result in results)


# Verify that unsupported runtime options (vocab_only, numa) are dropped from the request options.
def test_generate_drops_unsupported_options_with_warning(ollama_endpoint, caplog):
    ollama_endpoint.enqueue_text("ok")

    list(
        ollama_api.generate(
            "fake-model",
            [{"role": "user", "content": "hi"}],
            stream=True,
            options={"num_ctx": 8192, "vocab_only": 1, "numa": True},
        )
    )

    request = ollama_endpoint.chat_requests[0]
    assert "vocab_only" not in request["options"]
    assert "numa" not in request["options"]


# Model metadata

# Verify that /api/show preserves runner and cloud fields alongside the model details.
def test_get_model_settings_uses_show_endpoint(ollama_endpoint):
    ollama_endpoint.show_payload["remote_host"] = "https://ollama.com"
    ollama_endpoint.show_payload["details"]["runner"] = "mlx"
    payload = ollama_api.get_model_settings("fake-model")

    assert payload["details"]["parameter_size"] == "8B"
    assert payload["details"]["runner"] == "mlx"
    assert payload["remote_host"] == "https://ollama.com"
    assert payload["license"] == "MIT"
    assert ollama_endpoint.show_payload["_request"]["model"] == "fake-model"
