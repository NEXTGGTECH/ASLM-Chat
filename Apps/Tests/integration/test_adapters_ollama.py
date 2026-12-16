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
from Tools.generative_ui.server import (
    CUSTOM_TOOL_NAME,
    EDIT_TOOL_NAME,
    SERVER_ID as WIDGET_SERVER_ID,
    TOOL_NAME as WIDGET_TOOL_NAME,
    WIDGET_CALL_QUOTA,
    WIDGET_REJECTED,
    latest_widget_entries,
)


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


# Verify that widget failures leave a plain-text answer and validation errors keep tools available.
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
    assert bool(requests[-1].get("tools")) == (failure == "validation")
    if expected_prefix:
        assert requests[-1]["messages"][-2]["content"] == expected_prefix
    if failure == "validation":
        results = [chunk["tool_result"]["content"] for chunk in chunks if "tool_result" in chunk]
        assert len(results) == 2 and all(result.startswith(WIDGET_REJECTED) for result in results)


# Verify that multiple invalid calls leave five successful creations available across both tools.
def test_generate_shares_widget_quota_between_tools(monkeypatch, isolated_settings):
    rejected = 6
    calls = [WIDGET_TOOL_NAME] * rejected + [WIDGET_TOOL_NAME, CUSTOM_TOOL_NAME] * 3
    structured = {"controls": [{"id": "units", "type": "number", "label": "Amount", "min": 0, "max": 100, "value": 10}],
                  "blocks": [{"type": "grid", "cards": [{"title": "Basic", "value": "10"}]},
                             {"type": "metrics", "items": [{"label": "Total", "expression": "units * 2"}]}]}
    custom = {"html": "<canvas></canvas>", "javascript": "document.querySelector('canvas').width = 320;",
              "sizing": "canvas", "width": 640, "height": 360}
    requests = []

    # Emit one distinct tool call per round, followed by ordinary answer text.
    def respond(request):
        index = len(requests)
        requests.append(json.loads(request.content))
        message = {"role": "assistant", "content": ""}
        if index < len(calls):
            name = calls[index]
            if index < rejected:
                arguments = {"title": "Invalid", "summary": "The result", "blocks": [{"type": "media"}]}
            else:
                arguments = {"title": f"Widget {index}", "summary": "The result", **(
                    structured if name == WIDGET_TOOL_NAME else custom
                )}
            message["tool_calls"] = [{"function": {"name": name, "arguments": arguments}}]
        else:
            message["content"] = "Done."
        return httpx.Response(200, text=json.dumps({"message": message, "done": True}))

    client = ollama.Client(host="http://ollama.test", transport=httpx.MockTransport(respond))
    monkeypatch.setattr(ollama_api, "get_client", lambda: client)
    output = list(ollama_api.generate(
        "fake-model", [{"role": "user", "content": "Show the widgets."}],
        stream=True, tool_server_ids=[WIDGET_SERVER_ID],
    ))

    results = [chunk["tool_result"] for chunk in output if "tool_result" in chunk]
    widgets = [result["structured_content"]["widget"] for result in results if result.get("structured_content")]
    assert all("blocks[0] (media): cards is required" in result["content"] for result in results[:rejected])
    assert len(widgets) == WIDGET_CALL_QUOTA
    assert widgets[0]["blocks"][0]["cards"][0]["title"] == "Basic"
    assert widgets[0]["blocks"][1]["items"][0]["expression"] == ["*", "units", 2]
    assert widgets[1]["custom"]["javascript"] == custom["javascript"]
    assert "until the next user message" in results[-1]["content"]
    assert _chunk_text(output) == "Done."


# Verify that editing the returned ID updates blocks in place and leaves the creation quota separate.
def test_generate_applies_widget_revisions(monkeypatch, isolated_settings):
    requests = []
    first = {
        "title": "Workshop", "summary": "Equipment", "controls": {"name": {"type": "text", "label": "Name"}},
        "blocks": [
            {"type": "media", "items": [{"title": "Bench"}, {"title": "Shelf"}]},
            {"type": "comparison", "before": {"title": "Before"}, "after": {"title": "After"}},
            {"type": "metrics", "items": [{"label": "Greeting", "expression": '\"Hello \" + name'}]},
        ],
    }
    calls = [WIDGET_TOOL_NAME, EDIT_TOOL_NAME] + [EDIT_TOOL_NAME] * (WIDGET_CALL_QUOTA + 1) + [WIDGET_TOOL_NAME]

    # Read the first widget's actual ID from the tool result and send subsequent patches to that ID.
    def respond(request):
        index = len(requests)
        payload = json.loads(request.content)
        requests.append(payload)
        message = {"role": "assistant", "content": ""}
        if index < len(calls):
            if index == 0:
                arguments = first
            elif index == len(calls) - 1:
                arguments = {"title": "Second widget", "summary": "Still available",
                             "blocks": [{"type": "grid", "cards": [{"title": "One more"}]}]}
            else:
                first_result = next(entry["content"] for entry in payload["messages"]
                                    if entry["role"] == "tool" and "Widget displayed: Workshop" in entry["content"])
                widget_id = first_result.split("(ID ", 1)[1].split(")", 1)[0]
                arguments = {"widget_id": widget_id, "block_edits": [
                    {"op": "update", "index": 9 if index == 1 else 0, "block": {"title": f"Updated {index}"}},
                ]}
            message["tool_calls"] = [{"function": {"name": calls[index], "arguments": arguments}}]
        else:
            message["content"] = "Done."
        return httpx.Response(200, text=json.dumps({"message": message, "done": True}))

    client = ollama.Client(host="http://ollama.test", transport=httpx.MockTransport(respond))
    monkeypatch.setattr(ollama_api, "get_client", lambda: client)
    output = list(ollama_api.generate(
        "fake-model", [{"role": "user", "content": "Create a widget and edit it."}],
        stream=True, tool_server_ids=[WIDGET_SERVER_ID],
    ))

    results = [chunk["tool_result"] for chunk in output if "tool_result" in chunk]
    snapshot_entries = [result for result in results if result.get("structured_content")]
    revisions = [result["structured_content"]["widget"] for result in snapshot_entries]
    assert len(revisions) == WIDGET_CALL_QUOTA + 2
    assert [widget["revision"] for widget in revisions[:-1]] == list(range(1, WIDGET_CALL_QUOTA + 2))
    assert len({widget["id"] for widget in revisions[:-1]}) == 1
    assert revisions[0]["blocks"][0]["cards"][1]["title"] == "Shelf"
    assert revisions[-2]["blocks"][0]["title"] == f"Updated {WIDGET_CALL_QUOTA + 1}"
    assert revisions[-2]["blocks"][1]["after"][0]["title"] == "After"
    assert revisions[-2]["controls"][0]["type"] == "text"
    assert "No quota was used" in results[1]["content"]
    assert "Widget edit quota exceeded" in results[-2]["content"]
    assert latest_widget_entries(snapshot_entries) == snapshot_entries[-2:]
    assert _chunk_text(output) == "Done."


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
