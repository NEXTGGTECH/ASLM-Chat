# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
from threading import Event
from unittest.mock import patch
from uuid import uuid4

import pytest
from django.urls import reverse

from Apps.Data.models import Chat, ChatGeneration
from Apps.Tests.fakes.ollama_server import ollama_server  # noqa: F401 - registers the fixture


pytestmark = [pytest.mark.e2e]


# Provide the shared fixture stack: the fake Ollama server wired into real (isolated) settings.
# Yield the fake server.
@pytest.fixture
def chat_backend(ollama_server, isolated_settings, db):
    from Settings import settings as project_settings

    project_settings.save_settings(
        {"ollama-service": True, "ollama-service_port": ollama_server.port},
        sync_tool_configs=False,
    )

    # Only the process-manager boundary is faked; generation flows through
    # the real llm_api dispatch into API.ollama and the fake HTTP server.
    with (
        patch("Apps.API.views.llm_api.prepare_runtime"),
        patch("API.ollama.prepare_runtime"),
        patch("Apps.UI.views.llm_api.generate_chat_title", return_value=""),
    ):
        yield ollama_server


# Post one chat request as JSON to the chat API through the Django test client.
def _post_chat(payload: dict):
    from django.test import Client

    client = Client()
    return client.post(
        reverse("chat_api"),
        data=json.dumps(payload),
        content_type="application/json",
    )


# Full chat cycle

# Verify that a new chat streams the engine answer and persists the user and assistant messages.
def test_chat_api_full_flow_persists_streamed_answer(chat_backend):
    # Arrange: the fake engine answers with two text chunks.
    chat_backend.enqueue_text("Hello ", "from fake Ollama")

    # Act: send the first message of a new chat.
    response = _post_chat({"message": "Hi there", "model": "fake-model", "engine": "ollama-service"})

    # Assert: the streamed body carries both chunks.
    assert response.status_code == 200
    body = b"".join(response.streaming_content).decode("utf-8")
    assert "Hello " in body
    assert "from fake Ollama" in body

    # Assert: the chat holds the user message and the full assistant answer.
    chat_id = response.headers.get("X-Chat-ID")
    assert chat_id
    chat = Chat.objects.get(id=chat_id)
    messages = list(chat.messages.order_by("created_at", "id"))
    assert [message.role for message in messages] == ["user", "assistant"]
    assert messages[0].content == "Hi there"
    assert "Hello " in messages[1].content and "from fake Ollama" in messages[1].content

    # The request reached the fake engine with the model and preset options.
    request = chat_backend.chat_requests[-1]
    assert request["model"] == "fake-model"
    assert request["messages"][-1]["content"] == "Hi there"


# Verify that a second message sent with the chat id appends to the existing chat and persists the
# second assistant answer.
def test_chat_api_second_turn_appends_to_existing_chat(chat_backend):
    chat_backend.enqueue_text("First answer")
    first = _post_chat({"message": "One", "model": "fake-model", "engine": "ollama-service"})
    chat_id = first.headers.get("X-Chat-ID")

    chat_backend.enqueue_text("Second answer")
    second = _post_chat({"chat_id": chat_id, "message": "Two", "model": "fake-model", "engine": "ollama-service"})

    assert second.status_code == 200
    assert second.headers.get("X-Chat-ID") == chat_id

    # The stream must be consumed for the final assistant message to persist.
    body = b"".join(second.streaming_content).decode("utf-8")
    assert "Second answer" in body

    chat = Chat.objects.get(id=chat_id)
    contents = list(chat.messages.order_by("created_at", "id").values_list("role", "content"))
    assert len(contents) == 4
    assert contents[3][0] == "assistant"
    assert "Second answer" in contents[3][1]


# Request validation

# Verify that a disabled engine is rejected with a 400 before any chat or message is created.
def test_chat_api_rejects_disabled_engine(chat_backend, isolated_settings):
    from Settings import settings as project_settings

    project_settings.save_settings({"ollama-service": False}, sync_tool_configs=False)

    response = _post_chat({"message": "Hi", "model": "fake-model", "engine": "ollama-service"})

    assert response.status_code == 400
    assert "not enabled" in response.json()["error"]
    assert Chat.objects.count() == 0


# Verify that a request without a model is rejected with a 400 before any chat is created.
def test_chat_api_rejects_missing_model(chat_backend):
    response = _post_chat({"message": "Hi", "engine": "ollama-service"})

    assert response.status_code == 400
    assert Chat.objects.count() == 0


# Verify that the draft defaults follow accepted submissions across clients and ignore checkbox edits and replays.
def test_new_chat_uses_last_accepted_tool_selection(db, isolated_settings):
    from django.test import Client

    from Settings import settings

    settings.save_settings({"ollama-service": True}, sync_tool_configs=False)
    chat_api = reverse("chat_api")
    client = Client()
    assert client.get(chat_api).json() == {"last_used_tool_server_ids": []}

    turn = {
        "request_id": str(uuid4()), "message": "First", "engine": "ollama-service", "model": "probe",
        "active_tool_server_ids": ["web_search", "user_mcp", "web_search"],
    }
    accepted = _post_chat(turn)
    assert accepted.status_code == 202
    chat_id = accepted.json()["chat_id"]
    chat_url = reverse("load_chat_api", args=[chat_id])
    expected = {"last_used_tool_server_ids": ["web_search", "user_mcp"]}
    assert client.get(reverse("main")).context["chat_composer_preferences"] == expected

    other_chat = Chat.objects.create(title="Another chat")
    other_url = reverse("load_chat_api", args=[other_chat.pk])
    updated = client.patch(other_url, {"active_tool_server_ids": ["sandbox"]}, content_type="application/json")
    assert updated.status_code == 200
    assert client.get(other_url).json()["active_tool_server_ids"] == ["sandbox"]
    assert client.get(chat_api).json() == expected

    rejected = client.post(
        reverse("regenerate_chat_api", args=[chat_id]),
        {**turn, "request_id": str(uuid4()), "active_tool_server_ids": ["sandbox"]},
        content_type="application/json",
    )
    assert rejected.status_code == 409
    assert client.get(chat_api).json() == expected

    second = _post_chat({
        **turn, "request_id": str(uuid4()), "chat_id": str(other_chat.pk), "active_tool_server_ids": [],
    })
    assert second.status_code == 202
    assert _post_chat(turn).json()["chat_id"] == chat_id
    assert Client().get(chat_api).json() == {"last_used_tool_server_ids": []}
    assert client.get(chat_url).json()["active_tool_server_ids"] == ["web_search", "user_mcp"]


# Failure handling

# Verify that an unreachable engine surfaces as an error inside the 200 stream instead of a crashed
# request.
def test_chat_api_streams_error_when_engine_unreachable(chat_backend):
    chat_backend.stop()

    response = _post_chat({"message": "Hi", "model": "fake-model", "engine": "ollama-service"})

    assert response.status_code == 200
    body = b"".join(response.streaming_content).decode("utf-8")
    assert "rror" in body or "error" in body.lower()


# Verify that a committed turn survives a closed stream and retains an engine error after partial output.
@pytest.mark.django_db(transaction=True)
def test_accepted_turn_persists_partial_output_and_error_after_disconnect(isolated_settings):
    from django.test import Client

    from Apps.UI import views
    from Settings import settings

    settings.save_settings({"ollama-service": True, "generate-chat-titles": False}, sync_tool_configs=False)
    release_engine = Event()

    # Keep the engine running while the first subscriber disconnects.
    def generate(**_kwargs):
        yield {"message": {"content": "Earlier round. "}}
        yield {"transcript_message": {"role": "assistant", "content": "Earlier round."}}
        yield {"message": {"content": "Partial answer"}}
        if not release_engine.wait(5):
            raise TimeoutError("The test did not release the engine")
        raise RuntimeError("Engine stopped unexpectedly")

    with (
        patch.object(views, "_resolve_tool_servers", return_value=[]),
        patch.object(views, "_build_model_info_payload", return_value={}),
        patch.object(views, "_sync_runtime_model_metadata"),
        patch.object(views.llm_api, "prepare_runtime"),
        patch.object(views.llm_api, "generate", side_effect=generate),
        patch("Apps.API.views._build_manual_compression_event", return_value=None),
    ):
        payload = {
            "request_id": str(uuid4()), "message": "Test message", "engine": "ollama-service", "model": "probe",
            "active_tool_server_ids": ["web_search"],
        }
        accepted = _post_chat(payload)
        assert accepted.status_code == 202
        ack = accepted.json()
        assert _post_chat(payload).json()["chat_id"] == ack["chat_id"]
        assert Chat.objects.count() == 1
        chat_url = reverse("load_chat_api", args=[ack["chat_id"]])
        client = Client()
        assert client.get(chat_url).json()["active_tool_server_ids"] == ["web_search"]
        event_url = reverse("chat_generation_events_api", args=[ack["generation"]["id"]])
        subscription = Client().get(event_url)

        try:
            for raw in subscription.streaming_content:
                event = json.loads(raw)
                if event.get("text", "").endswith("Partial answer"):
                    break
            else:
                pytest.fail("The first subscriber did not see the partial answer")
            response = client.patch(
                chat_url, {"active_tool_server_ids": ["sandbox", "sandbox"]}, content_type="application/json",
            )
            assert response.status_code == 200
        finally:
            subscription.close()
            release_engine.set()

        resumed = Client().get(event_url, {"after": event["cursor"]})
        try:
            end = [json.loads(raw) for raw in resumed.streaming_content][-1]
        finally:
            resumed.close()
        assert client.get(chat_url).json()["active_tool_server_ids"] == ["sandbox"]

    assert end["status"] == "failed"
    assert end["message"]["content"] == "Earlier round. Partial answer"
    assert [segment["content"] for segment in end["message"]["activity_segments"]] == [
        "Earlier round.", "Partial answer",
    ]
    assert end["generation"]["error"] == "Engine stopped unexpectedly"
    record = ChatGeneration.objects.get(pk=ack["generation"]["id"])
    assert record.status == ChatGeneration.Status.FAILED
    assert record.assistant_message.content == "Earlier round. Partial answer"
    assert record.error == "Engine stopped unexpectedly"
