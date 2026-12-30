# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from unittest.mock import patch

import pytest
from django.test import TestCase
from django.urls import reverse

from Apps.Data.models import Chat, Message, MessageAttachment, MessageAttachmentKind, MessageRole
from Apps.UI.chat_export import build_chat_archive


pytestmark = [pytest.mark.component]


# Decode the JSON payload of one embedded script element in the exported HTML document.
def _embedded_json(document: str, element_id: str) -> object:
    pattern = rf'<script type="application/json" id="{re.escape(element_id)}">(.*?)</script>'
    match = re.search(pattern, document, re.S)
    assert match is not None
    return json.loads(match.group(1))


# Cover the HTML viewer added to the portable chat archive.
class ChatExportHtmlTests(TestCase):
    # Create a chat whose assistant transcript contains a generative widget.
    def setUp(self):
        super().setUp()
        self.chat = Chat.objects.create(title="Export demo")
        self.user_message = Message.objects.create(
            chat=self.chat,
            role=MessageRole.USER,
            content="Look at this file",
            llm_transcript=[],
        )
        self.attachment = MessageAttachment.objects.create(
            message=self.user_message,
            kind=MessageAttachmentKind.FILE,
            name="note.txt",
            mime_type="text/plain",
            data=base64.b64encode(b"attachment body").decode("ascii"),
            size_bytes=len(b"attachment body"),
            order=0,
        )
        widget = {
            "version": 1,
            "revision": 1,
            "id": "b" * 32,
            "title": "Notes",
            "summary": "A small table",
            "blocks": [{"type": "table", "columns": ["Key", "Value"], "rows": [["a", "1"]]}],
        }
        self.transcript = [
            {"role": "user", "content": "Look at this file"},
            {
                "role": "assistant",
                "thinking": "Let me think about this.",
                "content": "Here is the answer.",
                "tool_calls": [{
                    "function": {
                        "name": "aslm__render_widget",
                        "arguments": json.dumps({"title": "Notes"}),
                    },
                }],
            },
            {
                "role": "tool",
                "alias": "aslm__render_widget",
                "tool_id": "render_widget",
                "server_id": "aslm:generative_ui",
                "server_name": "Generative UI",
                "tool_display_name": "Render Widget",
                "content": "Widget was displayed.",
                "tool_ui": {"kind": "generative_widget", "status": "done"},
                "structured_content": {"widget": widget},
            },
        ]
        self.assistant_message = Message.objects.create(
            chat=self.chat,
            role=MessageRole.ASSISTANT,
            content="Here is the answer.",
            llm_transcript=self.transcript,
        )

    # Verify that the archive contains the HTML page, viewer assets and the rendered message data.
    def test_archive_contains_self_contained_html_viewer(self):
        archive_bytes = build_chat_archive(self.chat)

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            names = set(archive.namelist())
            assert {"chat.md", "chat.json", "chat.html"} <= names
            assert "attachments/note.txt" in names
            assert "assets/app.css" in names
            assert "assets/app.js" in names
            assert not any(name.startswith(("assets/js/", "assets/css/", "assets/img/")) for name in names)
            assert archive.read("attachments/note.txt") == b"attachment body"

            document = archive.read("chat.html").decode("utf-8")
            script = archive.read("assets/app.js").decode("utf-8")
        assert 'id="messagesInner"' in document
        assert 'id="sidebarRight"' not in document
        assert 'id="historyList"' not in document
        assert 'id="systemPrompt"' not in document

        payload = _embedded_json(document, "aslmExportData")
        assert payload["title"] == "Export demo"
        messages = payload["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert messages[0]["attachments"][0]["content_url"] == "attachments/note.txt"
        assert "engine_label" not in messages[1]
        segments = messages[1]["activity_segments"]
        assert segments[0] == {"type": "thought", "content": "Let me think about this."}
        assert segments[1] == {"type": "text", "content": "Here is the answer."}
        tool_segment = segments[2]
        assert tool_segment["type"] == "tool"
        assert tool_segment["structuredContent"]["widget"]["id"] == "b" * 32
        assert tool_segment["toolUi"]["kind"] == "generative_widget"
        assert messages[1]["reasoning_mode"] is True

        marker = "window.__aslmExportModules = "
        bundle, _end = json.JSONDecoder().raw_decode(script[script.index(marker) + len(marker):])
        assert bundle["entry"] == "js/export/viewer.js"
        assert "js/ui/messages-ui.js" in bundle["modules"]
        assert "js/generative_ui/generative-ui.js" in bundle["modules"]

    # Verify that the download endpoint returns the ZIP archive with the HTML viewer inside.
    def test_export_endpoint_returns_html_archive(self):
        response = self.client.get(reverse("export_chat_api", args=[self.chat.id]))

        assert response.status_code == 200
        assert response["Content-Type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert "chat.html" in archive.namelist()

    # Verify that a failing favicon collection does not fail the download endpoint.
    def test_export_endpoint_survives_favicon_failure(self):
        with patch("Apps.UI.chat_export.collect_export_favicons", side_effect=RuntimeError("boom")):
            response = self.client.get(reverse("export_chat_api", args=[self.chat.id]))

        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert "chat.html" in archive.namelist()
