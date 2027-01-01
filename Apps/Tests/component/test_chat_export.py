# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import base64
import json
from unittest.mock import patch

import pytest
from django.test import TestCase
from django.urls import reverse

from Apps.Data.models import Chat, Message, MessageAttachment, MessageAttachmentKind, MessageRole
from Apps.UI.chat_export import build_chat_html_document, build_chat_json, build_chat_markdown


pytestmark = [pytest.mark.component]


# Decode the JSON payload of one embedded script element in the exported HTML document.
def _embedded_json(document: str, element_id: str) -> object:
    marker = f'<script type="application/json" id="{element_id}">'
    start = document.index(marker) + len(marker)
    end = document.index("</script>", start)
    return json.loads(document[start:end])


# Extract the single inline viewer script from the exported HTML document.
def _inline_script(document: str) -> str:
    marker = "<script>"
    start = document.index(marker, document.index('class="export-hidden-controls"')) + len(marker)
    end = document.rindex("</script>")
    return document[start:end]


# Cover the HTML, Markdown, and JSON chat export builders and endpoint.
class ChatExportHtmlTests(TestCase):
    # Create a chat with a stored attachment and a generative widget transcript.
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

    # Verify that the HTML export is one self-contained document with metadata-only attachments and no
    # embedded file contents, favicon data, or generation metadata.
    def test_html_export_is_single_self_contained_document(self):
        document = build_chat_html_document(self.chat)

        assert "<!DOCTYPE html>" in document
        assert 'id="messagesInner"' in document
        assert 'id="sidebarRight"' not in document
        assert 'id="historyList"' not in document
        assert 'id="systemPrompt"' not in document
        assert "<style>" in document
        assert 'rel="stylesheet"' not in document
        assert "<script src=" not in document
        assert "assets/app.css" not in document
        assert "assets/app.js" not in document
        assert "aslmExportFavicons" not in document
        assert "attachments/note.txt" not in document
        assert "attachment body" not in document
        assert "YXR0YWNobWVudCBib2R5" not in document

        script = _inline_script(document)
        assert "window.__aslmExportModules = " in script
        marker = "window.__aslmExportModules = "
        bundle, _end = json.JSONDecoder().raw_decode(script[script.index(marker) + len(marker):])
        assert bundle["entry"] == "js/export/viewer.js"
        assert "js/ui/messages-ui.js" in bundle["modules"]
        assert "js/generative_ui/generative-ui.js" in bundle["modules"]

        payload = _embedded_json(document, "aslmExportData")
        assert payload["title"] == "Export demo"
        messages = payload["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert messages[0]["attachments"] == [{
            "id": self.attachment.id,
            "kind": "file",
            "name": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": len(b"attachment body"),
            "order": 0,
            "record_type": "attachment",
        }]
        assert "content_url" not in messages[0]["attachments"][0]
        assert "data_url" not in messages[0]["attachments"][0]
        for key in ("engine", "engine_label", "model", "generation_metrics", "generation_stats"):
            assert key not in messages[1]
        segments = messages[1]["activity_segments"]
        assert segments[0] == {"type": "thought", "content": "Let me think about this."}
        assert segments[1] == {"type": "text", "content": "Here is the answer."}
        tool_segment = segments[2]
        assert tool_segment["type"] == "tool"
        assert tool_segment["structuredContent"]["widget"]["id"] == "b" * 32
        assert tool_segment["toolUi"]["kind"] == "generative_widget"
        assert messages[1]["reasoning_mode"] is True

    # Verify that inline file previews and local file URLs are removed from HTML activity segments.
    def test_html_export_strips_file_payloads_from_activity_segments(self):
        message = Message.objects.create(
            chat=self.chat,
            role=MessageRole.ASSISTANT,
            content="Shared file",
            llm_transcript=[
                {
                    "role": "assistant",
                    "content": "Shared file",
                    "tool_calls": [{"function": {"name": "sandbox__share_file", "arguments": "{}"}}],
                },
                {
                    "role": "tool",
                    "alias": "sandbox__share_file",
                    "tool_id": "share_file",
                    "server_id": "sandbox",
                    "content": "Shared",
                    "structured_content": {
                        "kind": "shared_file",
                        "filename": "photo.png",
                        "path": "_sandbox/photo.png",
                        "mime_type": "image/png",
                        "size_bytes": 4,
                        "content_url": "/api/shared-file/download/?path=_sandbox/photo.png",
                        "render": {
                            "type": "image",
                            "preview": {
                                "type": "inline_base64",
                                "mime_type": "image/png",
                                "data_base64": "iVBORw0KGgo=",
                            },
                        },
                    },
                },
            ],
        )

        document = build_chat_html_document(self.chat)
        payload = _embedded_json(document, "aslmExportData")
        viewer_message = next(item for item in payload["messages"] if item["id"] == message.id)
        structured = viewer_message["activity_segments"][-1]["structuredContent"]

        assert structured["filename"] == "photo.png"
        assert structured["mime_type"] == "image/png"
        assert structured["size_bytes"] == 4
        assert "content_url" not in structured
        assert "data_base64" not in structured["render"]["preview"]
        assert "iVBORw0KGgo=" not in document
        assert "iVBORw0KGgo=" not in build_chat_json(self.chat)
        assert "iVBORw0KGgo=" not in build_chat_markdown(self.chat)

    # Verify that Markdown export embeds each widget as a styled self-contained HTML block.
    def test_markdown_export_embeds_widget_html(self):
        markdown = build_chat_markdown(self.chat)

        assert '<div class="aslm-widget-export">' in markdown
        assert '<section class="chat-widget"' in markdown
        assert '<h3 class="widget-title">Notes</h3>' in markdown
        assert "A small table" in markdown
        assert 'class="widget-block widget-block-table"' in markdown
        assert '<table class="widget-table">' in markdown
        assert '<th scope="col">Key</th>' in markdown
        assert '<td>a</td><td>1</td>' in markdown
        assert "<style>" in markdown
        assert ".widget-table" in markdown
        assert "chat-widget" in markdown
        assert "Full reasoning and tool transcript" not in markdown
        assert "llm_transcript" not in markdown

    # Verify that Markdown places widgets where their tool calls appear relative to assistant text.
    def test_markdown_export_places_widget_at_transcript_position(self):
        chat = Chat.objects.create(title="Order test")
        transcript = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "aslm__render_widget",
                        "arguments": json.dumps({"title": "Inline"}),
                    },
                }],
            },
            {
                "role": "tool",
                "alias": "aslm__render_widget",
                "tool_id": "render_widget",
                "server_id": "aslm:generative_ui",
                "tool_ui": {"kind": "generative_widget", "status": "done"},
                "structured_content": {"widget": {
                    "version": 1,
                    "revision": 1,
                    "id": "c" * 32,
                    "title": "Inline",
                    "summary": "Inline widget",
                    "blocks": [{"type": "text", "text": "Widget body"}],
                }},
            },
            {"role": "assistant", "content": "Final answer after widget"},
        ]
        Message.objects.create(chat=chat, role=MessageRole.ASSISTANT, content="Final answer after widget",
                               llm_transcript=transcript)

        markdown = build_chat_markdown(chat)

        assert "Widget body" in markdown
        assert "Final answer after widget" in markdown
        assert markdown.index("Widget body") < markdown.index("Final answer after widget")
        assert "Full reasoning and tool transcript" not in markdown

    # Verify that Markdown and JSON exports contain attachment metadata without binary file contents.
    def test_markdown_and_json_export_attachment_metadata_only(self):
        markdown = build_chat_markdown(self.chat)
        assert "# Export demo" in markdown
        assert "Here is the answer." in markdown
        assert "note.txt" in markdown
        assert "attachments/note.txt" not in markdown
        assert "attachment body" not in markdown

        json_text = build_chat_json(self.chat)
        payload = json.loads(json_text)
        attachment = payload["messages"][0]["attachments"][0]
        assert attachment["name"] == "note.txt"
        assert attachment["mime_type"] == "text/plain"
        assert attachment["size_bytes"] == len(b"attachment body")
        assert attachment["kind"] == "file"
        assert "archive_path" not in attachment
        assert "extracted_text" not in attachment
        assert "content_url" not in attachment
        assert "data_url" not in attachment
        assert "attachment body" not in json_text
        assert "YXR0YWNobWVudCBib2R5" not in json_text
        assert payload["messages"][1]["llm_transcript"][1]["thinking"] == "Let me think about this."

    # Verify that the download endpoint returns each export format with its own content type and file name.
    def test_export_endpoint_returns_requested_format(self):
        expected = {
            "html": ("text/html", "Export-demo.html", "<!DOCTYPE html>"),
            "md": ("text/markdown", "Export-demo.md", "# Export demo"),
            "json": ("application/json", "Export-demo.json", '"schema": "aslm.chat.export"'),
        }
        for export_format, (content_type, filename, marker) in expected.items():
            response = self.client.get(
                reverse("export_chat_api", args=[self.chat.id]),
                {"format": export_format},
            )

            assert response.status_code == 200
            assert response["Content-Type"].startswith(content_type)
            assert f'filename="{filename}"' in response["Content-Disposition"]
            assert marker in response.content.decode("utf-8")

    # Verify that a Cyrillic chat title uses an ASCII fallback and a UTF-8 RFC 5987 file name.
    def test_export_endpoint_encodes_unicode_filename(self):
        chat = Chat.objects.create(title="Одиночная буква ю")
        url = reverse("export_chat_api", args=[chat.id])

        for export_format in ("html", "md", "json"):
            response = self.client.get(url, {"format": export_format})

            assert response.status_code == 200
            header = response["Content-Disposition"]
            assert header.startswith(f'attachment; filename="chat.{export_format}"; filename*=UTF-8\'\'')
            assert "%D0%9E%D0%B4%D0%B8%D0%BD%D0%BE%D1%87%D0%BD%D0%B0%D1%8F" in header
            assert header.endswith(f".{export_format}")

    # Verify that the download endpoint rejects a missing or unsupported export format.
    def test_export_endpoint_rejects_invalid_format(self):
        url = reverse("export_chat_api", args=[self.chat.id])

        missing = self.client.get(url)
        invalid = self.client.get(url, {"format": "zip"})

        assert missing.status_code == 400
        assert invalid.status_code == 400
        assert missing.json()["error"] == "Invalid export format"
        assert invalid.json()["error"] == "Invalid export format"

    # Verify that the HTML export does not call the server-side favicon resolver.
    def test_html_export_does_not_resolve_favicons(self):
        with patch(
            "Apps.UI.views._get_favicon_payload",
            side_effect=AssertionError("favicon lookup must not run during export"),
        ):
            response = self.client.get(
                reverse("export_chat_api", args=[self.chat.id]),
                {"format": "html"},
            )

        assert response.status_code == 200
        assert "<!DOCTYPE html>" in response.content.decode("utf-8")
