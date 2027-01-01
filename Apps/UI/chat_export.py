# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import re
from typing import Any, Iterable
from urllib.parse import quote, urlparse

from django.db.models import Prefetch

from Apps.Data.models import Chat, ChatBranch, MessageAttachment, MessageImage
from Apps.UI.chat_export_html import build_chat_html as render_chat_html
from Apps.UI.chat_export_widgets import render_widget, widget_export_stylesheet
from Services.upload_storage import load_upload_manifest, public_upload_payload
from Tools.deep_research.export import safe_filename
from Tools.generative_ui.server import latest_widget_entries, widget_payload


# Opaque citation handle formats: S1, source-3, source-abc-3 and c<id>-<n>.
_CITATION_ID = r"(?:S\d+|source-(?:[a-z0-9]+-)?\d+|c[a-z0-9]{3,}-\d+)"
# A bracketed group of one or more comma-separated handles, such as "[S1, S2]".
_CITATION_GROUP_RE = re.compile(rf"\[\s*({_CITATION_ID}(?:\s*,\s*{_CITATION_ID})*)\s*\]", re.I)
# One "Citation handle: ..." block of tool output, up to the next block or the end of the text.
_CITATION_BLOCK_RE = re.compile(
    r"(?:^|\n)Citation handle:\s*\[?([A-Za-z0-9-]+)\]?\s*([\s\S]*?)(?=\nCitation handle:|$)",
    re.I,
)
# Template for matching one "<name>: value" field inside a citation block, up to the next known field.
_FIELD_RE_TEMPLATE = r"(?:^|\n){name}:\s*([\s\S]*?)(?=\n(?:Citation handle|Evidence kind|Title|Domain|URL|Date|Preview|Content):|$)"


# Return the stripped value when it is an http(s) URL with a host, otherwise an empty string.
def _safe_external_url(value: Any) -> str:
    raw = str(value or "").strip()
    try:
        parsed = urlparse(raw)
    except ValueError:
        return ""
    return raw if parsed.scheme in {"http", "https"} and parsed.netloc else ""


# Yield every valid citation handle of a source record, normalized to upper case: first the id-like
# fields, then the aliases.
def _citation_ids(source: dict[str, Any]) -> Iterable[str]:
    for key in (
        "id", "source_id", "sourceId", "citation_id", "citationId",
        "citation_handle", "citationHandle", "handle",
    ):
        value = str(source.get(key) or "").strip().strip("[]").upper()
        if re.fullmatch(_CITATION_ID, value, re.I):
            yield value
    for value in source.get("citation_aliases") or []:
        normalized = str(value or "").strip().strip("[]").upper()
        if re.fullmatch(_CITATION_ID, normalized, re.I):
            yield normalized


# Recursively yield every dict in a transcript that has both an external URL and a citation handle.
def _walk_source_records(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        url = _safe_external_url(value.get("url") or value.get("link") or value.get("href") or value.get("source_url"))
        if url and any(_citation_ids(value)):
            yield value
        for nested in value.values():
            yield from _walk_source_records(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_source_records(nested)


# Yield (citation handle, URL) pairs parsed from plain-text "Citation handle:" blocks of tool output.
def _text_block_sources(value: Any) -> Iterable[tuple[str, str]]:
    if not isinstance(value, str) or "Citation handle:" not in value:
        return
    for match in _CITATION_BLOCK_RE.finditer(value):
        citation_id, block = match.groups()
        url_match = re.search(_FIELD_RE_TEMPLATE.format(name="URL"), block, re.I)
        url = _safe_external_url(url_match.group(1).strip() if url_match else "")
        if url:
            yield citation_id.strip().upper(), url


# Build a map from citation handle to source URL out of the structured source records and the text
# blocks found in the given message transcripts. Later entries overwrite earlier ones.
def citation_registry(transcripts: Iterable[Any]) -> dict[str, str]:
    registry: dict[str, str] = {}
    for transcript in transcripts:
        # Structured source records.
        for source in _walk_source_records(transcript):
            url = _safe_external_url(source.get("url") or source.get("link") or source.get("href") or source.get("source_url"))
            for citation_id in _citation_ids(source):
                registry[citation_id] = url

        # Plain-text citation blocks inside any string of the transcript.
        for value in _walk_strings(transcript):
            for citation_id, url in _text_block_sources(value):
                registry[citation_id] = url
    return registry


# Recursively yield every string found in nested dicts and lists.
def _walk_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for nested in value.values():
            yield from _walk_strings(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_strings(nested)


# Turn registered opaque citation handles into ordinary Markdown links. A bracketed group is rewritten
# only when at least one of its handles is in the registry; unknown handles stay as plain "[ID]".
def link_citations(markdown: str, registry: dict[str, str]) -> str:
    # Rewrite one matched bracket group, linking the handles that have a known URL.
    def replace(match: re.Match[str]) -> str:
        rendered: list[str] = []
        changed = False
        for raw_id in match.group(1).split(","):
            citation_id = raw_id.strip().upper()
            url = registry.get(citation_id, "")
            if url:
                rendered.append(f"[{citation_id}]({url})")
                changed = True
            else:
                rendered.append(f"[{citation_id}]")
        return " ".join(rendered) if changed else match.group(0)

    return _CITATION_GROUP_RE.sub(replace, str(markdown or ""))


# Return the basic metadata of a stored attachment or legacy image without reading its payload.
def _attachment_metadata(
    record: MessageAttachment | MessageImage,
    fallback_name: str,
) -> dict[str, Any]:
    if isinstance(record, MessageAttachment):
        payload = {
            "id": record.id,
            "kind": record.kind,
            "name": record.name or fallback_name,
            "mime_type": record.mime_type,
            "size_bytes": record.size_bytes,
            "order": record.order,
        }
        if record.kind == "url" and record.name:
            payload["url"] = record.name
        return payload
    return {
        "id": record.id,
        "kind": "image",
        "name": fallback_name,
        "mime_type": record.mime_type,
        "order": record.order,
        "legacy": True,
    }


# Return the metadata-only attachment record consumed by the HTML viewer.
def _viewer_attachment_metadata(metadata: dict[str, Any], record_type: str) -> dict[str, Any]:
    payload = dict(metadata)
    payload["record_type"] = record_type
    return payload


# Return the metadata-only uploaded-file record consumed by the HTML viewer without local URLs.
def _viewer_upload_metadata(upload: dict[str, Any]) -> dict[str, Any]:
    return {
        "record_type": "attachment",
        "kind": "file",
        "name": upload["name"],
        "mime_type": upload["mime_type"],
        "size_bytes": upload["size_bytes"],
        "status": upload["status"],
        "display_kind": upload["display_kind"],
        "type_label": upload["type_label"],
        "pasted": upload["pasted"],
    }


# Return the metadata-only uploaded-file record stored in the JSON export.
def _json_upload_metadata(file_id: str, upload: dict[str, Any]) -> dict[str, Any]:
    return {
        "file_id": file_id,
        "kind": "uploaded_file",
        "name": upload["name"],
        "mime_type": upload["mime_type"],
        "size_bytes": upload["size_bytes"],
        "status": upload["status"],
        "display_kind": upload["display_kind"],
        "type_label": upload["type_label"],
        "pasted": upload["pasted"],
    }


# Build a text-only Markdown line describing an attachment without linking to a missing file.
def _attachment_markdown_line(label: str, metadata: dict[str, Any]) -> str:
    details = [str(metadata.get("mime_type") or "").strip()]
    size_bytes = metadata.get("size_bytes")
    if isinstance(size_bytes, int) and size_bytes > 0:
        details.append(f"{size_bytes} bytes")
    detail_text = f" ({', '.join(part for part in details if part)})" if any(details) else ""
    return f"- {label}: {metadata.get('name') or 'file'}{detail_text}"


# Remove embedded file payloads and local file URLs from exported structures recursively.
def _strip_file_payloads(value: Any) -> Any:
    if isinstance(value, dict):
        stripped: dict[str, Any] = {}
        for key, nested in value.items():
            if key in {
                "data_base64",
                "base64",
                "data_url",
                "dataUrl",
                "content_url",
                "contentUrl",
                "download_url",
                "downloadUrl",
            }:
                continue
            stripped[key] = _strip_file_payloads(nested)
        return stripped
    if isinstance(value, list):
        return [_strip_file_payloads(item) for item in value]
    return value


# Build the assistant-only activity fields rendered by the HTML viewer for one stored message.
def _viewer_activity_fields(message: Any) -> dict[str, Any]:
    if message.role != "assistant":
        return {}
    from Apps.API.views import _build_activity_segments, _message_has_reasoning_segments

    segments = _build_activity_segments(message)
    if not segments:
        return {}
    return {
        "activity_segments": _strip_file_payloads(segments),
        "reasoning_mode": _message_has_reasoning_segments(message),
    }


# Return the visible widget referenced by one activity segment when it is a Generative UI tool.
def _widget_for_segment(segment: Any, widgets: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if not isinstance(segment, dict) or segment.get("type") != "tool":
        return None
    structured = segment.get("structuredContent")
    widget = structured.get("widget") if isinstance(structured, dict) else None
    widget_id = str(widget.get("id") or "") if isinstance(widget, dict) else ""
    if widget_id not in widgets:
        return None
    server_id = str(segment.get("serverId") or segment.get("server_id") or "")
    alias = str(segment.get("alias") or "")
    if server_id != "aslm:generative_ui" and not re.match(
        r"^(?:render_(?:custom_)?widget|edit_widget|widget_snapshot_[a-f0-9]{32})(?:__\d+)?$", alias,
    ):
        return None
    return widgets[widget_id]


# Append one rendered widget and its shared stylesheet to the Markdown message parts.
def _append_markdown_widget(
    parts: list[str],
    widget: dict[str, Any],
    registry: dict[str, str],
    state: dict[str, bool],
) -> None:
    widget_html = render_widget(widget)
    if widget_html:
        if not state.get("styles_emitted"):
            parts.extend([widget_export_stylesheet(), ""])
            state["styles_emitted"] = True
        parts.extend([widget_html, ""])
        return
    summary = "\n\n".join(str(part) for part in (widget.get("title"), widget.get("summary")) if part)
    if summary:
        parts.extend([link_citations(summary, registry), ""])


# Append visible message text and widgets to Markdown parts in transcript order.
def _append_markdown_message_parts(
    message: Any,
    parts: list[str],
    registry: dict[str, str],
    state: dict[str, bool],
) -> None:
    content = str(message.content or "")
    if message.role == "assistant" and message.llm_transcript:
        from Apps.API.views import _build_activity_segments

        widgets: dict[str, dict[str, Any]] = {}
        for entry in latest_widget_entries(message.llm_transcript):
            widget = widget_payload(entry)
            if isinstance(widget, dict) and widget.get("id"):
                widgets[str(widget["id"])] = widget

        # Emit text and widget blocks in the order reconstructed from the stored transcript.
        emitted: set[str] = set()
        has_text = False
        for segment in _build_activity_segments(message):
            if not isinstance(segment, dict):
                continue
            if segment.get("type") == "text":
                text = str(segment.get("content") or "").strip()
                if text:
                    parts.extend([link_citations(text, registry), ""])
                    has_text = True
            elif segment.get("type") == "tool":
                widget = _widget_for_segment(segment, widgets)
                if widget and str(widget["id"]) not in emitted:
                    emitted.add(str(widget["id"]))
                    _append_markdown_widget(parts, widget, registry, state)

        # Keep widgets that were not referenced by an activity segment at the end of the message.
        for widget_id, widget in widgets.items():
            if widget_id not in emitted:
                _append_markdown_widget(parts, widget, registry, state)
        if not has_text and content:
            parts.extend([link_citations(content, registry), ""])
        return

    if content:
        parts.extend([link_citations(content, registry), ""])
    for entry in latest_widget_entries(message.llm_transcript or []):
        widget = widget_payload(entry)
        if isinstance(widget, dict):
            _append_markdown_widget(parts, widget, registry, state)


# Collect the distinct uploaded-file ids referenced by "uploaded_file_context" transcript entries, in
# order of first appearance. Ids may be plain values or dicts with "file_id"/"id".
def _uploaded_file_ids(transcript: Any) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for entry in transcript if isinstance(transcript, list) else []:
        if not isinstance(entry, dict) or str(entry.get("type") or entry.get("kind") or "") != "uploaded_file_context":
            continue
        values: list[Any] = []
        for key in ("uploaded_file_ids", "uploaded_files", "file_ids"):
            raw = entry.get(key)
            values.extend(raw if isinstance(raw, list) else ([raw] if raw else []))
        for value in values:
            if isinstance(value, dict):
                value = value.get("file_id") or value.get("id")
            file_id = str(value or "").strip()
            if file_id and file_id not in seen:
                seen.add(file_id)
                result.append(file_id)
    return result


# Collect the shared chat export data: Markdown, lossless JSON payload, and optional HTML viewer messages.
def _collect_chat_export(
    chat: Chat,
    *,
    include_viewer: bool = False,
    include_markdown: bool = True,
) -> dict[str, Any]:
    # Load message and attachment metadata only so attachment payloads are never read from the database.
    messages = list(
        chat.messages.order_by("created_at", "id").prefetch_related(
            Prefetch(
                "attachments",
                queryset=MessageAttachment.objects.only(
                    "id", "message_id", "kind", "name", "mime_type", "size_bytes", "order",
                ),
            ),
            Prefetch(
                "images",
                queryset=MessageImage.objects.only("id", "message_id", "mime_type", "order"),
            ),
        )
    )
    registry = citation_registry(message.llm_transcript for message in messages)
    json_messages: list[dict[str, Any]] = []
    viewer_messages: list[dict[str, Any]] = []
    markdown_parts = [f"# {chat.title}", ""] if include_markdown else []
    markdown_state: dict[str, bool] = {}

    # Record the branch origin, when this chat was created by branching another one.
    try:
        incoming = chat.incoming_branch
    except ChatBranch.DoesNotExist:
        incoming = None
    lineage: dict[str, Any] | None = None
    if incoming is not None:
        lineage = {
            "source_chat_id": str(incoming.source_chat_id),
            "source_chat_title": incoming.source_chat.title,
            "source_message_id": incoming.source_message_id,
            "child_message_id": incoming.child_message_id,
        }
        if include_markdown:
            markdown_parts.extend([
                f"> Branched from [{incoming.source_chat.title}](/chat/{incoming.source_chat_id}/).",
                "",
            ])

    # Render each message into Markdown, JSON, and optional HTML viewer structures.
    for message in messages:
        role_label = "User" if message.role == "user" else ("Assistant" if message.role == "assistant" else "System")
        timestamp = message.created_at.isoformat()
        if include_markdown:
            markdown_parts.extend([f"## {role_label} — {timestamp}", ""])
            _append_markdown_message_parts(message, markdown_parts, registry, markdown_state)
        attachment_payloads: list[dict[str, Any]] = []
        viewer_attachments: list[dict[str, Any]] = []

        # Record stored attachments and legacy images as metadata only; never read or decode their payloads.
        records: list[MessageAttachment | MessageImage] = [*message.attachments.all(), *message.images.all()]
        for index, record in enumerate(records, start=1):
            fallback = (
                f"attachment-{message.id}-{index}"
                if isinstance(record, MessageAttachment)
                else f"image-{record.order + 1}"
            )
            metadata = _attachment_metadata(record, fallback)
            attachment_payloads.append(metadata)
            if include_markdown:
                markdown_parts.append(_attachment_markdown_line("Attachment", metadata))
            if include_viewer:
                record_type = "attachment" if isinstance(record, MessageAttachment) else "image"
                viewer_attachments.append(_viewer_attachment_metadata(metadata, record_type))

        # Record uploaded files referenced by the transcript using their manifest metadata only.
        for file_id in _uploaded_file_ids(message.llm_transcript):
            manifest = load_upload_manifest(file_id)
            if not manifest:
                continue
            upload = public_upload_payload(manifest)
            upload_metadata = _json_upload_metadata(file_id, upload)
            attachment_payloads.append(upload_metadata)
            if include_markdown:
                markdown_parts.append(_attachment_markdown_line("Uploaded file", upload_metadata))
            if include_viewer:
                viewer_attachments.append(_viewer_upload_metadata(upload))

        # Close the Markdown attachment list and sanitize the transcript kept by the JSON export.
        export_transcript = _strip_file_payloads(message.llm_transcript)
        if include_markdown and attachment_payloads:
            markdown_parts.append("")
        json_messages.append({
            "id": message.id,
            "role": message.role,
            "content": message.content,
            "created_at": timestamp,
            "llm_transcript": export_transcript,
            "attachments": attachment_payloads,
        })
        if include_viewer:
            viewer_message: dict[str, Any] = {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "created_at": timestamp,
            }
            viewer_message.update(_viewer_activity_fields(message))
            if viewer_attachments:
                viewer_message["attachments"] = viewer_attachments
            viewer_messages.append(viewer_message)

    # Assemble the lossless JSON document and return all export parts collected in one pass.
    export_payload = {
        "schema": "aslm.chat.export",
        "schema_version": 1,
        "chat": {
            "id": str(chat.id),
            "title": chat.title,
            "active_tool_slug": chat.active_tool_slug,
            "created_at": chat.created_at.isoformat(),
            "updated_at": chat.updated_at.isoformat(),
            "lineage": lineage,
        },
        "citations": registry,
        "messages": json_messages,
    }
    markdown_text = "\n".join(markdown_parts).rstrip() + "\n" if include_markdown else ""
    return {
        "markdown": markdown_text,
        "payload": export_payload,
        "viewer_messages": viewer_messages,
    }


# Build the Markdown export for one chat without attachment files or binary payloads.
def build_chat_markdown(chat: Chat) -> str:
    return _collect_chat_export(chat, include_markdown=True)["markdown"]


# Build the lossless JSON export for one chat with attachment metadata only.
def build_chat_json(chat: Chat) -> str:
    payload = _collect_chat_export(chat, include_markdown=False)["payload"]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


# Build the standalone single-file HTML export for one chat with inlined viewer assets.
def build_chat_html_document(chat: Chat) -> str:
    data = _collect_chat_export(chat, include_viewer=True, include_markdown=False)
    return render_chat_html(chat.title, data["viewer_messages"])


# Return the download file name for one chat export with the requested extension.
def export_filename(chat: Chat, extension: str) -> str:
    return safe_filename(chat.title, extension)


# Build an RFC 6266 Content-Disposition value with an ASCII fallback and a UTF-8 file name.
def export_content_disposition(chat: Chat, extension: str) -> str:
    filename = export_filename(chat, extension)
    stem = filename.rsplit(".", 1)[0]
    ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:96] or "chat"
    ascii_filename = f"{ascii_stem}.{extension}"
    encoded = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_filename}\"; filename*=UTF-8''{encoded}"
