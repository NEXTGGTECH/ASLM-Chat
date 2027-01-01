# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import re
from typing import Any, Iterable
from urllib.parse import urlparse

from django.db.models import Prefetch

from Apps.Data.models import Chat, ChatBranch, MessageAttachment, MessageImage
from Apps.UI.chat_export_html import build_chat_html as render_chat_html
from Services.upload_storage import load_upload_manifest, public_upload_payload
from Tools.deep_research.export import safe_filename
from Tools.generative_ui.server import latest_widget_entries, widget_text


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
def _collect_chat_export(chat: Chat, *, include_viewer: bool = False) -> dict[str, Any]:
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
    markdown_parts = [f"# {chat.title}", ""]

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
        markdown_parts.extend([
            f"> Branched from [{incoming.source_chat.title}](/chat/{incoming.source_chat_id}/).",
            "",
        ])

    # Render each message into Markdown, JSON, and optional HTML viewer structures.
    for message in messages:
        role_label = "User" if message.role == "user" else ("Assistant" if message.role == "assistant" else "System")
        timestamp = message.created_at.isoformat()
        markdown_parts.extend([f"## {role_label} — {timestamp}", "", link_citations(message.content, registry), ""])
        for entry in latest_widget_entries(message.llm_transcript or []):
            summary = widget_text(entry)
            if summary:
                markdown_parts.extend([link_citations(summary, registry), ""])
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
            markdown_parts.append(_attachment_markdown_line("Uploaded file", upload_metadata))
            if include_viewer:
                viewer_attachments.append(_viewer_upload_metadata(upload))

        # Close the attachment list and append the sanitized transcript as a collapsible block.
        export_transcript = _strip_file_payloads(message.llm_transcript)
        if attachment_payloads:
            markdown_parts.append("")
        if message.llm_transcript:
            markdown_parts.extend([
                "<details>",
                "<summary>Full reasoning and tool transcript (JSON)</summary>",
                "",
                "```json",
                json.dumps(export_transcript, ensure_ascii=False, indent=2),
                "```",
                "",
                "</details>",
                "",
            ])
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
    return {
        "markdown": "\n".join(markdown_parts).rstrip() + "\n",
        "payload": export_payload,
        "viewer_messages": viewer_messages,
    }


# Build the Markdown export for one chat without attachment files or binary payloads.
def build_chat_markdown(chat: Chat) -> str:
    return _collect_chat_export(chat)["markdown"]


# Build the lossless JSON export for one chat with attachment metadata only.
def build_chat_json(chat: Chat) -> str:
    payload = _collect_chat_export(chat)["payload"]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


# Build the standalone single-file HTML export for one chat with inlined viewer assets.
def build_chat_html_document(chat: Chat) -> str:
    data = _collect_chat_export(chat, include_viewer=True)
    return render_chat_html(chat.title, data["viewer_messages"])


# Return the download file name for one chat export with the requested extension.
def export_filename(chat: Chat, extension: str) -> str:
    return safe_filename(chat.title, extension)
