# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

from core.extract.mediawiki import (
    MediaWikiContent,
    mediawiki_api_content,
    mediawiki_html_to_markdown,
    wikitext_to_markdown,
)

# Media type names that carry JSON bodies.
_JSON_MEDIA_TYPES = ("application/json", "text/json")


# Wrap extracted content in the standard read_page markdown header.
def wrap_extracted_document(url: str, title: str, content: str) -> str:
    from core.extract.page_normalizer import _build_markdown

    parsed = urlparse(url or "")
    host = (parsed.netloc or "").lower().removeprefix("www.").removeprefix("m.")
    meta = {
        "title": (title or "").strip() or "Untitled",
        "site": host,
        "url": url,
    }
    return _build_markdown(meta, content)


# Return whether a response media type declares a JSON body.
def is_json_content_type(content_type: str) -> bool:
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    return ctype in _JSON_MEDIA_TYPES or ctype.endswith("+json")


# Parse a JSON document from a response body; return None when the body is not a JSON object or array.
def parse_json_document(text: str, content_type: str = "") -> Any | None:
    if not text:
        return None
    candidate = text.lstrip("\ufeff \t\r\n")
    declared = is_json_content_type(content_type)
    # Attempt parsing declared JSON bodies always; other types only when the body opens like JSON,
    # since some hosts mislabel JSON responses as text/plain or text/html.
    if not declared and (not candidate or candidate[0] not in "[{"):
        return None
    try:
        value = json.loads(candidate)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, (dict, list)):
        return None
    return value


# Return whether a JSON value is a scalar rather than a nested object or array.
def _is_scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list))


# Format one JSON scalar value for the readable text renderer.
def _scalar_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


# Return whether a JSON list holds only scalar values.
def _is_scalar_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_scalar(item) for item in value)


# Return whether a JSON object holds only scalar values.
def _is_scalar_object(value: Any) -> bool:
    return isinstance(value, dict) and bool(value) and all(_is_scalar(item) for item in value.values())


# Append readable lines for one JSON value at the given indentation level.
def _render_json_lines(value: Any, indent: int, lines: list[str]) -> None:
    pad = "  " * indent
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            if isinstance(item, dict):
                if not item:
                    continue
                lines.append(f"{pad}{key_text}:")
                _render_json_lines(item, indent + 1, lines)
            elif isinstance(item, list):
                if not item:
                    continue
                if _is_scalar_list(item) and len(item) <= 8:
                    lines.append(f"{pad}{key_text}: " + ", ".join(_scalar_text(entry) for entry in item))
                else:
                    lines.append(f"{pad}{key_text}:")
                    _render_json_lines(item, indent + 1, lines)
            else:
                lines.append(f"{pad}{key_text}: {_scalar_text(item)}")
        return
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                if not item:
                    continue
                if _is_scalar_object(item):
                    joined = "; ".join(f"{key}: {_scalar_text(entry)}" for key, entry in item.items())
                    lines.append(f"{pad}- {joined}")
                else:
                    lines.append(f"{pad}-")
                    _render_json_lines(item, indent + 1, lines)
            elif isinstance(item, list):
                if not item:
                    continue
                lines.append(f"{pad}-")
                _render_json_lines(item, indent + 1, lines)
            else:
                lines.append(f"{pad}- {_scalar_text(item)}")
        return
    lines.append(f"{pad}{_scalar_text(value)}")


# Render a decoded JSON payload as readable indented text with decoded Unicode characters.
def json_to_readable_text(value: Any) -> str:
    lines: list[str] = []
    _render_json_lines(value, 0, lines)
    return "\n".join(lines)


# Render a MediaWiki API payload content as a read_page document; return "" when it holds no content.
def mediawiki_document_to_markdown(url: str, content: MediaWikiContent) -> str:
    if content.kind == "wikitext":
        body = wikitext_to_markdown(content.text, title=content.title)
    elif content.kind == "html":
        body = mediawiki_html_to_markdown(content.text, title=content.title, base_url=url)
    else:
        body = content.text.strip()
    if not body.strip():
        return ""
    return wrap_extracted_document(url, content.title, body)


# Convert a JSON response body into read_page markdown; return "" when the body is not JSON.
def json_document_to_markdown(url: str, text: str, content_type: str = "") -> str:
    payload = parse_json_document(text, content_type)
    if payload is None:
        return ""

    # MediaWiki Action API payloads carry wikitext or rendered article HTML.
    mediawiki = mediawiki_api_content(payload)
    if mediawiki is not None:
        return mediawiki_document_to_markdown(url, mediawiki)

    # Any other JSON document becomes decoded indented text.
    title = ""
    if isinstance(payload, dict):
        raw_title = payload.get("title")
        if isinstance(raw_title, str):
            title = " ".join(raw_title.split())[:200]
    body = json_to_readable_text(payload)
    if not body.strip():
        return wrap_extracted_document(url, title, "Empty JSON document.")
    return wrap_extracted_document(url, title, body)
