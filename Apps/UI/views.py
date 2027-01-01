# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import copy
import hashlib
import json
import logging
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse

from django.db import transaction
from django.db.models import Q
from django.http import FileResponse, HttpResponse, HttpResponseRedirect, JsonResponse, StreamingHttpResponse
from django.urls import Resolver404, resolve, reverse
from django.utils import timezone
from django.utils.http import content_disposition_header
from django.views.generic import TemplateView

# Optional dependencies: favicon resolution degrades gracefully when requests or BeautifulSoup is missing.
try:
    import requests
except Exception:  # pragma: no cover - optional dependency guard.
    requests = None

# BeautifulSoup is optional too; without it only the well-known root icon paths are tried.
try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover - optional dependency guard.
    BeautifulSoup = None

from API import llm_api, mcp as tool_registry
from Apps.API.views import (
    _append_command_directives_to_system_prompt,
    _apply_attachments_to_llm_entry,
    _apply_command_tool_context,
    _apply_uploaded_file_manifests_to_llm_entry,
    _build_chat_history,
    _build_generate_kwargs,
    _build_lms_sync_operation_defaults,
    _build_model_info_payload,
    _build_uploaded_file_context_entry,
    _chat_is_first_user_turn,
    _clear_model_metadata_caches,
    _command_directives_for_mode,
    _compose_system_prompt,
    _decode_base64_payload,
    _extract_uploaded_file_ids_from_message,
    _get_active_engine,
    _get_message_attachments,
    _list_tool_catalog,
    _load_models_for_engine,
    _load_model_upload_manifests,
    _message_has_context_compression_summary,
    _normalize_request_attachments,
    _normalize_uploaded_file_ids,
    _parse_active_tool_slugs,
    _parse_chat_command_plan,
    _read_json_request_body,
    _remember_active_model,
    _resolve_request_engine_or_response,
    _resolve_tool_servers,
    _selected_tools_include_sandbox,
    _serialize_assistant_header,
    _serialize_message,
    _serialize_tool_call_marker,
    _serialize_tool_result_marker,
    _split_generation_options,
    _stream_chat_response,
    _supported_model_media_kinds,
    _sync_runtime_model_metadata,
    _upload_manifest_file_ids,
    _validate_tool_server_support,
    _with_ollama_placement,
)
from Apps.Data.ollama_presets import (
    activate_ollama_preset,
    create_ollama_preset,
    delete_ollama_preset,
    get_ollama_preset_payload,
    rename_ollama_preset,
    sync_active_ollama_preset,
)
from Apps.Data.lms_presets import (
    activate_lms_preset,
    create_lms_preset,
    delete_lms_preset,
    get_lms_preset_payload,
    rename_lms_preset,
    sync_active_lms_preset,
)
from Apps.Data.openai_presets import (
    activate_openai_preset,
    create_openai_preset,
    delete_openai_preset,
    get_openai_preset_payload,
    normalize_openai_endpoint_url,
    rename_openai_preset,
    sync_active_openai_preset,
)
from Apps.Data.google_genai_presets import (
    activate_google_genai_preset,
    create_google_genai_preset,
    delete_google_genai_preset,
    get_google_genai_preset_payload,
    rename_google_genai_preset,
    sync_active_google_genai_preset,
)
from Apps.Data.models import (
    Chat,
    ChatBranch,
    ChatComposerPreferences,
    ChatGeneration,
    GoogleGenAiPreset,
    LmsPreset,
    Message,
    MessageAttachment,
    MessageAttachmentKind,
    MessageImage,
    OllamaPreset,
    OpenAiPreset,
)
from Apps.UI.chat_export import (
    build_chat_html_document,
    build_chat_json,
    build_chat_markdown,
    export_filename,
)
from Apps.UI import STATIC_CACHE_VERSION, chat_generation
from Tools.system_prompts import is_instant_generation
from Apps.UI.host_theme_bridge import build_host_theme_template_context
from Apps.UI.host_locale_bridge import build_host_locale_template_context
from Services.sandbox_lifecycle import get_sandbox_target
from Services.upload_storage import (
    load_upload_manifest,
    resolve_uploaded_file_host_path,
    save_upload_to_sandbox,
)
from Settings import mcp_json, settings
from Settings import skills as skills_config
from Settings.proxy_policy import is_public_host
from Tools.deep_research import control as deep_research_control
from Tools.deep_research import export as research_export
from Tools.deep_research import service as deep_research_service
from Tools.generative_ui.server import (
    SERVER_ID as WIDGET_SERVER_ID,
    WIDGET_INSTRUCTIONS,
    WidgetTurn,
    latest_widget_entries,
    widget_payload,
)

logger = logging.getLogger(__name__)

# Make the bundled tool packages importable; the path is added once at import time.
TOOLS_PATH = settings.BASE_DIR / "Tools"
if str(TOOLS_PATH) not in sys.path:
    sys.path.insert(0, str(TOOLS_PATH))

# Aliased imports used when saving read results to user_files in the same style as uploads.
import re as _re
import hashlib as _hashlib
import uuid as _uuid

# Direct access to WebSearch read_page for URL attachments.
# Performed for every URL attachment regardless of whether "web_search" tool is enabled in UI.
# When the WebSearch tool cannot be imported, run_read_page is None and the event logger is a no-op.
try:
    _mcp_ws_dir = TOOLS_PATH / "mcp-web-search"
    if str(_mcp_ws_dir) not in sys.path:
        sys.path.insert(0, str(_mcp_ws_dir))
    from core.read.service import run_read_page
    from core.search_io_logger import write_search_io_event
except Exception:
    run_read_page = None
    write_search_io_event = lambda event: None
    logger.warning("WebSearch read_page / io_logger not importable — URL attachments will have limited support")


# Save a read_page result to Tools/user_files the same way search/read_page results are persisted.
# Write the markdown content and a manifest so the result is available like other user/search files.
# Error and warning texts are not saved, and any failure is only logged.
def _save_url_read_result_to_user_files(url: str, content: str) -> None:
    if not content or str(content).lower().startswith(("error", "warning")):
        return
    try:
        from Services.upload_storage import (
            SANDBOX_MODEL_PREFIX,
            USER_UPLOAD_ROOT,
            _manifest_storage_path,
            _safe_scope,
            _write_manifest,
            build_uploaded_file_manifest,
        )
        import json as _json

        # Store the page under a per-URL scope directory with a unique, filesystem-safe file name.
        safe_hash = _re.sub(r"[^a-fA-F0-9]+", "", _hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]) or "url"
        scope = _safe_scope(safe_hash)
        target_dir = USER_UPLOAD_ROOT / scope
        target_dir.mkdir(parents=True, exist_ok=True)

        file_id = _uuid.uuid4().hex
        safe_name = _re.sub(r"[^a-zA-Z0-9._-]", "_", url)[:80] + ".md"
        stored_name = f"{file_id}__{safe_name}"
        file_path = target_dir / stored_name
        file_bytes = content.encode("utf-8")
        file_path.write_bytes(file_bytes)

        # Create the manifest using the same builder as uploads/user files.
        manifest = build_uploaded_file_manifest(
            file_bytes,
            name=safe_name,
            mime="text/markdown",
            sandbox_path=f"{SANDBOX_MODEL_PREFIX}/{scope}/{stored_name}",
            model_supports_vision=False,
            file_id=file_id,
            tool_server_id="web_search",
        )
        _write_manifest(manifest)

        # Augment the manifest with URL source info in the private manifest folder.
        try:
            mpath = _manifest_storage_path(manifest)
            data = _json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else manifest.to_dict()
            data.update({
                "source_url": url,
                "source_kind": "url_attachment_read_page",
                "text_available": True,
                "text_total_chars": len(content),
            })
            mpath.write_text(_json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            # The source info is optional metadata; the file and its base manifest are already saved.
            pass
    except Exception as e:
        logger.warning("Failed to save URL read result to user_files for %s: %s", url, e)


# Favicon resolution helpers

# Normalize one domain string for favicon lookup: return the lower-case ASCII (IDNA) host, or an empty
# string when the value is not a valid public-looking host name (localhost is rejected).
def _normalize_favicon_domain(value: str) -> str:
    raw_value = str(value or "").strip()
    if not raw_value:
        return ""

    if not re.match(r"^https?://", raw_value, flags=re.IGNORECASE):
        raw_value = f"https://{raw_value}"

    parsed = urlparse(raw_value)
    host = (parsed.hostname or "").strip().rstrip(".")
    if not host:
        return ""

    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return ""

    host = host.lower()
    if len(host) > 253 or not re.match(r"^[a-z0-9.-]+$", host):
        return ""
    if host in {"localhost", "localhost.localdomain"}:
        return ""

    return host


# Return whether one favicon URL is safe to fetch.
def _favicon_url_is_safe(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    return is_public_host(parsed.hostname, scheme=parsed.scheme)


# Infer the favicon MIME type from the response header, falling back to the magic bytes of the content.
# Return an empty string when the payload is not a recognized image.
def _favicon_content_type(response: Any, content: bytes) -> str:
    # Trust the Content-Type header when it names an accepted image type.
    content_type = str(response.headers.get("content-type", "") or "").split(";")[0].strip().lower()
    if content_type in FAVICON_IMAGE_TYPES:
        return content_type

    # Sniff the content signature.
    probe = content[:256].lstrip()
    if content.startswith(b"\x00\x00\x01\x00"):
        return "image/x-icon"
    if content.startswith(b"\x89PNG"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if probe.startswith(b"<svg") or b"<svg" in probe[:80]:
        return "image/svg+xml"
    if content.startswith(b"RIFF") and b"WEBP" in content[:16]:
        return "image/webp"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"

    return ""


# Perform one bounded HTTP GET with redirect validation. Redirects are followed manually (at most 5) and
# every target must pass the public-host check; return None for an unsafe URL, a request error or too
# many redirects.
def _favicon_safe_get(session: Any, url: str, *, stream: bool = False) -> Any | None:
    current_url = url
    for _redirect_index in range(5):
        if not _favicon_url_is_safe(current_url):
            return None

        try:
            response = session.get(current_url, timeout=(3, 7), allow_redirects=False, stream=stream)
        except Exception:
            return None

        if response.status_code not in {301, 302, 303, 307, 308}:
            return response

        location = response.headers.get("location", "")
        response.close()
        if not location:
            return None
        current_url = urljoin(current_url, location)

    return None


# Download one favicon candidate when it is within size limits. Return (content type, bytes), or None
# when the request fails, the final URL is unsafe, the body is too large or it is not a known image.
def _fetch_favicon_candidate(session: Any, url: str) -> tuple[str, bytes] | None:
    response = _favicon_safe_get(session, url, stream=True)
    if response is None:
        return None

    try:
        # Reject error statuses and redirects that ended on an unsafe host.
        final_url = str(response.url or url)
        if response.status_code >= 400 or not _favicon_url_is_safe(final_url):
            return None

        # Read the body in chunks and give up as soon as it exceeds the size limit.
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=16384):
            if not chunk:
                continue
            total += len(chunk)
            if total > FAVICON_MAX_BYTES:
                return None
            chunks.append(chunk)

        # Only accept payloads that are recognizable images.
        content = b"".join(chunks)
        content_type = _favicon_content_type(response, content)
        if not content_type:
            return None
        return content_type, content
    except Exception:
        return None
    finally:
        response.close()


# Rank one favicon candidate by rel, size, and format: apple-touch icons and plain icons score highest,
# then SVG, PNG and ICO files, plus the declared pixel width capped at 256.
def _score_favicon_candidate(candidate: dict[str, str]) -> int:
    rel = candidate.get("rel", "")
    sizes = candidate.get("sizes", "")
    href = candidate.get("href", "")
    score = 0

    if "apple-touch-icon" in rel:
        score += 30
    if rel == "icon" or "shortcut icon" in rel:
        score += 25
    if href.lower().endswith(".svg"):
        score += 20
    if href.lower().endswith(".png"):
        score += 15
    if href.lower().endswith(".ico"):
        score += 5

    match = re.search(r"(\d+)x(\d+)", sizes)
    if match:
        score += min(int(match.group(1)), 256)

    return score


# Collect favicon candidates from HTML, manifests, and fallbacks. Return dicts with href, rel and sizes,
# sorted by descending score; the page's own link tags and web manifest icons come first in the HTML,
# and well-known root paths are always appended as last resorts.
def _collect_favicon_candidates(session: Any, base_url: str) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    final_url = base_url

    if not _favicon_url_is_safe(base_url):
        return candidates

    # Fetch the page itself (following safe redirects); a failure only means no HTML candidates.
    try:
        response = _favicon_safe_get(session, base_url)
    except Exception:
        response = None

    if response is not None:
        try:
            final_url = str(response.url or base_url)
            if response.status_code < 400 and _favicon_url_is_safe(final_url):
                html = response.text[:400000]
                if BeautifulSoup is not None:
                    # Icon link tags declared in the HTML head.
                    soup = BeautifulSoup(html, "html.parser")
                    for tag in soup.find_all("link"):
                        rels = tag.get("rel") or []
                        rel = " ".join(rels).lower() if isinstance(rels, list) else str(rels).lower()
                        if any(icon_rel in rel for icon_rel in FAVICON_ICON_RELS):
                            href = tag.get("href")
                            if href:
                                candidates.append({
                                    "href": urljoin(final_url, href),
                                    "rel": rel,
                                    "sizes": str(tag.get("sizes", "") or ""),
                                })

                    # Icons listed in the web app manifest, when the page links one.
                    manifest_tag = soup.find("link", rel=lambda value: value and "manifest" in str(value).lower())
                    manifest_href = manifest_tag.get("href") if manifest_tag else ""
                    if manifest_href:
                        manifest_url = urljoin(final_url, manifest_href)
                        if _favicon_url_is_safe(manifest_url):
                            manifest_response = None
                            try:
                                manifest_response = _favicon_safe_get(session, manifest_url)
                                if manifest_response is None or manifest_response.status_code >= 400:
                                    manifest = {}
                                else:
                                    manifest = manifest_response.json()
                            except Exception:
                                manifest = {}
                            finally:
                                if manifest_response is not None:
                                    manifest_response.close()
                            for icon in manifest.get("icons", []) if isinstance(manifest, dict) else []:
                                src = icon.get("src") if isinstance(icon, dict) else ""
                                if src:
                                    candidates.append({
                                        "href": urljoin(manifest_url, src),
                                        "rel": "manifest-icon",
                                        "sizes": str(icon.get("sizes", "") or ""),
                                    })
        finally:
            response.close()

    # Well-known icon paths on the site origin, tried even when the page offered nothing.
    parsed = urlparse(final_url)
    if parsed.scheme and parsed.netloc:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        for path in FAVICON_ROOT_FALLBACKS:
            candidates.append({"href": urljoin(origin, path), "rel": "root-fallback", "sizes": ""})

    return sorted(candidates, key=_score_favicon_candidate, reverse=True)


# Resolve the best favicon bytes for one domain. Return (content type, bytes) of the first candidate that
# downloads successfully, then the Google and DuckDuckGo favicon services as external fallbacks, or None.
def _resolve_favicon_content(domain: str) -> tuple[str, bytes] | None:
    if requests is None:
        return None
    if not domain or not is_public_host(domain):
        return None

    # One session with browser-like headers is shared by all requests of this lookup.
    base_url = f"https://{domain}/"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ASLM-FaviconResolver/1.0)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/*;q=0.8,*/*;q=0.5",
    }

    with requests.Session() as session:
        session.headers.update(headers)

        # Try the site's own candidates in score order, skipping duplicate URLs.
        seen: set[str] = set()
        for candidate in _collect_favicon_candidates(session, base_url):
            href = candidate.get("href", "")
            if not href or href in seen:
                continue
            seen.add(href)

            resolved = _fetch_favicon_candidate(session, href)
            if resolved:
                return resolved

        # Third-party favicon services as the last resort.
        for fallback_url in (
            f"https://www.google.com/s2/favicons?domain={domain}&sz=128",
            f"https://icons.duckduckgo.com/ip3/{domain}.ico",
        ):
            resolved = _fetch_favicon_candidate(session, fallback_url)
            if resolved:
                return resolved

    return None


# Return the on-disk cache paths (content file, metadata file) for one favicon domain, named by the
# SHA-256 of the domain.
def _favicon_cache_paths(domain: str) -> tuple[Path, Path]:
    key = hashlib.sha256(domain.encode("utf-8")).hexdigest()
    return FAVICON_CACHE_DIR / f"{key}.bin", FAVICON_CACHE_DIR / f"{key}.json"


# Read a cached favicon when the entry is still valid. Return None when it is missing, expired,
# malformed, of an unknown type or larger than the size limit.
def _read_favicon_disk_cache(domain: str, now: float) -> tuple[str, bytes] | None:
    content_path, meta_path = _favicon_cache_paths(domain)
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if float(meta.get("expires_at", 0) or 0) <= now:
            return None
        content_type = str(meta.get("content_type", "") or "").strip()
        if content_type not in FAVICON_IMAGE_TYPES:
            return None
        content = content_path.read_bytes()
    except Exception:
        return None

    if not content or len(content) > FAVICON_MAX_BYTES:
        return None
    return content_type, content


# Persist one favicon payload and its metadata (including the expiry time) to the disk cache. Failures
# are only logged: the cache is an optimization.
def _write_favicon_disk_cache(domain: str, content_type: str, content: bytes, expires_at: float) -> None:
    if not content or len(content) > FAVICON_MAX_BYTES:
        return

    try:
        FAVICON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        content_path, meta_path = _favicon_cache_paths(domain)
        content_path.write_bytes(content)
        meta_path.write_text(
            json.dumps(
                {
                    "domain": domain,
                    "content_type": content_type,
                    "expires_at": expires_at,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        logger.debug("Failed to write favicon disk cache for %s", domain, exc_info=True)


# In-memory favicon cache (domain -> expiry time, content type, bytes) guarded by a re-entrant lock.
_favicon_cache_lock = threading.RLock()
_favicon_cache: dict[str, tuple[float, str, bytes]] = {}

# Disk cache location, entry lifetimes (found: 7 days, not found: 1 hour) and the maximum icon size.
FAVICON_CACHE_DIR = settings.BASE_DIR / "Data" / "favicon_cache"
FAVICON_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
FAVICON_NEGATIVE_CACHE_TTL_SECONDS = 60 * 60
FAVICON_MAX_BYTES = 384 * 1024

# Image MIME types accepted as a favicon.
FAVICON_IMAGE_TYPES = {
    "image/x-icon",
    "image/vnd.microsoft.icon",
    "image/png",
    "image/jpeg",
    "image/svg+xml",
    "image/webp",
    "image/gif",
}

# Link rel values that mark a page's favicon link tag.
FAVICON_ICON_RELS = {
    "icon",
    "shortcut icon",
    "apple-touch-icon",
    "apple-touch-icon-precomposed",
    "mask-icon",
    "fluid-icon",
}

# Well-known icon paths tried on the site origin when the page declares no usable icon.
FAVICON_ROOT_FALLBACKS = (
    "/favicon.ico",
    "/favicon.png",
    "/apple-touch-icon.png",
    "/apple-touch-icon-precomposed.png",
)


# Build the template context shared by the chat pages: engine, supported engines, chats,
# cache version and the host theme and locale values.
def _build_base_context() -> dict[str, Any]:
    runtime_settings = _build_runtime_settings_payload()
    base = {
        "llm_engine": runtime_settings["llm-engine"],
        "models": [],
        "engine_options": runtime_settings["engine_options"],
        "runtime_settings": runtime_settings,
        "chat_composer_preferences": _chat_composer_preferences_payload(),
        "chats": Chat.objects.all(),
        "static_cache_version": STATIC_CACHE_VERSION,
    }
    base.update(build_host_theme_template_context())
    base.update(build_host_locale_template_context())
    return base


# Build the runtime settings payload of the UI: the runtime engine settings completed with the active
# engine, its URL, whether it has an API key and the supported engines.
def _build_runtime_settings_payload() -> dict[str, Any]:
    runtime_settings = settings.get_runtime_engine_settings()
    active_engine = _get_active_engine(runtime_settings.get("llm-engine"))
    runtime_settings["llm-engine"] = active_engine
    runtime_settings["active_url"] = runtime_settings["engine_urls"].get(active_engine, "")
    engine_api_keys = runtime_settings.get("engine_api_keys", {})
    runtime_settings["active_has_api_key"] = bool(
        engine_api_keys.get(active_engine, runtime_settings.get("active_has_api_key", False))
    )
    runtime_settings["engine_options"] = settings.get_supported_engines()
    return runtime_settings


# Build a chat title from the first 30 characters of the message, or a localized placeholder title for
# an attachment-only or empty request.
def _build_chat_title(message: str, has_attachments: bool) -> str:
    from Apps.UI.locale_catalog import translate

    if message:
        return message[:30] + ("..." if len(message) > 30 else "")
    if has_attachments:
        return translate("chat.attachmentChat")
    return translate("chat.newChat")


# Resolve the chat instance: create a new chat when no id is given, otherwise load it and raise
# LookupError when it does not exist.
def _resolve_chat(chat_id: str, user_message: str, attachments: list[dict[str, Any]]) -> Chat:
    if not chat_id:
        return Chat.objects.create(title=_build_chat_title(user_message, bool(attachments)))

    try:
        return Chat.objects.get(id=chat_id)
    except Chat.DoesNotExist as exc:
        raise LookupError("Chat not found") from exc


# Save the normalized attachments of a request as MessageAttachment rows of the message.
def _store_message_attachments(message_record: Message, attachments: list[dict[str, Any]]) -> None:
    for attachment in attachments:
        MessageAttachment.objects.create(
            message=message_record,
            kind=attachment["kind"],
            name=attachment["name"],
            mime_type=attachment["mime_type"],
            data=attachment["data"],
            size_bytes=int(attachment.get("size_bytes") or 0),
            order=int(attachment.get("order") or 0),
        )


# Last page memory

# Path of the last page shown in the WebView during this server process, guarded by a lock.
_last_page_lock = threading.RLock()
_last_page_path = ""


# Normalize a supported UI page path ("/" or "/chat/<uuid>/") and return it, or None for other paths.
def _normalize_last_page_path(value: Any) -> str | None:
    path = str(value or "").strip()
    if path == "/":
        return "/"

    match = re.fullmatch(r"/chat/([^/]+)/", path)
    if not match:
        return None

    try:
        chat_id = uuid.UUID(match.group(1))
    except ValueError:
        return None
    return f"/chat/{chat_id}/"


# Return the page path remembered for this server process.
def _get_last_page_path() -> str:
    with _last_page_lock:
        return _last_page_path


# Store the page path shown in the WebView for this server process.
def _set_last_page_path(path: str) -> None:
    global _last_page_path
    with _last_page_lock:
        _last_page_path = path


# Return the chat id encoded in a remembered chat page path, or an empty string for other values.
def _last_page_chat_id(path: str) -> str:
    match = re.fullmatch(r"/chat/([^/]+)/", path)
    return match.group(1) if match else ""


# Chat page views

# Render the main chat page, preloading the chat remembered for this server process.
class MainView(TemplateView):
    template_name = "main/main.html"

    # Build the main page context.
    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        context = super().get_context_data(**kwargs)
        context.update(_build_base_context())

        # Only chat pages are stored, so the remembered path identifies the chat to reopen.
        chat_id = _last_page_chat_id(_get_last_page_path())
        if chat_id:
            context["preload_chat_id"] = chat_id
        return context


# Remember the page path shown by the WebView for this server process.
def last_page_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    path = _normalize_last_page_path(data.get("path"))
    if path is None:
        return JsonResponse({"error": "Unsupported page path"}, status=400)

    _set_last_page_path(path)
    return JsonResponse({"ok": True})


# Chat session APIs

# Store uploaded files and return UI-facing file cards. A file that fails to store is reported as an
# error card instead of failing the whole request.
def upload_files_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    uploaded_files = request.FILES.getlist("files") or request.FILES.getlist("file")
    if not uploaded_files:
        return JsonResponse({"error": "No files uploaded"}, status=400)

    # Read the upload options: the storage scope, vision support and the tool servers that get the files
    # (a form list, or a JSON array in a single field).
    scope = request.POST.get("chat_id") or request.POST.get("scope") or "pending"
    model_supports_vision = str(request.POST.get("supports_vision", "")).lower() in {"1", "true", "yes"}
    pasted = str(request.POST.get("pasted", "")).lower() in {"1", "true", "yes"}
    tool_server_ids = request.POST.getlist("tool_server_ids")
    if not tool_server_ids:
        raw_tool_server_ids = str(request.POST.get("tool_server_ids") or "").strip()
        if raw_tool_server_ids.startswith("["):
            try:
                parsed_tool_server_ids = json.loads(raw_tool_server_ids)
            except json.JSONDecodeError:
                parsed_tool_server_ids = []
            if isinstance(parsed_tool_server_ids, list):
                tool_server_ids = [str(item) for item in parsed_tool_server_ids if str(item).strip()]

    # Save each file to the sandbox storage, collecting its public card or an error card.
    public_files: list[dict[str, Any]] = []
    for uploaded_file in uploaded_files:
        try:
            _manifest, public_payload = save_upload_to_sandbox(
                uploaded_file,
                scope=scope,
                model_supports_vision=model_supports_vision,
                tool_server_ids=tool_server_ids,
                pasted=pasted,
            )
            public_files.append(public_payload)
        except Exception as exc:
            logger.exception("Failed to store uploaded file")
            public_files.append({
                "file_id": "",
                "name": str(getattr(uploaded_file, "name", "") or "uploaded-file"),
                "size_bytes": int(getattr(uploaded_file, "size", 0) or 0),
                "status": "error",
                "display_kind": "file",
                "type_label": "Upload failed",
                "error": str(exc),
            })

    return JsonResponse({"files": public_files})


# Build a non-empty Deep Research topic and preserve attached model context. Return the topic and the
# user message entry (with attachments and uploaded files applied) that the research run receives.
def _build_deep_research_request_message(
    user_message: str,
    attachments: list[dict[str, Any]],
    upload_manifests: list[dict[str, Any]],
    *,
    engine: str,
    model_info_payload: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    # Without a typed message, the topic falls back to the names of the attached files.
    attachment_names = [
        str(item.get("name") or "").strip()
        for item in [*(attachments or []), *(upload_manifests or [])]
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    attachment_names = list(dict.fromkeys(attachment_names))
    topic = str(user_message or "").strip()
    if not topic:
        listed_names = ", ".join(attachment_names[:6])
        topic = (
            f"Research the user-provided attachments: {listed_names}."
            if listed_names
            else "Research the user-provided attachments."
        )

    # Attach images and uploaded files to the user entry, limited to what the model supports.
    request_message: dict[str, Any] = {"role": "user", "content": topic}
    request_message = _apply_attachments_to_llm_entry(request_message, attachments or [])
    request_message = _apply_uploaded_file_manifests_to_llm_entry(
        request_message,
        upload_manifests or [],
        supported_media_kinds=_supported_model_media_kinds(engine, model_info_payload),
    )
    return topic, request_message


# Stream a first-class Deep Research run without routing the request through the
# parent model's tool-selection loop. Yield a tool-call marker first, then a tool-result marker and the
# final visible text; the assistant message is persisted in a pending state before the (blocking) run
# starts and completed afterwards. A failed run is reported as a "failed" result instead of raising.
def _stream_deep_research_response(
    *,
    chat: Chat,
    assistant_message_record: Message,
    prepared_research: dict[str, Any],
    engine: str,
    model_name: str,
    request_message: dict[str, Any] | None = None,
    ollama_placement_options: dict[str, Any] | None = None,
    job: chat_generation.ChatJob | None = None,
):
    # Describe the research as a synthetic tool call so the UI renders it like any other tool card.
    arguments = dict(prepared_research.get("arguments") or {})
    initial_ui = dict(prepared_research.get("tool_ui") or {})
    alias = "research__deep_research"
    call_id = f"research-{uuid.uuid4().hex}"
    call_entry = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": alias, "arguments": arguments},
            }
        ],
    }

    # Persist the pending artifact before the blocking orchestrator begins so a
    # reload can reconstruct the card and continue polling the durable session.
    if job is not None:
        job.save_research_checkpoint(str(arguments.get("session_id") or ""), [call_entry])
    else:
        assistant_message_record.llm_transcript = [call_entry]
        assistant_message_record.save(update_fields=["llm_transcript"])
        Chat.objects.filter(pk=chat.pk).update(updated_at=timezone.now())
    yield _serialize_tool_call_marker(
        {
            "alias": alias,
            "server_id": "research",
            "server_name": "Deep Research",
            "tool_id": "deep_research",
            "tool_name": "Deep Research",
            "arguments": arguments,
            "tool_ui": initial_ui,
        }
    )

    # Run the research to completion; on failure, build a failed result that keeps any saved session state.
    if job is not None and job.cancelled.is_set():
        if job.research_session_id:
            deep_research_control.update_state(
                job.research_session_id, status="cancelled", phase="done", can_stop=False,
            )
        return
    result: dict[str, Any]
    try:
        result = deep_research_service.run_research(
            arguments,
            {
                "chat_id": str(chat.id),
                "engine": engine,
                "model_name": model_name,
                "request_message": dict(request_message or {}),
                "ollama_placement_options": ollama_placement_options or {},
            },
        )
        if not isinstance(result, dict):
            raise RuntimeError("Deep Research returned an invalid result.")
    except Exception as exc:
        logger.exception("First-class Deep Research failed")
        session_id = str(arguments.get("session_id") or "")
        snapshot = deep_research_control.read_state(session_id) if session_id else {}
        public_error = str((snapshot or {}).get("error") or exc).strip()
        result = {
            "model_context": public_error,
            "report": "",
            "sources": [],
            "ui": {
                **initial_ui,
                **(snapshot if isinstance(snapshot, dict) else {}),
                "kind": "deep_research",
                "status": "failed",
                "error": public_error,
                "can_approve": False,
                "can_edit": False,
                "can_stop": False,
            },
        }

    # Emit the tool result and record it in the transcript.
    tool_ui = result.get("ui") if isinstance(result.get("ui"), dict) else initial_ui
    model_context = str(result.get("model_context") or result.get("report") or "").strip()
    tool_entry = {
        "role": "tool",
        "tool_call_id": call_id,
        "alias": alias,
        "server_id": "research",
        "server_name": "Deep Research",
        "tool_id": "deep_research",
        "tool_name": "Deep Research",
        "content": model_context,
        "structured_content": result,
        "tool_ui": tool_ui,
    }
    yield _serialize_tool_result_marker(
        alias,
        model_context,
        tool_ui=tool_ui,
        structured_content=result,
    )

    # Finish the message with a short visible line that depends on the research status.
    status = str(tool_ui.get("status") or "").strip().lower()
    ready_text = "Your research is ready" if status in {"completed", "partial"} else "Research could not be completed"
    visible_entry = {"role": "assistant", "content": ready_text}
    transcript = [call_entry, tool_entry, visible_entry]
    if job is None:
        assistant_message_record.content = ready_text
        assistant_message_record.llm_transcript = transcript
        assistant_message_record.save(update_fields=["content", "llm_transcript"])
        Chat.objects.filter(pk=chat.pk).update(updated_at=timezone.now())
    else:
        job.result = ready_text, transcript
        if status == "cancelled":
            job.cancelled.set()
        elif status not in {"completed", "partial"}:
            job.error = str(tool_ui.get("error") or model_context or ready_text)
    yield f"\n{ready_text}"


# Read saved composer defaults, accept a UI submission, or serve the original plain-text stream.
def chat_api(request):
    if request.method == "GET":
        return JsonResponse(_chat_composer_preferences_payload())
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        engine, engine_error = _resolve_request_engine_or_response(request, data)
        if engine_error is not None:
            return engine_error
        if "request_id" in data:
            return _submit_chat_generation(data, engine)
        return _prepare_chat_response(data, engine)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Unhandled exception in chat_api")
        return JsonResponse({"error": str(exc)}, status=500)


# Serialize a durable generation for acknowledgements, history and terminal stream events.
def _generation_payload(record: ChatGeneration) -> dict[str, Any]:
    return {
        "id": str(record.pk),
        "user_message_id": record.user_message_id,
        "assistant_message_id": record.assistant_message_id,
        "status": record.status,
        "error": record.error,
    }


# Return the committed chat and turn IDs even if the submitting page missed its first acknowledgement.
def _generation_ack(record: ChatGeneration) -> dict[str, Any]:
    chat = record.user_message.chat
    return {
        "chat_id": str(chat.pk),
        "title": chat.title,
        "generation": _generation_payload(record),
        "assistant": _serialize_assistant_header(record.assistant_message),
    }


# Commit a UI turn and its reply placeholder before any network-bound preparation starts.
def _submit_chat_generation(data: dict[str, Any], engine: str, *, regenerate_chat_id=None) -> JsonResponse:
    generation_id = uuid.UUID(str(data.get("request_id") or ""))
    regenerate = regenerate_chat_id is not None
    chat_id = str(regenerate_chat_id or data.get("chat_id") or "").strip()
    message = str(data.get("message") or "")
    attachments = [] if regenerate else _normalize_request_attachments(data)
    upload_ids = _normalize_uploaded_file_ids(data)
    upload_entry = _build_uploaded_file_context_entry(upload_ids)

    with chat_generation.submission_lock, transaction.atomic():
        existing = ChatGeneration.objects.filter(pk=generation_id).first()
        if existing is not None:
            if chat_id and chat_id != str(existing.user_message.chat_id):
                return JsonResponse({"error": "Request belongs to another chat"}, status=409)
            transaction.on_commit(
                lambda: _set_last_page_path(f"/chat/{existing.user_message.chat_id}/")
            )
            return JsonResponse(_generation_ack(existing), status=202)

        if not regenerate and not message and not attachments and not upload_ids:
            raise ValueError("Missing message or attachments")
        try:
            chat = _resolve_chat(chat_id, message, attachments or upload_ids)
        except LookupError as exc:
            return JsonResponse({"error": str(exc)}, status=404)

        # A regeneration replaces the selected continuation rather than adding a second user message.
        if regenerate:
            if _chat_has_pending_generation(chat):
                return JsonResponse({"error": "This chat has an active generation"}, status=409)
            messages = chat.messages.filter(role="user")
            target_id = data.get("user_message_id")
            user_message = messages.filter(pk=target_id).first() if target_id else messages.order_by("id").last()
            if user_message is None:
                raise ValueError("No user message to regenerate")
            chat.messages.filter(
                Q(created_at__gt=user_message.created_at)
                | Q(created_at=user_message.created_at, id__gt=user_message.id)
            ).delete()
        else:
            user_message = Message.objects.create(
                chat=chat, role="user", content=message, llm_transcript=[upload_entry] if upload_entry else [],
            )
            _store_message_attachments(user_message, attachments)

        # Reserve the assistant's position now so queued turns keep their chronological order.
        assistant = Message.objects.create(
            chat=chat, role="assistant", content="", engine_id=engine,
            model_name=str(data.get("model") or "").strip(),
        )
        record = ChatGeneration.objects.create(
            id=generation_id, user_message=user_message, assistant_message=assistant,
        )

        # Record the submitted selection with the accepted turn, including an explicit empty selection.
        if "active_tool_server_ids" in data:
            selection = _normalize_tool_selection(data["active_tool_server_ids"])
            ChatComposerPreferences.objects.update_or_create(pk=1, defaults={"last_used_tool_server_ids": selection})
            if not chat_id:
                chat.active_tool_slug = json.dumps(selection, ensure_ascii=False)
                chat.save(update_fields=["active_tool_slug"])
        Chat.objects.filter(pk=chat.pk).update(updated_at=timezone.now())

        # Full inline attachment payloads already live on the message rows.
        options = {key: value for key, value in data.items() if key not in {"attachments", "images", "message"}}
        options["new_chat"] = not chat_id

        # Reuse the saved request and references if the page closes before the worker starts.
        def run(job: chat_generation.ChatJob):
            return _prepare_chat_response(options, engine, job=job, regenerate=regenerate)

        transaction.on_commit(lambda: chat_generation.enqueue(record, engine, run))
        transaction.on_commit(lambda: _set_last_page_path(f"/chat/{chat.pk}/"))
        return JsonResponse(_generation_ack(record), status=202)


# Return whether a chat has any accepted turns that could still modify its transcript.
def _chat_has_pending_generation(chat: Chat) -> bool:
    return ChatGeneration.objects.filter(
        user_message__chat=chat, status__in=chat_generation.ACTIVE_STATUSES,
    ).exists()


# Read or explicitly cancel one accepted turn by its submission ID.
def chat_generation_api(request, generation_id):
    if request.method not in {"GET", "DELETE"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)
    record = ChatGeneration.objects.filter(pk=generation_id).first()
    if record is None:
        return JsonResponse({"error": "Generation not found"}, status=404)
    if request.method == "DELETE":
        chat_generation.cancel(record)
        record.refresh_from_db(fields=["status", "error"])
    return JsonResponse(_generation_ack(record))


# Stream progress for one accepted turn without owning execution of the model.
def chat_generation_events_api(request, generation_id):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)
    try:
        cursor = max(0, int(request.GET.get("after", "0")))
    except ValueError:
        return JsonResponse({"error": "Invalid generation cursor"}, status=400)
    if not ChatGeneration.objects.filter(pk=generation_id).exists():
        return JsonResponse({"error": "Generation not found"}, status=404)

    # Read a final database snapshot even when the answer finishes between reload and subscription.
    def events():
        job = chat_generation.find_job(generation_id)
        if job is not None:
            previous_model = None
            for event in job.events(cursor):
                if event["status"] in chat_generation.ACTIVE_STATUSES:
                    assistant = job.record.assistant_message
                    if assistant.model_name != previous_model:
                        header = _serialize_assistant_header(assistant)
                        event["assistant"] = header
                        previous_model = header["model"]
                    yield chat_generation.encode_event(event)

        record = ChatGeneration.objects.select_related("assistant_message", "user_message__chat").filter(
            pk=generation_id,
        ).first()
        if record is None:
            yield chat_generation.encode_event({"status": chat_generation.Status.CANCELLED, "removed": True})
        elif record.status not in chat_generation.ACTIVE_STATUSES:
            yield chat_generation.encode_event({
                **_generation_ack(record),
                "status": record.status,
                "message": _serialize_message(record.assistant_message, include_attachment_data=False),
            })

    response = StreamingHttpResponse(events(), content_type="application/x-ndjson; charset=utf-8")
    response["Cache-Control"] = "no-store"
    return response


# Restart from a compressed context inside the same accepted turn, even without subscribers.
def _stream_accepted_response(job: chat_generation.ChatJob, generate_kwargs, stream_args):
    generation_id = job.record.pk.hex
    if job.cancelled.is_set():
        return
    yield from _stream_chat_response(job.engine, generate_kwargs, generation_id, **stream_args, job=job)
    if not job.compression or job.cancelled.is_set():
        return

    # The summary already contains the earlier turns and draft context. Retain the current user request.
    messages = []
    if stream_args["system_prompt"]:
        messages.append({"role": "system", "content": stream_args["system_prompt"]})
    messages.append({"role": "system", "content": job.compression["content"]})
    stream_args["compression_event"] = job.compression
    widgets = latest_widget_entries(job.result[1] if job.result else [])
    stream_args["preserved_widgets"] = widgets
    if widgets:
        available = [widget_payload(entry) for entry in widgets]
        labels = [f"{widget['title']} (ID {widget['id']})" for widget in available]
        messages.append({"role": "system", "content": "Widgets already created in this reply: " + ", ".join(labels)})
    messages.append(generate_kwargs["messages"][-1])
    generate_kwargs["messages"] = messages
    job.replace_draft()
    yield from _stream_chat_response(job.engine, generate_kwargs, generation_id, **stream_args, job=job)


# Prepare the accepted turn for the engine, sharing the generation path with plain-text clients.
def _prepare_chat_response(
    data: dict[str, Any],
    engine: str,
    *,
    job: chat_generation.ChatJob | None = None,
    regenerate: bool = False,
):
    # Resolve the original user message and the model selection before tool processing.
    record = job.record if job is not None else None
    chat_id = str(record.user_message.chat_id) if record is not None else str(data.get("chat_id") or "").strip()
    is_new_chat = bool(data.get("new_chat")) if record is not None else not chat_id
    user_message = record.user_message.content if record is not None else str(data.get("message") or "")
    attachments = (
        _get_message_attachments(record.user_message, include_data=False)
        if record is not None
        else _normalize_request_attachments(data)
    )
    uploaded_file_ids = (
        _extract_uploaded_file_ids_from_message(record.user_message)
        if regenerate else _normalize_uploaded_file_ids(data)
    )
    deep_research_requested = data.get("deep_research") is True
    model_name = str(data.get("model") or "").strip()
    options = data.get("options", {}) or {}
    if job is not None and not model_name:
        model_name = next(iter(_load_models_for_engine(engine)), "")
        if not model_name:
            raise ValueError(f"No models available for {engine}.")
        Message.objects.filter(pk=record.assistant_message_id).update(model_name=model_name)
        record.assistant_message.model_name = model_name

    # Collect the requested tool server ids; Deep Research is a separate flag, not a tool server.
    # Slash commands in the message may select further tools in the command plan below.
    raw_tool_ids = data.get("tool_server_ids") or data.get("tool_server_id") or data.get("tool_id") or []
    if isinstance(raw_tool_ids, str):
        raw_tool_ids = [raw_tool_ids] if raw_tool_ids.strip() else []
    tool_server_ids = [
        str(s).strip()
        for s in raw_tool_ids
        if str(s).strip() and str(s).strip().lower() != "deep_research"
    ]
    command_plan = _parse_chat_command_plan(
        user_message,
        tool_server_ids,
        is_known_tool_id=lambda tool_id: (
            str(tool_id or "").strip().lower() != "deep_research"
            and tool_registry.get_server(tool_id, engine=engine, model_name=model_name) is not None
        ),
    )

    # The stored message keeps the raw slash commands the user typed; the model
    # receives the command_plan.message variant with inline command markers.
    user_message = str(user_message or "")
    llm_user_message = command_plan.message

    # Reject requests without a model or without any content.
    if not model_name:
        raise ValueError("Missing model parameter")
    if not user_message and not attachments and not uploaded_file_ids:
        raise ValueError("Missing message or attachments")

    # Remember the model, resolve the selected tool servers and refresh the model capabilities.
    _remember_active_model(engine, model_name)
    selected_tool_servers = _resolve_tool_servers(
        engine,
        model_name,
        command_plan.tool_server_ids,
    )
    model_info_payload = _build_model_info_payload(engine, model_name, allow_fallback=True)
    options, model_info_payload = _with_ollama_placement(engine, options, model_info_payload)
    _sync_runtime_model_metadata(
        engine,
        model_name,
        model_info_payload,
        source="generation",
        route="/api/chat/",
    )

    # Refuse image attachments only when the model is explicitly known not to support vision.
    has_image_attachments = any(
        attachment.get("kind") == MessageAttachmentKind.IMAGE
        for attachment in attachments
        if isinstance(attachment, dict)
    )
    vision_supported = bool(model_info_payload.get("supports_vision", False))
    vision_source = str(model_info_payload.get("supports_vision_source") or "").strip().lower()
    if has_image_attachments and not vision_supported and vision_source == "explicit_false":
        raise ValueError(f"Model '{model_name}' does not support image input on '{engine}'. Choose a vision-capable model.")

    # Check that the model supports the chosen tools, then load uploaded files and generation options.
    _validate_tool_server_support(
        engine,
        model_name,
        [server["id"] for server in selected_tool_servers],
        payload=model_info_payload,
    )
    sandbox_enabled = _selected_tools_include_sandbox(selected_tool_servers)
    upload_manifests = _load_model_upload_manifests(uploaded_file_ids, sandbox_enabled=sandbox_enabled)
    think_value, think_level_value, clean_options = _split_generation_options(
        options,
        think_param_name=str(model_info_payload.get("think_param_name", "think") or "think"),
        think_level_param_name=str(model_info_payload.get("think_level_param_name", "think_level") or "think_level"),
    )
    instant_mode = is_instant_generation(think_value, think_level_value)

    persisted_upload_file_ids = _upload_manifest_file_ids(upload_manifests)
    upload_context_entry = _build_uploaded_file_context_entry(persisted_upload_file_ids)

    # Reuse the existing chat when provided, otherwise create a new one.
    try:
        chat = record.user_message.chat if record is not None else _resolve_chat(
            chat_id, user_message, attachments or upload_manifests,
        )
    except LookupError as exc:
        return JsonResponse({"error": str(exc)}, status=404)

    first_turn = (
        not chat.messages.filter(role="user", id__lt=record.user_message_id).exists()
        if record is not None else _chat_is_first_user_turn(chat)
    )

    # Compose the system prompt with the skills baseline (first turn only) and the command directives.
    system_prompt = _compose_system_prompt(
        data.get("system_prompt", ""),
        include_skills_baseline=first_turn and not regenerate,
        forced_skill_names=command_plan.forced_skill_names,
        instant_mode=instant_mode,
    )
    system_prompt = _append_command_directives_to_system_prompt(
        system_prompt,
        _command_directives_for_mode(command_plan, instant_mode=instant_mode),
    )

    # Older callers restore the last used tools. The composer saves its own choices independently.
    if "active_tool_server_ids" not in data:
        active_slug = json.dumps([s["id"] for s in selected_tool_servers], ensure_ascii=False)
        if chat.active_tool_slug != active_slug:
            chat.active_tool_slug = active_slug
            chat.save(update_fields=["active_tool_slug", "updated_at"])

    # Use the rows committed by the submission, or create them for the plain-text endpoint.
    user_message_record = record.user_message if record is not None else Message.objects.create(
        chat=chat, role="user", content=user_message,
        llm_transcript=[upload_context_entry] if upload_context_entry else [],
    )
    if record is None:
        _store_message_attachments(user_message_record, attachments)
        Chat.objects.filter(pk=chat.pk).update(updated_at=timezone.now())
    elif job.cancelled.is_set():
        return iter(())

    # Replace the provisional title only if it still belongs to the first user turn.
    if is_new_chat and settings.get("generate-chat-titles", True):
        previous_title = chat.title
        try:
            generated_title = llm_api.generate_chat_title(
                engine, model_name, llm_user_message or user_message, model_info_payload,
            )
        except Exception:
            logger.exception("Failed to generate a title for chat %s", chat.pk)
        else:
            if generated_title and Chat.objects.filter(pk=chat.pk, title=previous_title).update(title=generated_title):
                chat.title = generated_title
    if job is not None and job.cancelled.is_set():
        return iter(())

    # URL attachments: fetch page content via WebSearch read_page (always, even if tool not selected).
    # This runs AFTER the user message is persisted but BEFORE we build LLM history / call the model.
    # Uses built-in search IO logging and saves result to Tools/user_files like the search tool itself.
    # The markdown is stored in extracted_text so prompt builders pick it up.
    url_atts = [a for a in (attachments or []) if isinstance(a, dict) and (str(a.get("kind") or "").lower() == "url" or a.get("url"))]
    if url_atts and not regenerate:
        for ua in url_atts:
            if job is not None and job.cancelled.is_set():
                return iter(())
            u = str(ua.get("url") or ua.get("name") or "").strip()
            if not u:
                continue
            write_search_io_event({
                "layer": "url_attachment",
                "phase": "read_page.request",
                "tool_id": "read_page",
                "url": u,
            })
            started = time.perf_counter()
            content = ""
            try:
                # Call via the MCP tool worker (like the search tool itself does).
                # This ensures correct python env, deps (selectolax etc), browser daemon, and built-in logging.
                server_file = TOOLS_PATH / "mcp-web-search" / "mcp-server.py"
                worker_payload = {
                    "tool_id": "read_page",
                    "arguments": {"url": u},
                    "context": {"chat_id": str(chat.id) if chat else ""},
                }

                # Prefer the persistent worker session; fall back to a one-shot worker process.
                try:
                    from API.mcp import _get_worker_session
                    session = _get_worker_session(server_file)
                    envelope = session.request(
                        "call",
                        worker_payload,
                        timeout_s=60,
                    )
                except Exception as worker_exc:
                    logger.warning("Persistent worker call failed for read_page, falling back to one-shot: %s", worker_exc)

                    # Fallback one-shot using the worker script.
                    python_path = None
                    try:
                        from API.mcp import _get_worker_python
                        python_path = _get_worker_python(server_file)
                    except Exception:
                        # Without a dedicated worker interpreter the current one is used below.
                        pass
                    if python_path is None:
                        python_path = sys.executable
                    import subprocess, json as _json
                    req = _json.dumps(worker_payload, ensure_ascii=False)
                    res = subprocess.run(
                        [str(python_path), str(TOOLS_PATH.parent / "Services" / "tool_worker.py"), "call", str(server_file)],
                        input=req,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        cwd=str(server_file.parent),
                        env=tool_registry._venv_subprocess_env(Path(python_path)),
                        timeout=60,
                        check=False,
                    )

                    # The worker prints log lines and then one JSON envelope: take the last valid JSON line.
                    stdout = (res.stdout or "").strip()
                    envelope = None
                    for line in reversed(stdout.splitlines()):
                        try:
                            envelope = _json.loads(line)
                            break
                        except Exception:
                            # Not a JSON line (log output); keep looking further up.
                            continue
                    if not isinstance(envelope, dict) or not envelope.get("ok"):
                        raise RuntimeError(f"Worker failed: {stdout[:300]} {res.stderr[:300]}")
                    envelope = envelope.get("result") or envelope

                # Extract content from the read_page payload (same shape as mcp-server _call_read_page).
                if isinstance(envelope, dict):
                    if "model_context" in envelope:
                        content = envelope.get("model_context") or ""
                    elif "result" in envelope and isinstance(envelope["result"], dict):
                        content = envelope["result"].get("model_context") or ""
                    else:
                        content = str(envelope)
                else:
                    content = str(envelope)

                # Log the result to the search IO log and to the tool IO log.
                elapsed = time.perf_counter() - started
                write_search_io_event({
                    "layer": "url_attachment",
                    "phase": "read_page.result",
                    "tool_id": "read_page",
                    "url": u,
                    "result": {"model_context": (content or "")[:2000]},
                    "elapsed_seconds": elapsed,
                })
                try:
                    from API.mcp import log_search_tool_io
                    log_search_tool_io(
                        phase="result",
                        tool_event={"tool_id": "read_page", "tool_name": "Read Page (URL attachment)"},
                        arguments={"url": u},
                        result=(content or "")[:1000],
                        elapsed_seconds=elapsed,
                    )
                except Exception:
                    # Tool IO logging is diagnostic only and must not fail the attachment read.
                    pass

                # Save the result to Tools/user_files like the search tool itself does for read_page results.
                try:
                    _save_url_read_result_to_user_files(u, content)
                except Exception as save_exc:
                    logger.warning("Failed to persist read_page result to user_files for %s: %s", u, save_exc)

                # Update the DB attachment so it gets injected into the prompt context via extracted_text.
                MessageAttachment.objects.filter(
                    message=user_message_record,
                    name=u,
                    kind="url",
                ).update(extracted_text=content or "", extracted_text_ready=True)
            except Exception as exc:
                # Report the failure to the model as the attachment's text instead of failing the request.
                logger.warning("Failed to read_page for URL attachment %s: %s", u, exc)
                write_search_io_event({
                    "layer": "url_attachment",
                    "phase": "read_page.error",
                    "tool_id": "read_page",
                    "url": u,
                    "error": str(exc),
                })
                try:
                    MessageAttachment.objects.filter(message=user_message_record, name=u, kind="url").update(
                        extracted_text=f"Error: could not fetch page content: {exc}", extracted_text_ready=True
                    )
                except Exception:
                    # Recording the error text is best effort; the failure is already logged above.
                    pass

    # Pre-create the assistant row so the client knows its ID up front
    # and can target it for delete/regenerate without waiting for reload.
    assistant_message_record = record.assistant_message if record is not None else Message.objects.create(
        chat=chat,
        role="assistant",
        content="",
        llm_transcript=[],
        engine_id=engine,
        model_name=model_name,
    )

    if job is not None and job.cancelled.is_set():
        return iter(())
    generation_id = record.pk.hex if record is not None else uuid.uuid4().hex

    # Deep Research bypasses the normal tool loop: it streams a dedicated research run instead.
    if deep_research_requested:
        current_attachments = _get_message_attachments(user_message_record)
        research_topic, research_request_message = _build_deep_research_request_message(
            llm_user_message or user_message,
            current_attachments,
            upload_manifests or [],
            engine=engine,
            model_info_payload=model_info_payload,
        )
        prepared_research = deep_research_service.prepare_research(
            research_topic,
            instructions=str(data.get("deep_research_instructions") or ""),
            max_rounds=data.get("deep_research_max_rounds") or 6,
        )

        session_id = str(prepared_research.get("arguments", {}).get("session_id") or "")
        stream = _stream_deep_research_response(
            chat=chat,
            assistant_message_record=assistant_message_record,
            prepared_research=prepared_research,
            engine=engine,
            model_name=model_name,
            request_message=research_request_message,
            ollama_placement_options=model_info_payload.get("ollama_placement_options"),
            job=job,
        )
        if job is not None:
            return stream

        response = StreamingHttpResponse(stream, content_type="text/plain; charset=utf-8")
        response["X-Chat-ID"] = str(chat.id)
        if is_new_chat:
            response["X-Chat-Title"] = quote(str(chat.title), safe="")
        response["X-LLM-Engine"] = engine
        response["X-User-Message-ID"] = str(user_message_record.id)
        response["X-Assistant-Message-ID"] = str(assistant_message_record.id)
        response["X-Generation-ID"] = generation_id
        response["X-Deep-Research-Session-ID"] = session_id
        return response

    # Offer widgets alongside selected tools unless a command restricts the available functions.
    external_tool_context = {}
    _apply_command_tool_context(external_tool_context, command_plan, instant_mode=instant_mode)
    generation_tools = selected_tool_servers
    if model_info_payload.get("supports_tool_calling") and not external_tool_context.get("allowed_tool_aliases"):
        generation_tools = [{"id": WIDGET_SERVER_ID}, *selected_tool_servers]
        # Keep widget revisions and quotas if context compression restarts the adapter loop.
        external_tool_context["widget_turn"] = WidgetTurn()
        system_prompt = f"{system_prompt}\n\n{WIDGET_INSTRUCTIONS}".strip()

    # Rebuild the message history expected by the selected backend.
    llm_messages, compression_event = _build_chat_history(
        chat,
        user_message_record,
        llm_user_message,
        system_prompt,
        engine,
        model_name,
        model_info_payload,
        upload_manifests,
        sandbox_enabled=sandbox_enabled,
        limit_to_prior_turns=job is not None,
    )

    # Build the final generation payload for the adapter layer.
    generate_kwargs = _build_generate_kwargs(
        engine,
        model_name,
        llm_messages,
        think_value,
        think_level_value,
        clean_options,
        str(chat.id),
        generation_tools,
        think_param_name=str(model_info_payload.get("think_param_name", "think") or "think"),
        think_level_param_name=str(model_info_payload.get("think_level_param_name", "think_level") or "think_level"),
        think_request_style=str(model_info_payload.get("think_request_style", "") or ""),
        sync_operation_defaults=_build_lms_sync_operation_defaults(
            engine,
            model_info_payload,
            think_value,
            think_level_value,
        ),
        external_tool_context=external_tool_context,
        instant_mode=instant_mode,
    )

    # Pass the same prepared generation to the background worker or plain-text response.
    stream_args = {
        "chat": chat,
        "assistant_message_record": assistant_message_record,
        "session_id": str(chat.id),
        "compression_event": compression_event,
        "model_info_payload": model_info_payload,
        "system_prompt": system_prompt,
        "current_user_message_id": user_message_record.id,
    }
    if job is not None:
        return _stream_accepted_response(job, generate_kwargs, stream_args)

    stream = _stream_chat_response(engine, generate_kwargs, generation_id, **stream_args)
    response = StreamingHttpResponse(stream, content_type="text/plain; charset=utf-8")
    response["X-Chat-ID"] = str(chat.id)
    if is_new_chat:
        response["X-Chat-Title"] = quote(str(chat.title), safe="")
    response["X-LLM-Engine"] = engine
    response["X-User-Message-ID"] = str(user_message_record.id)
    response["X-Assistant-Message-ID"] = str(assistant_message_record.id)
    response["X-Generation-ID"] = generation_id
    return response


# Message and chat management APIs

# Resolve a shared file directly on disk, preferring the current workspace and retaining legacy paths.
def _resolve_shared_file_path(raw_path: str) -> Path:
    cleaned = str(raw_path or "").strip().strip('"').replace("\\", "/")
    if not cleaned or "\x00" in cleaned:
        raise ValueError("Missing shared file path.")

    from Services import upload_storage

    _, workspace, mount = get_sandbox_target()
    legacy_root = (settings.BASE_DIR / "Tools" / "mcp-sandbox" / "_sandbox").resolve()
    upload_root = upload_storage.USER_UPLOAD_ROOT.resolve()
    upload_prefix = upload_storage.SANDBOX_MODEL_PREFIX
    roots = tuple(dict.fromkeys((workspace, legacy_root, upload_root)))
    raw = Path(cleaned)
    candidates = [raw] if raw.is_absolute() else []

    # Translate container paths from the workspace layouts and the read-only upload mount.
    relative = cleaned if not raw.anchor and not cleaned.startswith("/") else ""
    relative_roots = roots
    container_prefixes = {
        mount, "/workspace/_sandbox", "/home/sandbox", "/mnt/data", upload_prefix,
    }
    for prefix in sorted(container_prefixes, key=len, reverse=True):
        if cleaned.startswith(f"{prefix}/"):
            relative = cleaned[len(prefix) + 1:]
            if prefix == mount:
                relative_roots = (workspace,)
            elif prefix == "/workspace/_sandbox":
                relative_roots = (legacy_root,)
            elif prefix == upload_prefix:
                relative_roots = (upload_root,)
            break

    if relative:
        path = Path(relative)
        if not path.anchor:
            for root in relative_roots:
                candidates.append(root / path)
                if path.parts and path.parts[0] == "_sandbox":
                    candidates.append(root.joinpath(*path.parts[1:]))
                if path.parts and path.parts[0].lower() != "user":
                    candidates.append(root / "User" / path)
            if cleaned == relative:
                candidates.append(settings.BASE_DIR / path)

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if any(resolved.is_relative_to(root) for root in roots) and resolved.is_file():
                return resolved
        except (OSError, RuntimeError):
            # An inaccessible path or a symlink loop cannot supply the shared file.
            continue

    raise FileNotFoundError("Shared file not found or not allowed.")


# Return the local path for one uploaded file manifest.
def _resolve_uploaded_file_content_path(manifest: dict[str, Any]) -> Path:
    return resolve_uploaded_file_host_path(manifest)


# Size limits for media streaming: the largest chunk served for an open-ended Range request, and the
# block size read from disk while streaming a range.
MEDIA_RANGE_CHUNK_BYTES = 64 * 1024 * 1024
MEDIA_STREAM_READ_BYTES = 1024 * 1024


# Build the 416 response for an unsatisfiable Range request, reporting the real file size.
def _range_not_satisfiable_response(file_size: int) -> HttpResponse:
    resp = HttpResponse(status=416)
    resp["Content-Range"] = "bytes */" + str(max(0, int(file_size or 0)))
    resp["Accept-Ranges"] = "bytes"
    return resp


# Return one satisfiable inclusive (start, end) byte range, including suffix ranges, or None when the
# header is malformed or cannot be satisfied. Open-ended ranges are capped at MEDIA_RANGE_CHUNK_BYTES.
def _parse_single_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    if file_size <= 0:
        return None
    range_match = re.fullmatch(r"bytes=(\d*)-(\d*)", str(range_header or "").strip())
    if not range_match:
        return None

    raw_start, raw_end = range_match.group(1), range_match.group(2)
    if not raw_start and not raw_end:
        return None

    # Suffix range ("bytes=-N"): the last N bytes of the file.
    if not raw_start:
        suffix_length = int(raw_end)
        if suffix_length <= 0:
            return None
        start = max(file_size - suffix_length, 0)
        end = file_size - 1
        return start, end

    # Explicit start, with an optional explicit end.
    start = int(raw_start)
    if start >= file_size:
        return None

    if raw_end:
        end = min(int(raw_end), file_size - 1)
    else:
        end = min(start + MEDIA_RANGE_CHUNK_BYTES - 1, file_size - 1)
    if start > end:
        return None
    return start, end


# Stream a local file with HTTP Range support for media playback. A Range request gets a 206 response
# (or 416 when unsatisfiable), a plain request gets the whole file, and HEAD requests get headers only.
def _stream_local_file_response(
    request,
    target: Path,
    *,
    mime_type: str,
    safe_name: str,
    disposition: str = "inline",
):
    file_size = target.stat().st_size
    range_header = request.META.get("HTTP_RANGE", "").strip()
    is_head = request.method == "HEAD"

    # Partial content for a Range request: the file handle is closed by the iterator when it finishes.
    if range_header:
        parsed_range = _parse_single_byte_range(range_header, file_size)
        if parsed_range is None:
            return _range_not_satisfiable_response(file_size)
        start, end = parsed_range
        chunk_size = end - start + 1
        if is_head:
            response = HttpResponse(status=206, content_type=mime_type)
        else:
            fh = target.open("rb")
            fh.seek(start)

            # Yield file bytes for one HTTP Range response chunk.
            def _range_iter(fh, remaining):
                try:
                    while remaining > 0:
                        data = fh.read(min(MEDIA_STREAM_READ_BYTES, remaining))
                        if not data:
                            break
                        remaining -= len(data)
                        yield data
                finally:
                    fh.close()

            response = StreamingHttpResponse(_range_iter(fh, chunk_size), status=206, content_type=mime_type)
        response["Content-Range"] = "bytes " + str(start) + "-" + str(end) + "/" + str(file_size)
        response["Content-Length"] = str(chunk_size)
    else:
        # No Range header: serve the whole file.
        if is_head:
            response = HttpResponse(content_type=mime_type)
        else:
            response = FileResponse(target.open("rb"), content_type=mime_type)
        response["Content-Length"] = str(file_size)

    # Headers shared by both cases: advertise range support and allow short private caching.
    response["Accept-Ranges"] = "bytes"
    response["Cache-Control"] = "private, max-age=300"
    response["Content-Disposition"] = content_disposition_header(disposition == "attachment", safe_name)
    return response


# Return uploaded file bytes on demand.
def uploaded_file_content_api(request, file_id: str):
    if request.method not in {"GET", "HEAD"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        manifest = load_upload_manifest(file_id)
        if not manifest:
            return JsonResponse({"error": "Uploaded file not found"}, status=404)
        target = _resolve_uploaded_file_content_path(manifest)
        safe_name = re.sub(r"[\"\\\r\n]", "_", Path(str(manifest.get("name") or target.name)).name or "download")
        mime_type = str(manifest.get("mime") or mimetypes.guess_type(str(target))[0] or "application/octet-stream")
        return _stream_local_file_response(request, target, mime_type=mime_type, safe_name=safe_name)
    except FileNotFoundError:
        return JsonResponse({"error": "Uploaded file not found"}, status=404)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Failed to stream uploaded file")
        return JsonResponse({"error": str(exc)}, status=500)


# Resolve the chat to reopen from a file link or, for older links, a same-origin chat referrer.
def _shared_file_return_path(request) -> str:
    chat_id = request.GET.get("return_chat", "")
    if chat_id:
        try:
            return reverse("chat_view", kwargs={"chat_id": uuid.UUID(chat_id)})
        except ValueError:
            # An invalid chat ID can still fall back to the originating page.
            pass

    try:
        referer = urlparse(request.headers.get("Referer", ""))
        if referer.scheme == request.scheme and referer.netloc.lower() == request.get_host().lower():
            match = resolve(referer.path)
            if match.url_name == "chat_view":
                return reverse("chat_view", kwargs=match.kwargs)
    except (ValueError, Resolver404):
        # A malformed or unknown referrer leaves the chat home as the fallback.
        pass
    return reverse("main")


# Address the public loopback origin directly so ASLM Mirror leaves the redirect to the browser.
def _shared_file_return_location(request) -> str:
    path = _shared_file_return_path(request)
    route = request.headers.get("X-ASLM-Mirror-Route", "")
    host = request.headers.get("X-Forwarded-Host", "")
    port = re.fullmatch(r"127\.0\.0\.1:([1-9][0-9]{0,4})", host)
    if port and int(port[1]) <= 65535 and re.fullmatch(r"/[\w-]+/[\w-]+", route, flags=re.ASCII):
        return f"http://{host}{route}{path}"
    return path


# Redirect a failed document navigation while preserving file errors for downloads and media clients.
def _shared_file_error_response(request, error: str, status: int) -> HttpResponse:
    if request.method == "GET" and not request.headers.get("Range"):
        destination = request.headers.get("Sec-Fetch-Dest")
        mode = request.headers.get("Sec-Fetch-Mode")
        if destination or mode:
            is_document = destination in {None, "document"} and mode in {None, "navigate"}
        else:
            accept = request.headers.get("Accept", "").lower().split(",")
            is_document = any(value.partition(";")[0].strip() == "text/html" for value in accept)
        if is_document:
            return HttpResponseRedirect(
                _shared_file_return_location(request), status=303, headers={"Cache-Control": "no-store"}
            )
    return JsonResponse({"error": error}, status=status)


# Download a model-shared local file after validating its workspace path.
def shared_file_download_api(request):
    if request.method not in {"GET", "HEAD"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        target = _resolve_shared_file_path(request.GET.get("path", ""))
        # Use the file's extension and remove a duplicate type marker from the display name.
        name = Path(request.GET.get("name") or "").name.rstrip(" .") or target.name
        if target.suffix and name != target.name:
            stem, suffix = name, target.suffix
            if name.casefold().endswith(suffix.casefold()):
                stem, suffix = name[:-len(suffix)], name[-len(suffix):]
            stem = re.sub(rf"\s+\({re.escape(suffix[1:])}\)$", "", stem, flags=re.IGNORECASE)
            name = stem + suffix
        safe_name = re.sub(r'["\\\r\n]', "_", name)
        mime_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        disposition = "inline" if str(request.GET.get("preview") or "").lower() in {"1", "true", "yes"} else "attachment"
        response = _stream_local_file_response(
            request,
            target,
            mime_type=mime_type,
            safe_name=safe_name,
            disposition=disposition,
        )
        response["Cache-Control"] = "private, no-cache"
        return response
    except FileNotFoundError:
        return _shared_file_error_response(request, "Shared file not found", 404)
    except ValueError as exc:
        return _shared_file_error_response(request, str(exc), 400)
    except Exception as exc:
        logger.exception("Failed to download shared file")
        return _shared_file_error_response(request, str(exc), 500)


# Open the host file manager and select one validated shared file.
def _reveal_file_in_file_manager(target: Path) -> None:
    if sys.platform == "win32":
        command = ["explorer.exe", f"/select,{target}"]
    elif sys.platform == "darwin":
        command = ["open", "-R", str(target)]
    else:
        command = ["xdg-open", str(target.parent)]

    subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )


# Reveal a model-shared local file after applying the download path policy.
def shared_file_reveal_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        target = _resolve_shared_file_path(str(payload.get("path") or ""))
        _reveal_file_in_file_manager(target)
        return JsonResponse({"ok": True})
    except FileNotFoundError:
        return JsonResponse({"error": "Shared file not found"}, status=404)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Failed to reveal shared file")
        return JsonResponse({"error": str(exc)}, status=500)


# Download a completed Deep Research report in a portable format. The durable
# report already contains resolved Markdown links for every citation handle.
def deep_research_export_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)
    try:
        data = _read_json_request_body(request)
        session_id = str(data.get("session_id") or "").strip()
        export_format = str(data.get("format") or "md").strip().lower()
        if export_format not in {"md", "pdf", "docx"}:
            return JsonResponse({"error": "Unsupported research export format."}, status=400)

        # Load the durable report. Older chats can retain a complete report in their transcript after
        # the retention policy removes the durable control snapshot.
        snapshot = deep_research_control.read_state(session_id)
        fallback_report = str(data.get("report") or "").strip()
        report = str(
            (snapshot or {}).get("report")
            or (snapshot or {}).get("model_context")
            or fallback_report
        ).strip()
        if not report:
            return JsonResponse({"error": "The research report is not ready yet."}, status=409)

        # Render the report in the requested format and send it as a download.
        title = str((snapshot or {}).get("topic") or data.get("title") or "Research report").strip()
        if export_format == "md":
            payload = research_export.markdown_bytes(report)
            content_type = "text/markdown; charset=utf-8"
        elif export_format == "docx":
            payload = research_export.docx_bytes(report, title)
            content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        else:
            payload = research_export.pdf_bytes(report, title)
            content_type = "application/pdf"
        response = HttpResponse(payload, content_type=content_type)
        response["Content-Disposition"] = (
            f'attachment; filename="{research_export.safe_filename(title, export_format)}"'
        )
        return response
    except deep_research_control.InvalidResearchSession as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Failed to export Deep Research report")
        return JsonResponse({"error": str(exc)}, status=500)


# Read or control one durable Deep Research session: a GET inspects the state of an isolated run, a POST
# approves, revises or cancels it.
def deep_research_control_api(request):
    try:
        # Read the current state of the session.
        if request.method == "GET":
            session_id = str(request.GET.get("session_id") or "").strip()
            if not session_id:
                return JsonResponse({"error": "Missing session_id."}, status=400)
            state = deep_research_control.read_state(session_id)
            if not state:
                return JsonResponse({"error": "Deep research session was not found."}, status=404)
            return JsonResponse({"ok": True, "state": state})

        if request.method != "POST":
            return JsonResponse({"error": "Invalid request method"}, status=405)

        # Validate the command and check that the session is in a state that accepts it.
        data = _read_json_request_body(request)
        session_id = str(data.get("session_id") or "").strip()
        action = str(data.get("action") or "").strip().lower()
        if not session_id:
            return JsonResponse({"error": "Missing session_id."}, status=400)
        if action not in {"approve", "revise", "cancel"}:
            return JsonResponse({"error": "Unsupported deep research action."}, status=400)

        current_state = deep_research_control.read_state(session_id)
        if not current_state:
            return JsonResponse({"error": "Deep research session was not found."}, status=404)
        if action == "approve" and current_state.get("can_approve") is False:
            return JsonResponse(
                {"error": "This research plan is not awaiting approval.", "state": current_state},
                status=409,
            )
        if action == "revise" and current_state.get("can_edit") is False:
            return JsonResponse(
                {"error": "This research plan can no longer be edited.", "state": current_state},
                status=409,
            )

        # Optional optimistic-concurrency version of the plan the client is acting on.
        expected_version = data.get("expected_plan_version")
        if expected_version in (None, ""):
            expected_plan_version = None
        else:
            try:
                expected_plan_version = int(expected_version)
            except (TypeError, ValueError):
                return JsonResponse({"error": "expected_plan_version must be an integer."}, status=400)

        # An approve or revise command may carry an edited plan (bounded in size; a revision needs one).
        payload: dict[str, Any] = {}
        if action in {"approve", "revise"} and data.get("plan") is not None:
            plan = str(data.get("plan") or "").strip()
            if len(plan) > 20_000:
                return JsonResponse({"error": "Research plan is too long."}, status=400)
            if action == "revise" and not plan:
                return JsonResponse({"error": "A revised plan cannot be empty."}, status=400)
            if plan:
                payload["plan"] = plan

        # Queue the command for the research worker.
        result = deep_research_control.submit_command(
            session_id,
            action,
            payload=payload,
            expected_plan_version=expected_plan_version,
        )
        if action == "cancel" and result.get("accepted") and not result.get("terminal"):
            # Persist the user's intent before waiting for the worker to reach a
            # cooperative cancellation point. This keeps the Stop control gone
            # across polls and page reloads instead of briefly reviving it from
            # the last running snapshot.
            stopping_state = deep_research_control.update_state(
                session_id,
                status="stopping",
                phase="stopping",
                latest_action="Stopping research safely",
                can_approve=False,
                can_edit=False,
                can_stop=False,
                stop_requested_at=time.time(),
            )
            result = {**result, "state": stopping_state}

            # The durable command remains the cooperative cancellation path.
            # When this Django process also owns the active tool worker, stop
            # that exact process immediately so a hung provider/read cannot
            # leave the card in "Stopping" until its network timeout.
            interrupted = tool_registry.abort_active_research(session_id)
            if interrupted:
                cancelled_at = time.time()
                terminal_state = deep_research_control.update_state(
                    session_id,
                    status="cancelled",
                    phase="cancelled",
                    latest_action="Research stopped by user",
                    can_approve=False,
                    can_edit=False,
                    can_stop=False,
                    cancelled_at=cancelled_at,
                    completed_at=cancelled_at,
                )
                result = {
                    **result,
                    "terminal": True,
                    "state": terminal_state,
                    "interrupted_active_tools": interrupted,
                }
        return JsonResponse({"ok": True, **result}, status=202)
    except deep_research_control.InvalidResearchSession as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except FileNotFoundError as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except RuntimeError as exc:
        # Known conflicts from the control layer become 409 responses carrying the latest state;
        # any other RuntimeError is re-raised.
        if str(exc) == "STALE_PLAN_VERSION":
            state = deep_research_control.read_state(
                str(request.GET.get("session_id") or "")
                if request.method == "GET"
                else str(data.get("session_id") or "")
            )
            return JsonResponse(
                {"error": "The research plan changed. Review the latest revision.", "state": state},
                status=409,
            )
        if str(exc) == "ACTION_NOT_AVAILABLE":
            state = deep_research_control.read_state(str(data.get("session_id") or ""))
            return JsonResponse(
                {"error": "That research action is no longer available.", "state": state},
                status=409,
            )
        raise
    except Exception as exc:
        logger.exception("Failed to control Deep Research")
        return JsonResponse({"error": str(exc)}, status=500)


# Return stored attachment bytes on demand. record_type selects the table: "attachment" for
# MessageAttachment rows and "image" for legacy MessageImage rows.
def attachment_content_api(request, record_type: str, attachment_id: int):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        # Load the record and its name, MIME type and base64 payload.
        normalized_type = str(record_type or "").strip().lower()
        if normalized_type == "attachment":
            attachment = MessageAttachment.objects.get(id=attachment_id)
            mime_type = attachment.mime_type
            name = attachment.name or f"attachment-{attachment.id}"
            encoded = attachment.data
        elif normalized_type == "image":
            attachment = MessageImage.objects.get(id=attachment_id)
            mime_type = attachment.mime_type
            name = f"image-{attachment.order + 1}"
            encoded = attachment.data
        else:
            return JsonResponse({"error": "Unknown attachment type"}, status=404)

        # Serve the decoded bytes inline with a sanitized file name and a one-hour private cache.
        safe_name = re.sub(r'["\\\r\n]', "_", Path(name).name or "attachment")
        response = HttpResponse(_decode_base64_payload(encoded), content_type=mime_type)
        response["Cache-Control"] = "private, max-age=3600"
        response["Content-Disposition"] = f'inline; filename="{safe_name}"'
        return response
    except (MessageAttachment.DoesNotExist, MessageImage.DoesNotExist):
        return JsonResponse({"error": "Attachment not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to load attachment %s/%s", record_type, attachment_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Delete a specific message by ID.
def delete_message_api(request, message_id):
    if request.method != "DELETE":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        with chat_generation.submission_lock, transaction.atomic():
            msg = Message.objects.select_related("chat").get(id=message_id)
            if _chat_has_pending_generation(msg.chat):
                return JsonResponse({"error": "This chat has an active generation"}, status=409)
            msg.delete()
        return JsonResponse({"ok": True})
    except Message.DoesNotExist:
        return JsonResponse({"error": "Message not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to delete message %s", message_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Replace one user message and discard the now-stale continuation.
def edit_message_api(request, message_id):
    if request.method != "PATCH":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        content = str(data.get("content", ""))

        # Validate the edit, drop every later message of the chat and save the new content atomically.
        with chat_generation.submission_lock, transaction.atomic():
            message = Message.objects.select_related("chat").get(id=message_id)
            if _chat_has_pending_generation(message.chat):
                return JsonResponse({"error": "This chat has an active generation"}, status=409)
            if message.role != "user":
                return JsonResponse({"error": "Only user messages can be edited"}, status=400)
            if not content.strip() and not message.attachments.exists() and not message.images.exists():
                return JsonResponse({"error": "Message content is required"}, status=400)

            later_ids = list(
                message.chat.messages.filter(
                    created_at__gt=message.created_at,
                ).values_list("id", flat=True)
            )

            # IDs are a stable tie-breaker for records created in the same timestamp tick.
            later_ids.extend(
                message.chat.messages.filter(created_at=message.created_at, id__gt=message.id)
                .values_list("id", flat=True)
            )
            if later_ids:
                Message.objects.filter(id__in=set(later_ids)).delete()
            message.content = content
            message.save(update_fields=["content"])
            Chat.objects.filter(id=message.chat_id).update(updated_at=timezone.now())

        return JsonResponse({"ok": True, "message": _serialize_message(message), "deleted_message_ids": later_ids})
    except Message.DoesNotExist:
        return JsonResponse({"error": "Message not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to edit message %s", message_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Clone one conversation through a selected message and link both sides.
def branch_message_api(request, message_id):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        with transaction.atomic():
            # Collect the source messages up to and including the selected one, in chronological order.
            source_message = Message.objects.select_related("chat").get(id=message_id)
            source_chat = source_message.chat
            source_messages = list(
                source_chat.messages.filter(created_at__lt=source_message.created_at)
                .prefetch_related("attachments", "images")
            )
            source_messages.extend(
                source_chat.messages.filter(created_at=source_message.created_at, id__lte=source_message.id)
                .prefetch_related("attachments", "images")
            )
            source_messages.sort(key=lambda item: (item.created_at, item.id))

            # Create the child chat and clone every message with its original timestamp, transcript,
            # attachments and legacy images.
            child_title = f"Branch: {source_chat.title}"[:255]
            child_chat = Chat.objects.create(
                title=child_title,
                active_tool_slug=source_chat.active_tool_slug,
            )
            cloned_by_source_id: dict[int, Message] = {}
            for original in source_messages:
                cloned = Message.objects.create(
                    chat=child_chat,
                    role=original.role,
                    content=original.content,
                    llm_transcript=copy.deepcopy(original.llm_transcript),
                    engine_id=original.engine_id,
                    model_name=original.model_name,
                    generation_metrics=copy.deepcopy(original.generation_metrics),
                )
                Message.objects.filter(id=cloned.id).update(created_at=original.created_at)
                cloned.created_at = original.created_at
                cloned_by_source_id[original.id] = cloned

                MessageAttachment.objects.bulk_create([
                    MessageAttachment(
                        message=cloned,
                        kind=attachment.kind,
                        name=attachment.name,
                        mime_type=attachment.mime_type,
                        data=attachment.data,
                        size_bytes=attachment.size_bytes,
                        extracted_text=attachment.extracted_text,
                        extracted_text_ready=attachment.extracted_text_ready,
                        order=attachment.order,
                    )
                    for attachment in original.attachments.all()
                ])
                MessageImage.objects.bulk_create([
                    MessageImage(
                        message=cloned,
                        mime_type=image.mime_type,
                        data=image.data,
                        order=image.order,
                    )
                    for image in original.images.all()
                ])

            # Link the two chats at the branch point so both sides can navigate to each other.
            child_message = cloned_by_source_id[source_message.id]
            ChatBranch.objects.create(
                source_chat=source_chat,
                source_message=source_message,
                child_chat=child_chat,
                child_message=child_message,
            )

        return JsonResponse({
            "ok": True,
            "chat_id": str(child_chat.id),
            "title": child_chat.title,
            "source_chat_id": str(source_chat.id),
            "source_chat_title": source_chat.title,
        }, status=201)
    except Message.DoesNotExist:
        return JsonResponse({"error": "Message not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to branch from message %s", message_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Delete the last assistant reply for regeneration.
def delete_last_assistant_api(request, chat_id):
    if request.method != "DELETE":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        chat = Chat.objects.get(id=chat_id)
        if _chat_has_pending_generation(chat):
            return JsonResponse({"error": "This chat has an active generation"}, status=409)
        messages = list(chat.messages.order_by("created_at"))
        if not messages:
            return JsonResponse({"error": "No messages"}, status=400)

        last = messages[-1]
        if last.role != "assistant":
            return JsonResponse({"error": "Last message is not from assistant"}, status=400)

        last.delete()

        # Find the preceding user message to replay.
        user_message = next((m for m in reversed(messages[:-1]) if m.role == "user"), None)
        if not user_message:
            return JsonResponse({"ok": True, "user_message": None})

        attachments = _get_message_attachments(user_message)
        return JsonResponse({
            "ok": True,
            "user_message": {
                "content": user_message.content,
                "attachments": attachments,
                "images": [item["data_url"] for item in attachments if item.get("kind") == MessageAttachmentKind.IMAGE],
            }
        })
    except Chat.DoesNotExist:
        return JsonResponse({"error": "Chat not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to delete last assistant message for chat %s", chat_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Regenerate the assistant reply for an existing user message without duplicating it.
def regenerate_chat_api(request, chat_id):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        # Read the request and validate the model and the chat.
        data = _read_json_request_body(request)

        model_name = data.get("model", "")
        options = data.get("options", {}) or {}
        engine, engine_error = _resolve_request_engine_or_response(request, data)
        if engine_error is not None:
            return engine_error
        if "request_id" in data:
            return _submit_chat_generation(data, engine, regenerate_chat_id=chat_id)
        raw_tool_ids = data.get("tool_server_ids") or data.get("tool_server_id") or data.get("tool_id") or []
        if isinstance(raw_tool_ids, str):
            raw_tool_ids = [raw_tool_ids] if raw_tool_ids.strip() else []
        tool_server_ids = [str(s).strip() for s in raw_tool_ids if str(s).strip()]

        if not model_name:
            return JsonResponse({"error": "Missing model parameter"}, status=400)

        try:
            chat = Chat.objects.get(id=chat_id)
        except Chat.DoesNotExist:
            return JsonResponse({"error": "Chat not found"}, status=404)
        if _chat_has_pending_generation(chat):
            return JsonResponse({"error": "This chat has an active generation"}, status=409)

        # Find the user message to regenerate from: the requested one, or the last user message.
        target_id = data.get("user_message_id")
        ordered = list(chat.messages.order_by("created_at", "id"))
        if target_id:
            user_message_record = next(
                (m for m in ordered if m.role == "user" and str(m.id) == str(target_id)),
                None,
            )
        else:
            user_message_record = next((m for m in reversed(ordered) if m.role == "user"), None)

        if user_message_record is None:
            return JsonResponse({"error": "No user message to regenerate"}, status=400)

        # Drop every message that came after the targeted user turn, including
        # the assistant reply we are about to replace.
        preserve_context_compression = bool(data.get("preserve_context_compression"))
        for message in ordered:
            if message.created_at > user_message_record.created_at or (
                message.created_at == user_message_record.created_at and message.id > user_message_record.id
            ):
                if preserve_context_compression and _message_has_context_compression_summary(message):
                    continue
                message.delete()

        # Remember the model, resolve the tool servers and check that the model supports them.
        _remember_active_model(engine, model_name)
        selected_tool_servers = _resolve_tool_servers(engine, model_name, tool_server_ids)
        model_info_payload = _build_model_info_payload(engine, model_name, allow_fallback=True)
        options, model_info_payload = _with_ollama_placement(engine, options, model_info_payload)
        _sync_runtime_model_metadata(
            engine,
            model_name,
            model_info_payload,
            source="regeneration",
            route="/api/chat/regenerate/",
        )
        _validate_tool_server_support(
            engine,
            model_name,
            [server["id"] for server in selected_tool_servers],
            payload=model_info_payload,
        )
        sandbox_enabled = _selected_tools_include_sandbox(selected_tool_servers)

        # Keep the older endpoint's behavior for clients that do not manage composer preferences.
        if "active_tool_server_ids" not in data:
            active_slug = json.dumps([s["id"] for s in selected_tool_servers], ensure_ascii=False)
            if chat.active_tool_slug != active_slug:
                chat.active_tool_slug = active_slug
                chat.save(update_fields=["active_tool_slug", "updated_at"])

        # Prepare the generation options, the system prompt (no skills baseline on a regeneration) and
        # the rebuilt message history.
        think_value, think_level_value, clean_options = _split_generation_options(
            options,
            think_param_name=str(model_info_payload.get("think_param_name", "think") or "think"),
            think_level_param_name=str(model_info_payload.get("think_level_param_name", "think_level") or "think_level"),
        )
        instant_mode = is_instant_generation(think_value, think_level_value)
        system_prompt = _compose_system_prompt(
            data.get("system_prompt", ""),
            include_skills_baseline=False,
            instant_mode=instant_mode,
        )
        llm_messages, compression_event = _build_chat_history(
            chat,
            user_message_record,
            user_message_record.content,
            system_prompt,
            engine,
            model_name,
            model_info_payload,
            sandbox_enabled=sandbox_enabled,
        )

        generate_kwargs = _build_generate_kwargs(
            engine,
            model_name,
            llm_messages,
            think_value,
            think_level_value,
            clean_options,
            str(chat.id),
            selected_tool_servers,
            think_param_name=str(model_info_payload.get("think_param_name", "think") or "think"),
            think_level_param_name=str(model_info_payload.get("think_level_param_name", "think_level") or "think_level"),
            think_request_style=str(model_info_payload.get("think_request_style", "") or ""),
            sync_operation_defaults=_build_lms_sync_operation_defaults(
                engine,
                model_info_payload,
                think_value,
                think_level_value,
            ),
            instant_mode=instant_mode,
        )

        # Pre-create the empty assistant message that the stream fills in.
        assistant_message_record = Message.objects.create(
            chat=chat,
            role="assistant",
            content="",
            llm_transcript=[],
            engine_id=engine,
            model_name=model_name,
        )

        # Stream the new reply and expose the chat, message and generation ids in response headers.
        generation_id = uuid.uuid4().hex
        response = StreamingHttpResponse(
            _stream_chat_response(
                engine,
                generate_kwargs,
                generation_id,
                chat=chat,
                assistant_message_record=assistant_message_record,
                session_id=str(chat.id),
                compression_event=compression_event,
                model_info_payload=model_info_payload,
                system_prompt=system_prompt,
                current_user_message_id=user_message_record.id,
            ),
            content_type="text/plain; charset=utf-8",
        )
        response["X-Chat-ID"] = str(chat.id)
        response["X-LLM-Engine"] = engine
        response["X-User-Message-ID"] = str(user_message_record.id)
        response["X-Assistant-Message-ID"] = str(assistant_message_record.id)
        response["X-Generation-ID"] = generation_id
        return response

    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Unhandled exception in regenerate_chat_api")
        return JsonResponse({"error": str(exc)}, status=500)


# Rename a chat thread.
def rename_chat_api(request, chat_id):
    if request.method != "PATCH":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        title = str(data.get("title", "")).strip()
        if not title:
            return JsonResponse({"error": "Title is required"}, status=400)

        chat = Chat.objects.get(id=chat_id)
        chat.title = title
        chat.save(update_fields=["title"])
        return JsonResponse({"ok": True, "title": chat.title})
    except Chat.DoesNotExist:
        return JsonResponse({"error": "Chat not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to rename chat %s", chat_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Delete a chat thread and all its messages.
def delete_chat_api(request, chat_id):
    if request.method != "DELETE":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        with chat_generation.submission_lock, transaction.atomic():
            chat = Chat.objects.get(id=chat_id)
            pending = list(ChatGeneration.objects.filter(
                user_message__chat=chat, status__in=chat_generation.ACTIVE_STATUSES,
            ))
            chat.delete()
        for generation in pending:
            chat_generation.cancel(generation)
        return JsonResponse({"ok": True})
    except Chat.DoesNotExist:
        return JsonResponse({"error": "Chat not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to delete chat %s", chat_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Download one chat as HTML, Markdown, or JSON in the format requested by the query parameter.
def export_chat_api(request, chat_id):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    export_format = str(request.GET.get("format") or "").strip().lower()
    if export_format not in {"html", "md", "json"}:
        return JsonResponse({"error": "Invalid export format"}, status=400)

    try:
        chat = Chat.objects.get(id=chat_id)
        if export_format == "html":
            payload = build_chat_html_document(chat)
            content_type = "text/html; charset=utf-8"
        elif export_format == "md":
            payload = build_chat_markdown(chat)
            content_type = "text/markdown; charset=utf-8"
        else:
            payload = build_chat_json(chat)
            content_type = "application/json; charset=utf-8"
        response = HttpResponse(payload.encode("utf-8"), content_type=content_type)
        response["Content-Disposition"] = f'attachment; filename="{export_filename(chat, export_format)}"'
        return response
    except Chat.DoesNotExist:
        return JsonResponse({"error": "Chat not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to export chat %s", chat_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Read the last submitted selection to initialize new chat drafts.
def _chat_composer_preferences_payload() -> dict[str, list[str]]:
    selection = ChatComposerPreferences.objects.filter(pk=1).values_list("last_used_tool_server_ids", flat=True).first()
    return {"last_used_tool_server_ids": selection or []}


# Normalize composer preferences independently of the current model or running MCP servers.
def _normalize_tool_selection(ids: Any) -> list[str]:
    if not isinstance(ids, list) or any(not isinstance(tool_id, str) for tool_id in ids):
        raise ValueError("active_tool_server_ids must be an array of strings")
    normalized = (tool_id.strip() for tool_id in ids)
    return list(dict.fromkeys(
        tool_id for tool_id in normalized if tool_id and tool_id.casefold() != "deep_research"
    ))


# Save the chat's composer preferences without modifying its messages or history order.
def _update_chat_tool_selection(request, chat_id):
    try:
        data = _read_json_request_body(request)
        selection = _normalize_tool_selection(data.get("active_tool_server_ids"))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    if not Chat.objects.filter(pk=chat_id).update(active_tool_slug=json.dumps(selection, ensure_ascii=False)):
        return JsonResponse({"error": "Chat not found"}, status=404)
    return JsonResponse({"active_tool_server_ids": selection})


# Load persisted messages for a chat thread or update its composer preferences.
def load_chat_api(request, chat_id):
    if request.method == "PATCH":
        return _update_chat_tool_selection(request, chat_id)
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        # Serialize the messages without attachment bytes (those are fetched on demand).
        chat = Chat.objects.get(id=chat_id)
        messages = chat.messages.order_by("created_at", "id").select_related("generation").prefetch_related(
            "attachments", "images",
        )
        message_records = list(messages)
        payload = [_serialize_message(message, include_attachment_data=False) for message in message_records]
        payload_by_id = {item["id"]: item for item in payload}
        for message in message_records:
            generation = getattr(message, "generation", None)
            if generation is not None:
                payload_by_id[message.id]["generation"] = _generation_payload(generation)

        # Attach navigation links to the messages where this chat branches into or out of another chat.
        for branch in chat.outgoing_branches.select_related("child_chat").all():
            if branch.source_message_id in payload_by_id:
                payload_by_id[branch.source_message_id].setdefault("branch_links", []).append({
                    "direction": "to_branch",
                    "chat_id": str(branch.child_chat_id),
                    "title": branch.child_chat.title,
                })
        try:
            incoming_branch = chat.incoming_branch
        except ChatBranch.DoesNotExist:
            incoming_branch = None
        if incoming_branch and incoming_branch.child_message_id in payload_by_id:
            payload_by_id[incoming_branch.child_message_id].setdefault("branch_links", []).append({
                "direction": "to_origin",
                "chat_id": str(incoming_branch.source_chat_id),
                "title": incoming_branch.source_chat.title,
            })

        # Include the tool servers that were active in the chat (the first one for older clients).
        active_tool_server_ids = _parse_active_tool_slugs(chat.active_tool_slug)
        return JsonResponse({
            "chat_id": str(chat.id),
            "title": chat.title,
            "messages": payload,
            "active_tool_server_ids": active_tool_server_ids,
            "active_tool_server_id": active_tool_server_ids[0] if active_tool_server_ids else "",
        })
    except Chat.DoesNotExist:
        return JsonResponse({"error": "Chat not found"}, status=404)
    except Exception as exc:
        logger.exception("Failed to load chat %s", chat_id)
        return JsonResponse({"error": str(exc)}, status=500)


# Model and tool discovery APIs

# Read, preview or save the MCP editor draft. Only saves invalidate the live tool registry.
def mcp_config_api(request):
    if request.method == "GET":
        text = mcp_json.load_raw_text()
        try:
            return JsonResponse(mcp_json.prepare_editor_document(text))
        except mcp_json.McpConfigError as exc:
            # Keep malformed files editable in the JSON view.
            return JsonResponse({"content": text, "issue": exc.details, "error": str(exc)})

    if request.method not in {"POST", "PUT", "PATCH"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    # Read the new configuration text from the request body.
    try:
        payload = _read_json_request_body(request)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    content = payload.get("content")
    if not isinstance(content, str):
        return JsonResponse({"error": "Expected JSON object with string field 'content'"}, status=400)
    rows = payload.get("servers")
    if rows is not None and not isinstance(rows, list):
        return JsonResponse({"error": "Expected a list in the 'servers' field"}, status=400)

    # Preview edits with the same validator as a save, without touching the file or the MCP servers.
    try:
        if request.method == "POST":
            return JsonResponse(mcp_json.prepare_editor_document(content, rows))
        saved = mcp_json.save_raw_text(content, rows)
    except mcp_json.McpConfigError as exc:
        return JsonResponse({"error": str(exc), "issue": exc.details}, status=400)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    # Force tool servers to be rediscovered from the new configuration.
    tool_registry.reset_cache()

    return JsonResponse({"ok": True, **saved})


# Restart configured user MCP sessions and return freshly discovered tools.
def mcp_reload_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request) if request.body else {}
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    engine, engine_error = _resolve_request_engine_or_response(request, payload)
    if engine_error is not None:
        return engine_error
    model_name = str(payload.get("model") or "").strip() or None

    tool_registry.reset_cache()
    return JsonResponse({"ok": True, **_tool_catalog_payload(engine, model_name)})


# Return a normalized JSON error for skills APIs.
def _skills_error_response(exc: Exception) -> JsonResponse:
    if isinstance(exc, FileNotFoundError):
        return JsonResponse({"error": str(exc)}, status=404)
    if isinstance(exc, ValueError):
        return JsonResponse({"error": str(exc)}, status=400)
    logger.exception("Unhandled skills API error")
    return JsonResponse({"error": str(exc)}, status=500)


# List skills or create a new skill folder.
def skills_api(request):
    if request.method == "GET":
        try:
            return JsonResponse(skills_config.list_skills())
        except Exception as exc:
            return _skills_error_response(exc)

    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        return JsonResponse(skills_config.create_skill_folder(str(payload.get("name") or "")))
    except Exception as exc:
        return _skills_error_response(exc)


# Rename or delete one skill folder.
def skills_folder_api(request):
    if request.method not in {"PATCH", "DELETE"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        if request.method == "PATCH":
            return JsonResponse(
                skills_config.rename_skill_folder(
                    str(payload.get("old_name") or payload.get("name") or ""),
                    str(payload.get("new_name") or ""),
                )
            )
        return JsonResponse(skills_config.delete_skill_folder(str(payload.get("name") or "")))
    except Exception as exc:
        return _skills_error_response(exc)


# Read, write, or delete one skill file.
def skills_file_api(request):
    if request.method == "GET":
        try:
            return JsonResponse(
                skills_config.read_skill_file(
                    str(request.GET.get("folder") or ""),
                    str(request.GET.get("file") or ""),
                )
            )
        except Exception as exc:
            return _skills_error_response(exc)

    if request.method not in {"PUT", "DELETE"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        folder = str(payload.get("folder") or "")
        file_path = str(payload.get("file") or "")
        if request.method == "PUT":
            return JsonResponse(skills_config.write_skill_file(folder, file_path, str(payload.get("content") or "")))
        return JsonResponse(skills_config.delete_skill_file(folder, file_path))
    except Exception as exc:
        return _skills_error_response(exc)


# Enable or disable one skill.
def skills_enabled_api(request):
    if request.method not in {"PATCH", "POST"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        return JsonResponse(
            skills_config.set_skill_enabled(
                str(payload.get("folder") or payload.get("name") or ""),
                skills_config.parse_enabled_flag(payload.get("enabled")),
            )
        )
    except Exception as exc:
        return _skills_error_response(exc)


# Create or delete a subdirectory inside a skill folder.
def skills_directory_api(request):
    if request.method not in {"POST", "DELETE"}:
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        folder = str(payload.get("folder") or "")
        path = str(payload.get("path") or "")
        if request.method == "DELETE":
            return JsonResponse(skills_config.delete_skill_subdirectory(folder, path))
        return JsonResponse(skills_config.create_skill_subdirectory(folder, path))
    except Exception as exc:
        return _skills_error_response(exc)


# Import a skill folder from a list of {path, content} file entries.
def skills_import_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        skill_name = str(payload.get("name") or "")
        files = payload.get("files")
        if not isinstance(files, list):
            return JsonResponse({"error": "files must be a list"}, status=400)
        return JsonResponse(skills_config.import_skill_files(skill_name, files))
    except ValueError as exc:
        status = 409 if "already exists" in str(exc).lower() else 400
        return JsonResponse({"error": str(exc)}, status=status)
    except Exception as exc:
        return _skills_error_response(exc)


# Rename a file or directory inside a skill folder.
def skills_path_api(request):
    if request.method != "PATCH":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        payload = _read_json_request_body(request)
        return JsonResponse(
            skills_config.rename_skill_item(
                str(payload.get("folder") or ""),
                str(payload.get("old_path") or ""),
                str(payload.get("new_path") or ""),
                str(payload.get("kind") or "file"),
            )
        )
    except Exception as exc:
        return _skills_error_response(exc)


# Serialize the tool catalog and let callers retry an incomplete worker check after its cooldown.
def _tool_catalog_payload(engine: str, model_name: str | None) -> dict[str, Any]:
    servers, incomplete = _list_tool_catalog(engine, model_name)
    return {
        "tool_servers": servers,
        "servers": servers,
        "tools": servers,
        "retry_after": tool_registry.DISCOVERY_RETRY_SECONDS if incomplete else None,
    }


# Return locally discovered MCP-style tool servers for the requested engine/model.
def get_tools_api(request):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    engine, engine_error = _resolve_request_engine_or_response(request)
    if engine_error is not None:
        return engine_error
    model_name = str(request.GET.get("model", "") or "").strip() or None
    return JsonResponse(_tool_catalog_payload(engine, model_name))


# Re-probe Docker availability on demand and return the fresh result.
def docker_status_refresh_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    from Services import docker_status

    status = docker_status.refresh()
    return JsonResponse(
        {"available": status["available"], "checked_at": status["checked_at"]}
    )


# Return the cached favicon payload for one domain, resolving and caching it on a cache miss.
def _get_favicon_payload(domain: str, *, allow_network: bool = True) -> tuple[str, bytes] | None:
    normalized = _normalize_favicon_domain(domain)
    if not normalized:
        return None

    # Serve from the in-memory cache first (an empty entry is a cached "not found"), then the disk cache.
    now = time.time()
    with _favicon_cache_lock:
        cached = _favicon_cache.get(normalized)
        if cached and cached[0] > now:
            return (cached[1], cached[2]) if cached[2] else None

        disk_cached = _read_favicon_disk_cache(normalized, now)
        if disk_cached:
            content_type, content = disk_cached
            _favicon_cache[normalized] = (now + FAVICON_CACHE_TTL_SECONDS, content_type, content)
            return content_type, content

    if not allow_network:
        return None

    # Cache miss: resolve over the network outside the lock, then cache the icon (or the failure).
    try:
        resolved = _resolve_favicon_content(normalized)
    except Exception:
        logger.warning("Favicon resolution failed for %s", normalized, exc_info=True)
        resolved = None
    with _favicon_cache_lock:
        if resolved:
            content_type, content = resolved
            expires_at = now + FAVICON_CACHE_TTL_SECONDS
            _favicon_cache[normalized] = (expires_at, content_type, content)
            _write_favicon_disk_cache(normalized, content_type, content, expires_at)
            return content_type, content

        _favicon_cache[normalized] = (now + FAVICON_NEGATIVE_CACHE_TTL_SECONDS, "", b"")
    return None


# Resolve and proxy a stable favicon for a search result domain.
def favicon_api(request):
    # Build one inline image HTTP response from the icon bytes, cacheable for a week.
    def image_response(content_type: str, content: bytes) -> HttpResponse:
        response = HttpResponse(content, content_type=content_type)
        response["Cache-Control"] = "public, max-age=604800"
        response["X-Content-Type-Options"] = "nosniff"
        return response

    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    domain = _normalize_favicon_domain(request.GET.get("domain") or request.GET.get("url") or "")
    if not domain:
        return JsonResponse({"error": "Domain is required"}, status=400)

    payload = _get_favicon_payload(domain)
    if payload:
        content_type, content = payload
        return image_response(content_type, content)
    return HttpResponse(status=404)


# Preset APIs

# Return Ollama preset metadata for the requested model.
def get_ollama_presets_api(request):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    model_name = str(request.GET.get("model", "") or "").strip()
    if not model_name:
        return JsonResponse({"error": "Model parameter is required"}, status=400)

    try:
        return JsonResponse(get_ollama_preset_payload(model_name))
    except Exception as exc:
        logger.exception("Error getting Ollama presets for %s", model_name)
        return JsonResponse({"error": str(exc)}, status=500)


# Return preset metadata for the selected LM Studio model.
def get_lms_presets_api(request):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    model_name = str(request.GET.get("model", "") or "").strip()
    if not model_name:
        return JsonResponse({"error": "Model parameter is required"}, status=400)

    try:
        return JsonResponse(get_lms_preset_payload(model_name))
    except Exception as exc:
        logger.exception("Error getting LM Studio presets for %s", model_name)
        return JsonResponse({"error": str(exc)}, status=500)


# Return a JSON response after invalidating model metadata.
def _preset_mutation_response(payload: dict[str, Any]) -> JsonResponse:
    _clear_model_metadata_caches()
    return JsonResponse(payload)


# Sync the active Ollama preset.
def sync_ollama_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(sync_active_ollama_preset(model_name, config))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error syncing Ollama preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Persist UI changes to the active LM Studio preset.
def sync_lms_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(sync_active_lms_preset(model_name, config))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error syncing LM Studio preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Activate an Ollama preset.
def select_ollama_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(activate_ollama_preset(model_name, preset_id))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except OllamaPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error selecting Ollama preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Set the active preset for an LM Studio model.
def select_lms_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(activate_lms_preset(model_name, preset_id))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except LmsPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error selecting LM Studio preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Create an Ollama preset.
def create_ollama_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(
            create_ollama_preset(
                model_name,
                name=preset_name or None,
                config=config if isinstance(config, dict) else {},
                activate=True,
            )
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error creating Ollama preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Create a new LM Studio preset for the selected model.
def create_lms_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(
            create_lms_preset(
                model_name,
                name=preset_name or None,
                config=config if isinstance(config, dict) else {},
                activate=True,
            )
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error creating LM Studio preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Rename an Ollama preset.
def rename_ollama_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        if not model_name or not preset_id or not preset_name:
            return JsonResponse({"error": "Model, preset_id and name are required"}, status=400)
        return _preset_mutation_response(rename_ollama_preset(model_name, preset_id, preset_name))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except OllamaPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error renaming Ollama preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Rename an existing custom LM Studio preset.
def rename_lms_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        if not model_name or not preset_id or not preset_name:
            return JsonResponse({"error": "Model, preset_id and name are required"}, status=400)
        return _preset_mutation_response(rename_lms_preset(model_name, preset_id, preset_name))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except LmsPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error renaming LM Studio preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Delete an Ollama preset.
def delete_ollama_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(delete_ollama_preset(model_name, preset_id))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except OllamaPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error deleting Ollama preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Delete an existing custom preset and fall back to the default one.
def delete_lms_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(delete_lms_preset(model_name, preset_id))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except LmsPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error deleting LM Studio preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Resolve the endpoint URL that scopes OpenAI presets.
def _get_openai_preset_endpoint() -> str:
    return normalize_openai_endpoint_url(settings.get_engine_url("openai"))


# Return preset metadata for the selected OpenAI model and endpoint.
def get_openai_presets_api(request):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    model_name = str(request.GET.get("model", "") or "").strip()
    if not model_name:
        return JsonResponse({"error": "Model parameter is required"}, status=400)

    try:
        return JsonResponse(get_openai_preset_payload(_get_openai_preset_endpoint(), model_name))
    except Exception as exc:
        logger.exception("Error getting OpenAI presets for %s", model_name)
        return JsonResponse({"error": str(exc)}, status=500)


# Persist UI changes to the active OpenAI preset.
def sync_openai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(
            sync_active_openai_preset(_get_openai_preset_endpoint(), model_name, config)
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error syncing OpenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Set the active preset for an OpenAI model.
def select_openai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(
            activate_openai_preset(_get_openai_preset_endpoint(), model_name, preset_id)
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except OpenAiPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error selecting OpenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Create a new OpenAI preset for the selected model.
def create_openai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(
            create_openai_preset(
                _get_openai_preset_endpoint(),
                model_name,
                name=preset_name or None,
                config=config if isinstance(config, dict) else {},
                activate=True,
            )
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error creating OpenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Rename an existing custom OpenAI preset.
def rename_openai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        if not model_name or not preset_id or not preset_name:
            return JsonResponse({"error": "Model, preset_id and name are required"}, status=400)
        return _preset_mutation_response(
            rename_openai_preset(_get_openai_preset_endpoint(), model_name, preset_id, preset_name)
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except OpenAiPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error renaming OpenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Delete an existing custom OpenAI preset and fall back to the default one.
def delete_openai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(
            delete_openai_preset(_get_openai_preset_endpoint(), model_name, preset_id)
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except OpenAiPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error deleting OpenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Return preset metadata for the selected Google GenAI model.
def get_google_genai_presets_api(request):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    model_name = str(request.GET.get("model", "") or "").strip()
    if not model_name:
        return JsonResponse({"error": "Model parameter is required"}, status=400)

    try:
        return JsonResponse(get_google_genai_preset_payload(model_name))
    except Exception as exc:
        logger.exception("Error getting Google GenAI presets for %s", model_name)
        return JsonResponse({"error": str(exc)}, status=500)


# Persist UI changes to the active Google GenAI preset.
def sync_google_genai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(sync_active_google_genai_preset(model_name, config))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error syncing Google GenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Set the active preset for a Google GenAI model.
def select_google_genai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(activate_google_genai_preset(model_name, preset_id))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except GoogleGenAiPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error selecting Google GenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Create a new Google GenAI preset for the selected model.
def create_google_genai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        config = data.get("config", {})
        if not model_name:
            return JsonResponse({"error": "Model parameter is required"}, status=400)
        return _preset_mutation_response(
            create_google_genai_preset(
                model_name,
                name=preset_name or None,
                config=config if isinstance(config, dict) else {},
                activate=True,
            )
        )
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except Exception as exc:
        logger.exception("Error creating Google GenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Rename an existing custom Google GenAI preset.
def rename_google_genai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        preset_name = str(data.get("name", "") or "").strip()
        if not model_name or not preset_id or not preset_name:
            return JsonResponse({"error": "Model, preset_id and name are required"}, status=400)
        return _preset_mutation_response(rename_google_genai_preset(model_name, preset_id, preset_name))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except GoogleGenAiPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error renaming Google GenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Delete an existing custom Google GenAI preset and fall back to the default one.
def delete_google_genai_preset_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
        model_name = str(data.get("model", "") or "").strip()
        preset_id = str(data.get("preset_id", "") or "").strip()
        if not model_name or not preset_id:
            return JsonResponse({"error": "Model and preset_id are required"}, status=400)
        return _preset_mutation_response(delete_google_genai_preset(model_name, preset_id))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except GoogleGenAiPreset.DoesNotExist as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    except Exception as exc:
        logger.exception("Error deleting Google GenAI preset")
        return JsonResponse({"error": str(exc)}, status=500)


# Runtime settings API

# Read or update the allowed runtime settings and return the resulting payload.
def runtime_settings_api(request):
    if request.method == "GET":
        return JsonResponse(_build_runtime_settings_payload())

    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    # Only these settings can be changed through this endpoint.
    allowed_keys = {
        "llm-engine",
        "lms_url",
        "openai_url",
        "openai_api_key",
        "google_genai_url",
        "google_genai_api_key",
    }

    # Return whether the payload looks like a masked placeholder, not a real key.
    def _is_masked_api_key(value: str) -> bool:
        raw = str(value or "")
        stripped = raw.strip()
        if not stripped:
            return False

        # Password placeholders often arrive as repeated mask glyphs.
        if all(char in {"*", "\u2022", "\u25cf", "\u2219", "\u00b7", "\u25e6"} for char in stripped):
            return True

        lowered = stripped.lower()
        if lowered in {
            "stored api key",
            "stored api key.",
            "stored key",
            "use saved key",
        }:
            return True

        return False

    # Persist only known settings and normalize engine-specific values.
    for raw_key, raw_value in data.items():
        if raw_key not in allowed_keys:
            continue

        if raw_key == "llm-engine":
            value = settings.resolve_enabled_engine(raw_value)
        else:
            value = str(raw_value or "").strip()
            if raw_key in {"openai_api_key", "google_genai_api_key"} and _is_masked_api_key(value):
                # Ignore UI mask placeholders so they never overwrite real keys.
                continue

        settings.set(raw_key, value)

    # Keep model metadata warm when only the active engine changes.
    if (allowed_keys - {"llm-engine"}).intersection(data):
        _clear_model_metadata_caches()

    return JsonResponse(_build_runtime_settings_payload())


# Browser portal control APIs

# Return the runtime folders that hold browser portal sessions (state.json and events).
def _browser_portal_roots() -> list[Path]:
    return [
        settings.BASE_DIR / "Data" / "runtime" / "browser_portal",
    ]


# Read state.json from a portal root; return None when it is missing, unreadable or not a JSON object.
def _read_browser_portal_state_from(root: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads((root / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


# Return whether a portal state is a "waiting" session that has not passed its deadline (or, without
# one, its last update plus the timeout) by more than a 10 second grace period.
def _is_active_browser_portal_state(payload: dict[str, Any]) -> bool:
    if str(payload.get("status") or "").lower() != "waiting":
        return False
    try:
        updated_at = float(payload.get("updated_at") or 0)
        timeout_seconds = float(payload.get("timeout_seconds") or 45)
        deadline_at = float(payload.get("deadline_at") or 0)
    except (TypeError, ValueError):
        return False
    if deadline_at > 0:
        return time.time() <= deadline_at + 10
    return updated_at > 0 and time.time() <= updated_at + timeout_seconds + 10


# Return the portal root of the most recently updated active session, or None when none is active.
def _active_browser_portal_root() -> Path | None:
    candidates: list[tuple[float, Path]] = []
    for root in _browser_portal_roots():
        payload = _read_browser_portal_state_from(root)
        if payload and _is_active_browser_portal_state(payload):
            try:
                candidates.append((float(payload.get("updated_at") or 0), root))
            except (TypeError, ValueError):
                # An unparsable timestamp makes the root impossible to rank, so it is skipped.
                continue
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


# Return the state of the active portal session, or an {"ok": False, "error": ...} payload when there is
# no active session or its state is invalid.
def _read_browser_portal_state() -> dict[str, Any]:
    root = _active_browser_portal_root()
    if root is None:
        return {"ok": False, "error": "No active browser_wait_for_user session is available."}
    payload = _read_browser_portal_state_from(root)
    return payload if payload else {"ok": False, "error": "Invalid browser portal state."}


# Return the latest frame published by browser_wait_for_user.
def browser_portal_frame_api(request):
    if request.method != "GET":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    payload = _read_browser_portal_state()
    status = 200 if payload.get("ok") else 404
    return JsonResponse(payload, status=status)


# Queue one human portal event for the active browser_wait_for_user loop.
def browser_portal_event_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    try:
        data = _read_json_request_body(request)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    # Validate the event type and that a portal session is waiting for input.
    event_type = str(data.get("type") or "").strip().lower()
    if event_type not in {"click", "scroll", "key", "type", "finish", "click_ref"}:
        return JsonResponse({"error": "Unsupported browser portal event type."}, status=400)

    active_root = _active_browser_portal_root()
    if active_root is None:
        return JsonResponse({"error": "No active browser_wait_for_user session is available."}, status=409)

    # Reject events addressed to a session other than the active one.
    active_state = _read_browser_portal_state_from(active_root) or {}
    active_session_id = str(active_state.get("session_id") or "").strip()
    requested_session_id = str(data.get("session_id") or "").strip()
    if requested_session_id and active_session_id and requested_session_id != active_session_id:
        return JsonResponse({"error": "This browser_wait_for_user session is no longer active."}, status=409)

    # Write the event as a file in the session's events folder, where the waiting tool loop picks it up.
    events_dir = active_root / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    event_id = uuid.uuid4().hex
    event_payload = {
        "id": event_id,
        "created_at": time.time(),
        **data,
        "type": event_type,
    }
    if active_session_id:
        event_payload["session_id"] = active_session_id
    event_path = events_dir / f"event_{int(time.time() * 1000)}_{event_id}.json"
    event_path.write_text(json.dumps(event_payload, ensure_ascii=False), encoding="utf-8")

    # Build the response: a "finish" event marks the portal session as done immediately, any other event
    # returns the current portal state, flagged as queued.
    if event_type == "finish":
        payload = {
            **active_state,
            "ok": True,
            "status": "done",
            "updated_at": time.time(),
            "version": int(time.time() * 1000),
        }
    else:
        payload = _read_browser_portal_state()
    if not payload.get("ok"):
        payload = {"ok": True, "event_id": event_id, "queued": True}
    else:
        payload = {**payload, "event_id": event_id, "queued": True}
    return JsonResponse(payload)


# Preloaded chat page

# Render the main page with a chat id that the client loads on startup.
class ChatView(TemplateView):
    template_name = "main/main.html"

    # Build the preloaded chat page context.
    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        context = super().get_context_data(**kwargs)
        context.update(_build_base_context())
        context["preload_chat_id"] = str(kwargs.get("chat_id", ""))
        return context


# Image search API

# Resolve an inline [[images: ...]] token from an assistant message into a photo row by running the
# mcp-web-search image vertical for one query.
# Deliberately NOT gated on the active model's vision capability: the gallery is
# user-facing chat content — history written by a multimodal model must keep
# rendering after switching to a text-only model. The multimodality gate lives
# where it belongs, on the tool offered to the model (build_ollama_tools).
def image_search_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request method"}, status=405)

    # Read and bound the query parameters (the result limit is clamped to 1..24, default 12).
    data = _read_json_request_body(request)
    query = " ".join(str(data.get("query") or "").split())
    if not query:
        return JsonResponse({"error": "Missing query."}, status=400)

    engine = str(data.get("engine") or "").strip() or None
    model_name = str(data.get("model") or "").strip() or None

    try:
        limit = max(1, min(24, int(data.get("limit") or 12)))
    except (TypeError, ValueError):
        limit = 12

    # Call the web search image tool directly; its failure is reported as a 502 so one bad token never
    # breaks the chat UI.
    try:
        _tools, tool_lookup = tool_registry.build_ollama_tools(
            ["web_search"], engine=engine, model_name=model_name, model_vision=True
        )
        if "web_search__image_search" not in tool_lookup:
            return JsonResponse({"ok": False, "error": "Image search tool is unavailable."}, status=503)
        result = tool_registry.call_ollama_tool(
            tool_lookup,
            "web_search__image_search",
            {"query": query, "limit": limit},
        )
    except Exception as exc:  # noqa: BLE001 — one token must never break the chat UI
        logger.warning("Inline image search failed for %r: %s", query[:120], exc)
        return JsonResponse({"ok": False, "error": "Image search failed."}, status=502)

    # call_ollama_tool hands back either a serialized JSON string (plain results)
    # or the {"_tool_result_content", "_tool_result_structured"} envelope (rich
    # results) — unwrap both before reading the gallery payload.
    payload = result
    if isinstance(payload, str) and payload.strip().startswith("{"):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            payload = None
    if isinstance(payload, dict) and isinstance(payload.get("_tool_result_structured"), dict):
        structured = payload["_tool_result_structured"]
        ui = structured.get("ui") if isinstance(structured.get("ui"), dict) else structured
    else:
        ui = payload.get("ui") if isinstance(payload, dict) else None

    # Log the outcome and return the gallery images with the tool status.
    images = (ui or {}).get("images") if isinstance(ui, dict) else None
    logger.info(
        "Inline image token resolved: query=%r status=%s count=%d",
        query[:120],
        (ui or {}).get("status") if isinstance(ui, dict) else "unparsed",
        len(images or []),
    )
    return JsonResponse({
        "ok": True,
        "query": query,
        "images": images or [],
        "status": (ui or {}).get("status") if isinstance(ui, dict) else "empty",
    })
