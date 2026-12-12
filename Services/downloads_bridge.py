# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from html import unescape
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit

import requests

from Apps.UI.locale_catalog import resolve_effective_locale_from_snapshot, translate, translate_plural
from Services import downloads_cache, huggingface_catalog, ollama_inventory
from Settings.host_theme import load_host_theme

# Cache locations under Data (search results, parsed model details and rendered detail HTML),
# the HTTP timeout in seconds, the cache schema version (a cache file with another version is
# discarded) and the largest variant size in bytes that fits a signed 64-bit integer.
BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "Data" / "downloads_bridge_cache"
DETAIL_CACHE_DIR = CACHE_DIR / "ollama_details"
DETAIL_HTML_CACHE_DIR = CACHE_DIR / "ollama_detail_html"
SEARCH_CACHE_DIR = CACHE_DIR / "ollama_search"
REQUEST_TIMEOUT_SECONDS = 20
CACHE_SCHEMA_VERSION = 1
MAX_VARIANT_SIZE_BYTES = (1 << 63) - 1

# The host can keep a previously returned WebView URL after its catalog snapshot expires.
PREVIEW_MAX_IDLE_SECONDS = 24 * 60 * 60

# Source page and the identity of the official library category.
OLLAMA_SEARCH_URL = "https://ollama.com/search"
OLLAMA_CATEGORY_ID = "ollama-ollama"
OLLAMA_CATEGORY_TITLE = "ASLM Chat - Ollama"
OLLAMA_CATEGORY_DESCRIPTION = "Models published in the official Ollama library"
OLLAMA_GROUP_KEY = OLLAMA_CATEGORY_ID
OLLAMA_TARGET_REF = "ollama_models"

# Version of the JSON protocol spoken with the ASLM host, stamped on every response.
PROTOCOL_VERSION = 1

# Search limits, supported controls, and badges that exclude a model from the catalog.
SEARCH_ITEM_LIMIT = 50
SEARCH_PAGE_LIMIT = 5
SEARCH_TIMEOUT_SECONDS = 12
CAPABILITY_FILTER_PREFIX = "capability:"
CAPABILITY_FILTER_VALUES = ("tools", "vision", "thinking")
EXCLUDED_MODEL_CAPABILITIES = {"embedding", "decision"}

DOWNLOADED_FILTER_KEY = "availability:downloaded"
DOWNLOADED_ITEM_PREFIX = "downloaded:"
LOCAL_VARIANT_PREFIX = "local:"

# Host theme color key used to tint each capability tag (see _build_resources).
CAPABILITY_COLORS = {
    "vision": "SystemOrange",
    "tools": "SystemBlue",
    "thinking": "SystemGreen",
    "cloud": "SystemTeal",
}


# Search query model

# Normalized Ollama search request with free text and selected capability filters.
@dataclass(frozen=True)
class OllamaSearchQuery:
    query_text: str
    capabilities: tuple[str, ...]


# Response helpers

# Build a standard bridge response payload. Only the sections that are passed are included. When
# the response carries items, an item detail or filters, the named assets and colors of the
# items are attached as "resources" and the visible texts are localized.
def _response(
    *,
    success: bool = True,
    categories: list[dict[str, Any]] | None = None,
    items: list[dict[str, Any]] | None = None,
    filters: list[dict[str, Any]] | None = None,
    item_detail: dict[str, Any] | None = None,
    install_manifest: dict[str, Any] | None = None,
    uninstall_manifest: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    # Start with the mandatory fields, then add each optional section that was provided.
    payload: dict[str, Any] = {
        "protocolVersion": PROTOCOL_VERSION,
        "success": success,
        "warnings": warnings or [],
    }
    if categories is not None:
        payload["categories"] = categories
    if items is not None:
        payload["items"] = items
    if filters is not None:
        payload["filters"] = filters
    if item_detail is not None:
        payload["itemDetail"] = item_detail
    if install_manifest is not None:
        payload["installManifest"] = install_manifest
    if uninstall_manifest is not None:
        payload["uninstallManifest"] = uninstall_manifest
    if error:
        payload["error"] = error

    # Attach icons and colors for the items and the detail, and localize at the response boundary.
    owners = [*(items or []), *([item_detail] if item_detail else [])]
    resources = _build_resources(owners) if owners else None
    if resources:
        payload["resources"] = resources
    return _localize_response(payload) if owners or filters is not None else payload


# Resolve named assets and the current host palette when sending a response, not when caching items.
# Return the "resources" section ({"colors": ..., "icons": ...}, empty parts omitted) and set
# textColor/backgroundColor keys on the detail and tag fields that use a capability color.
def _build_resources(owners: list[dict[str, Any]]) -> dict[str, Any]:
    # Read the host palette and the surface color the tag backgrounds are blended with.
    theme = load_host_theme() or {}
    palette = theme.get("colors") or {}
    if not isinstance(palette, dict):
        palette = {}
    surface = _color_channels(palette.get("BackgroundSecondary"))
    colors: dict[str, str] = {}
    icons: dict[str, dict[str, str]] = {}

    # Capability icons get a text color from the palette and a background that mixes that color
    # (1 part) with the surface (4 parts); the downloads and update icons only need their image.
    for owner in owners:
        for field in [*owner.get("details", []), *owner.get("tags", [])]:
            icon = field.get("icon")
            if icon in CAPABILITY_COLORS:
                icons[icon] = {"path": f"Apps/UI/static/img/capabilities/{icon}.png"}
                color_key = CAPABILITY_COLORS[icon]
                foreground = _color_channels(palette.get(color_key))
                if foreground is not None:
                    colors[color_key] = "#" + "".join(f"{channel:02X}" for channel in foreground)
                    field["textColor"] = color_key
                    if surface is not None:
                        background_key = f"{color_key}Background"
                        colors[background_key] = "#" + "".join(
                            f"{(front + 4 * back + 2) // 5:02X}" for front, back in zip(foreground, surface)
                        )
                        field["backgroundColor"] = background_key
            elif icon in {"downloads", "update"}:
                icons[icon] = {"path": f"Apps/UI/static/img/info/{icon}.png"}
    return {key: value for key, value in {"colors": colors, "icons": icons}.items() if value}


# Host palette values use RGB or MAUI ARGB hex, with alpha first.
# Return the (alpha, red, green, blue) channels (alpha 255 for RGB), or None for any other value.
def _color_channels(value: Any) -> tuple[int, ...] | None:
    if not isinstance(value, str) or not re.fullmatch(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", value):
        return None
    body = value[1:]
    if len(body) == 6:
        body = "FF" + body
    return tuple(int(body[index:index + 2], 16) for index in range(0, 8, 2))


# Request helpers

# Read and validate the JSON request from stdin. Return an empty dict when the input is empty,
# invalid JSON or not a JSON object.
def _read_request() -> dict[str, Any]:
    raw_payload = sys.stdin.read().strip()
    if not raw_payload:
        return {}

    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError:
        # A malformed request is handled like an empty one; the caller reports the missing fields.
        return {}

    return payload if isinstance(payload, dict) else {}


# Text normalization helpers

# Normalize text into a single readable line.
def _normalize_text(value: str | None) -> str:
    return " ".join(str(value or "").replace("\xa0", " ").split())


# Normalize bullet-style separators while preserving empty columns in variant rows.
def _normalize_separator(value: str) -> str:
    normalized = str(value or "").replace("\u00b7", "|").replace("\u2022", "|")
    return " | ".join(part.strip() for part in normalized.split("|"))


# Normalize a filter key for comparisons.
def _normalize_filter_key(value: str | None) -> str:
    return _normalize_text(value).lower()


# Normalize the values, drop empty ones and remove duplicates (case-insensitive) while keeping the
# first occurrence.
def _deduplicate_preserving_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduplicated: list[str] = []

    for value in values:
        normalized = _normalize_text(value)
        if not normalized:
            continue

        identity = normalized.lower()
        if identity in seen:
            continue

        seen.add(identity)
        deduplicated.append(normalized)

    return deduplicated


# Parse an integer from mixed text.
def _parse_int(value: str) -> int:
    digits = re.sub(r"[^0-9]", "", _normalize_text(value))
    return int(digits) if digits else 0


# Cache helpers

# Sweep old provider snapshots and preview files that have not been served recently.
def _prune_disk_cache() -> None:
    for directory in (SEARCH_CACHE_DIR, DETAIL_CACHE_DIR, huggingface_catalog.CACHE_DIR):
        downloads_cache.prune(directory, "*.json")
    downloads_cache.prune(DETAIL_HTML_CACHE_DIR, "*.html", PREVIEW_MAX_IDLE_SECONDS, keep=_cached_preview_paths)


# Preserve local README files referenced by snapshots that can still be returned from cache.
def _cached_preview_paths() -> set[Path]:
    paths = set()
    for path in DETAIL_CACHE_DIR.glob("*.json"):
        detail = downloads_cache.read_json(path)
        if detail is None or detail.get("_cacheSchema") != CACHE_SCHEMA_VERSION:
            continue
        blocks = detail.get("blocks")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if isinstance(block, dict) and block.get("format") == "html-file":
                content_url = block.get("contentUrl")
                if isinstance(content_url, str) and content_url:
                    paths.add(Path(content_url))
    return paths


# Read a fresh snapshot and check that its fields and local previews can still be displayed.
def _read_cache(path: Path) -> Any | None:
    payload = downloads_cache.read_json(path)
    if payload is None or payload.get("_cacheSchema") != CACHE_SCHEMA_VERSION:
        return None
    payload.pop("_cacheSchema")

    try:
        # Normalize category IDs and rebuild caches with incompatible display fields.
        for item in payload.get("items", [payload]):
            item["categoryId"] = OLLAMA_CATEGORY_ID
            item["groupKey"] = OLLAMA_GROUP_KEY
            if "detail" in item:
                return None
            for key in ("details", "tags"):
                fields = item.get(key)
                if fields is not None and (not isinstance(fields, list) or
                                           any(not isinstance(field, dict) for field in fields)):
                    return None
            for variant in item.get("variants", []):
                if any(key in variant for key in ("detail", "details", "tags", "version", "installedVersion")):
                    return None
                if type(variant.get("hasSize")) is not bool or type(variant.get("size")) is not int:
                    return None
                if not 0 <= variant["size"] <= MAX_VARIANT_SIZE_BYTES or (not variant["hasSize"] and variant["size"] != 0):
                    return None
            for block in item.get("blocks", []):
                if block.get("format") == "html-file" and not Path(block.get("contentUrl") or "").is_file():
                    return None
        return payload
    except Exception:
        # A corrupt or unexpectedly shaped cache file is the same as a cache miss.
        return None


# Write a JSON cache payload together with the current schema version.
def _write_cache(path: Path, payload: Any) -> None:
    text = json.dumps({**payload, "_cacheSchema": CACHE_SCHEMA_VERSION}, ensure_ascii=False, indent=2)
    downloads_cache.write_text(path, text)


# Resource key helpers

# Build a resource key for a model variant.
def _variant_resource_key(slug: str, tag: str) -> str:
    normalized_tag = _normalize_text(tag)
    return f"ollama:{slug}:{normalized_tag}" if normalized_tag else f"ollama:{slug}"


# Extract the slug portion from a resource key.
def _resource_key_to_slug(resource_key: str) -> str:
    normalized = str(resource_key or "").strip()
    if normalized.startswith("ollama:"):
        return normalized.partition(":")[2].strip()
    return normalized


# Platform and runtime format

# Resolve the host OS family ("macos", "windows", "linux" or "other") for model-format filtering.
# Ollama publishes classic (CUDA/Vulkan/Metal-via-llama.cpp) tags and macOS MLX tags side by side
# (e.g. gemma4:12b vs gemma4:12b-mlx). The downloads bridge runs on the user machine via ASLM, so
# it filters by the local OS: Windows, Linux and other hosts get classic tags only (no MLX), and
# macOS gets MLX tags only.
def _host_platform_family() -> str:
    system = platform.system().strip().lower()
    if system == "darwin" or sys.platform == "darwin":
        return "macos"
    if system == "windows" or sys.platform.startswith("win"):
        return "windows"
    if system == "linux" or sys.platform.startswith("linux"):
        return "linux"
    return "other"


# Report whether this host should only see MLX model builds.
def _host_wants_mlx_variants() -> bool:
    return _host_platform_family() == "macos"


# Return True when a model ref/tag denotes an MLX (Apple Silicon) build.
def _is_mlx_model_ref(value: str | None) -> bool:
    text = _normalize_text(value).lower()
    if not text:
        return False
    if text.startswith("ollama:"):
        text = text[len("ollama:") :].strip()

    # Prefer the tag segment when the ref is slug:tag.
    tag = text.split(":", 1)[1].strip() if ":" in text else text
    if not tag:
        return False

    # Common Ollama MLX tags: "12b-mlx", "e2b-mlx", rarely bare "mlx".
    if tag == "mlx" or tag.endswith("-mlx"):
        return True

    # Defensive: mlx as a discrete hyphen segment (foo-mlx-bar).
    if re.search(r"(^|-)mlx($|-)", tag):
        return True
    return False


# Return True when a parsed variant payload is an MLX build.
def _variant_is_mlx(variant: dict[str, Any] | None) -> bool:
    if not isinstance(variant, dict):
        return False
    if _is_mlx_model_ref(str(variant.get("resourceKey") or "")):
        return True
    if _is_mlx_model_ref(str(variant.get("title") or "")):
        return True
    return False


# Keep only variants that match the host platform (classic vs MLX) and renumber their sortOrder
# from zero. The input dicts are copied, not modified.
def _filter_variants_for_host(variants: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    wants_mlx = _host_wants_mlx_variants()
    filtered: list[dict[str, Any]] = []
    for variant in variants or []:
        if not isinstance(variant, dict):
            continue
        is_mlx = _variant_is_mlx(variant)
        if wants_mlx and not is_mlx:
            continue
        if not wants_mlx and is_mlx:
            continue
        next_variant = dict(variant)
        next_variant["sortOrder"] = len(filtered)
        filtered.append(next_variant)
    return filtered


# Pick the default variant resource key after platform filtering: the "latest" variant when
# there is one, otherwise the first variant, or an empty string when there are none.
def _select_default_variant_key(variants: list[dict[str, Any]]) -> str:
    if not variants:
        return ""
    for variant in variants:
        key = str(variant.get("resourceKey") or "")
        title = str(variant.get("title") or "").strip().lower()
        if key.endswith(":latest") or title == "latest":
            return key
    return str(variants[0].get("resourceKey") or "")


# Apply host variant filtering and summarize the context lengths of the variants still offered.
def _apply_platform_variant_filter(detail: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(detail or {})
    variants = normalized.get("variants")
    if not isinstance(variants, list):
        return normalized

    filtered = _filter_variants_for_host(variants)
    normalized["variants"] = filtered
    normalized["defaultVariantResourceKey"] = _select_default_variant_key(filtered)
    if "variantCount" in normalized:
        normalized["variantCount"] = len(filtered)

    # Context length belongs to the variant on Ollama. A family can contain multiple model sizes.
    lengths = [
        length for variant in filtered
        if type(length := variant.pop("_contextLength", None)) is int and length > 0
    ]
    if lengths:
        lower = huggingface_catalog.compact_count(min(lengths), whole=True)
        upper = huggingface_catalog.compact_count(max(lengths), whole=True)
        normalized["details"] = [
            *(normalized.get("details") or []),
            {"text": lower if lower == upper else f"{lower} - {upper}", "labelKey": "parameters.num_ctx.label"},
        ]
    return normalized


# Reject install of a format that cannot run on this host: raise ValueError for a non-MLX model
# on macOS or an MLX model elsewhere. Empty and tag-less keys are accepted.
def _assert_resource_allowed_on_host(resource_key: str) -> None:
    normalized = _normalize_text(resource_key)
    if not normalized:
        return

    model_ref = normalized[len("ollama:") :].strip() if normalized.lower().startswith("ollama:") else normalized

    # Family-only keys (no tag) are allowed; the UI should prefer a variant key.
    if ":" not in model_ref:
        return

    is_mlx = _is_mlx_model_ref(normalized)
    wants_mlx = _host_wants_mlx_variants()
    family = _host_platform_family()

    if wants_mlx and not is_mlx:
        raise ValueError(
            f"Model '{model_ref}' is not an MLX build. "
            "On macOS the downloads catalog only installs MLX variants."
        )
    if not wants_mlx and is_mlx:
        raise ValueError(
            f"Model '{model_ref}' is an MLX (Apple Silicon) build. "
            f"On {family} the downloads catalog only installs classic CUDA/Vulkan variants."
        )


# Cache path helpers

# Resolve the JSON detail cache path for a slug.
def _detail_cache_path(slug: str) -> Path:
    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", slug)
    return DETAIL_CACHE_DIR / f"{safe_slug}.json"


# Resolve the HTML detail cache path for a rendered block. The name combines the sanitized slug and
# block id with the theme fingerprint and the content digest (each cut to 16 characters), so a
# changed theme or content produces a new file instead of reusing a stale one.
def _detail_html_cache_path(
    slug: str,
    block_id: str,
    content_digest: str,
    theme_fingerprint: str,
) -> Path:
    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", slug)
    safe_block_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", block_id)
    safe_theme = re.sub(r"[^a-zA-Z0-9._-]+", "_", theme_fingerprint or "default")[:16]
    safe_content = re.sub(r"[^a-zA-Z0-9._-]+", "_", content_digest or "content")[:16]
    return DETAIL_HTML_CACHE_DIR / f"{safe_slug}_{safe_block_id}_{safe_theme}_{safe_content}.html"


# Default dark preview shell tokens (match the base ASLM-Chat palette when the host theme is absent).
_DEFAULT_PREVIEW_THEME: dict[str, str] = {
    "color_scheme": "dark",
    "bg": "#1c1c1e",
    "surface": "#232326",
    "surface_strong": "#2c2c2e",
    "border": "#38383a",
    "text": "#ffffff",
    "muted": "rgba(235, 235, 245, 0.72)",
    "link": "#0a84ff",
    "fingerprint": "default-dark",
}


# Load host-theme tokens for standalone preview HTML documents. The result carries a fingerprint
# (hash of the rendered shell) that is part of the HTML cache file name.
def _resolve_preview_theme() -> dict[str, str]:
    tokens = dict(_DEFAULT_PREVIEW_THEME)
    try:
        # Reuse the same host palette mapping as the chat UI.
        from Apps.UI.host_theme_bridge import resolve_preview_document_theme

        resolved = resolve_preview_document_theme()
        if isinstance(resolved, dict) and resolved.get("bg") and resolved.get("text"):
            tokens = dict(resolved)
    except Exception:
        # Bridge must stay available even if the theme module is missing.
        pass

    # Include the rendered shell so CSS changes also refresh already-cached Readmes.
    shell = _build_html_document("", "", "", tokens)
    tokens["fingerprint"] = hashlib.sha256(shell.encode("utf-8")).hexdigest()[:16]
    return tokens


# Escape a CSS color/token value for safe interpolation into a style block.
def _css_token(value: str, fallback: str) -> str:
    text = str(value or "").strip() or fallback

    # Preview tokens are always resolved host colors or hardcoded defaults; still
    # strip characters that could break out of a CSS declaration.
    return re.sub(r"[^#(),.%a-zA-Z0-9\s_-]", "", text) or fallback


# URL helpers

# Resolve the Ollama page path for a model slug.
def _resolve_model_page_path(slug: str) -> str:
    normalized_slug = _normalize_text(slug).strip("/")
    if not normalized_slug:
        return "/library"

    return f"/{normalized_slug}" if "/" in normalized_slug else f"/library/{normalized_slug}"


# Resolve the absolute Ollama page URL for a model slug.
def _resolve_model_page_url(slug: str) -> str:
    return f"https://ollama.com{_resolve_model_page_path(slug)}"


# Keep the former default query's cache path so it can be used if the first paged request fails.
def _search_cache_path(search_query: OllamaSearchQuery) -> Path:
    identity = json.dumps(
        {
            "q": search_query.query_text,
            "sort": "popular",
            "capabilities": list(search_query.capabilities),
        },
        ensure_ascii=True,
        sort_keys=True,
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    return SEARCH_CACHE_DIR / f"{digest}.json"


# HTTP helpers

# Request text content from a remote page. Continuation requests ask for an HTMX fragment.
def _request_text(
    url: str,
    params: list[tuple[str, str]] | None = None,
    *,
    timeout: float = REQUEST_TIMEOUT_SECONDS,
    fragment: bool = False,
) -> str:
    import requests

    headers = {"User-Agent": "ASLM-Chat Downloads Bridge"}
    if fragment:
        headers["HX-Request"] = "true"
    response = requests.get(
        url,
        params=params or None,
        timeout=timeout,
        headers=headers,
    )
    response.raise_for_status()
    return response.text


# Build a BeautifulSoup parser lazily so metadata-only bridge calls stay cheap.
def _make_soup(markup: str) -> Any:
    from bs4 import BeautifulSoup

    return BeautifulSoup(markup, "html.parser")


# Resolve a relative URL against the current page.
def _absolutize_url(candidate: str | None, base_url: str) -> str:
    normalized = _normalize_text(candidate)
    return urljoin(base_url, normalized) if normalized else ""


# Payload formatting helpers

# Localize only at the response boundary: disk caches retain Ollama's original labels.
# Return a localized copy: the sort filter titles, the download counts and update times of the
# items, and the "text"/"image" words in variant summaries.
def _localize_response(payload: dict[str, Any]) -> dict[str, Any]:
    localized = deepcopy(payload)
    locale = resolve_effective_locale_from_snapshot()

    # Resolve translated sort labels and preserve labels defined by the provider as the fallback.
    for entry in localized.get("filters", []):
        key = entry.get("key", "")
        if key.startswith("sort:") or key == DOWNLOADED_FILTER_KEY:
            entry["title"] = translate(
                f"downloadsBridge.filters.{key.split(':', 1)[1]}", locale=locale, fallback=entry["title"],
            )

    # Items and the item detail share the same field layout.
    owners = [*localized.get("items", [])]
    if localized.get("itemDetail") is not None:
        owners.append(localized["itemDetail"])
    for owner in owners:
        for field in owner.get("details", []):
            text = _normalize_text(field.get("text"))
            if label_key := field.pop("labelKey", None):
                if label_key == "parameters.num_ctx.label" and re.fullmatch(r"[0-9]+", text):
                    text = huggingface_catalog.compact_count(int(text), whole=True)
                field["text"] = f"{translate(label_key, locale=locale)} {text}"
            elif field.get("icon") == "downloads":
                # Turn "1.2M downloads" into a plural-aware localized text, but only when the
                # count expands to a whole number; otherwise keep the original label.
                match = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?\s*[KMBT]?)\s+(?:downloads?|pulls?)", text, re.IGNORECASE)
                if match:
                    display_count = match.group(1)
                    number = display_count.replace(",", "").replace(" ", "").upper()
                    multiplier = 1000 ** ("KMBT".index(number[-1]) + 1) if number[-1] in "KMBT" else 1
                    count = Decimal(number[:-1] if multiplier != 1 else number) * multiplier
                    if count == count.to_integral_value():
                        field["text"] = translate_plural(
                            "downloadsBridge.downloads", int(count), locale=locale, display_count=display_count,
                        )
            elif field.get("icon") == "update":
                field["text"] = _localize_updated_text(text, locale)

        # Variant summaries mention the supported input types ("text", "image").
        for variant in owner.get("variants", []):
            variant.pop("_blobDigest", None)
            variant.pop("_importFiles", None)
            variant["summary"] = re.sub(
                r"\b(text|image)\b",
                lambda match: translate(f"downloadsBridge.summary.{match.group().lower()}", locale=locale),
                str(variant.get("summary") or ""),
                flags=re.IGNORECASE,
            )
    return localized


# Preserve unknown provider labels; never invent a timestamp for an unrecognized value.
# Known phrases ("just now", "yesterday", "3 days ago", ...) are translated for the locale.
def _localize_updated_text(value: str, locale: str) -> str:
    stripped = _strip_leading_label(value, ("updated",))
    normalized = stripped.lower()
    if re.match(r"\d{4}-\d{2}-\d{2}t", normalized):
        normalized = _relative_update_text(stripped)
    aliases = {
        "now": "justNow",
        "just now": "justNow",
        "a few seconds ago": "fewSecondsAgo",
        "less than a minute ago": "lessThanMinuteAgo",
        "today": "today",
        "yesterday": "yesterday",
    }
    if normalized in aliases:
        return translate(f"downloadsBridge.updated.{aliases[normalized]}", locale=locale)
    match = re.fullmatch(r"(\d+|an?)\s+(year|month|week|day|hour|minute|second)s?\s+ago", normalized)
    if match:
        count, unit = match.groups()
        return translate_plural(
            f"downloadsBridge.updated.{unit}", 1 if count in {"a", "an"} else int(count), locale=locale,
        )
    return value


# Express an API timestamp as an age for the same locale and plural rules as Ollama's labels.
def _relative_update_text(value: str) -> str:
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        # Preserve unexpected date formats as supplied by the provider.
        return value
    if timestamp.tzinfo is None:
        return value

    elapsed = (datetime.now(timezone.utc) - timestamp).total_seconds()
    for unit, seconds in (
        ("year", 365 * 86400), ("month", 30 * 86400), ("week", 7 * 86400), ("day", 86400),
        ("hour", 3600), ("minute", 60),
    ):
        if elapsed >= seconds:
            count = int(elapsed // seconds)
            return f"{count} {unit}{'s' if count != 1 else ''} ago"
    return "just now"


# Keep individual counters separate; the host decides how to lay them out.
def _build_details(pull_count: str, updated_text: str) -> list[dict[str, Any]]:
    return [
        {"text": text, "showInCatalog": True, "icon": icon}
        for text, icon in (
            (f"{pull_count} downloads" if pull_count else "", "downloads"),
            (updated_text, "update"),
        )
        if text
    ]


# Build tag fields from capability names; duplicates are removed and the known capabilities get
# an icon and are shown in the catalog.
def _build_tags(values: list[str]) -> list[dict[str, Any]]:
    return [
        {"text": value, **({"icon": value.lower(), "showInCatalog": True} if value.lower() in CAPABILITY_COLORS else {})}
        for value in _deduplicate_preserving_order(values)
    ]


# Build the static Ollama category payload.
def _build_ollama_category() -> dict[str, Any]:
    return {
        "id": OLLAMA_CATEGORY_ID,
        "title": OLLAMA_CATEGORY_TITLE,
        "description": OLLAMA_CATEGORY_DESCRIPTION,
        "groupKey": OLLAMA_GROUP_KEY,
        "targetRef": OLLAMA_TARGET_REF,
        "sortOrder": 10,
    }


# Build the supported filters that the provider exposes, in catalog order.
def _build_search_filters(available_keys: set[str], search_query: OllamaSearchQuery) -> list[dict[str, Any]]:
    return [
        {
            "key": key,
            "title": value.title(),
            "kind": "capability",
            "selected": value in search_query.capabilities,
            "sortOrder": 100 + index,
        }
        for index, value in enumerate(CAPABILITY_FILTER_VALUES)
        if (key := f"{CAPABILITY_FILTER_PREFIX}{value}") in available_keys
    ]


# HTML rendering helpers

# Build a standalone HTML document for preview blocks: the themed page shell around the inner
# HTML. The page URL becomes the base href so relative links keep working offline, and every
# theme value is sanitized before it is interpolated into the style block.
def _build_html_document(
    inner_html: str,
    page_url: str,
    title: str,
    theme: dict[str, str] | None = None,
) -> str:
    # Resolve the theme tokens, falling back to the default dark palette for missing or unsafe values.
    tokens = theme or _resolve_preview_theme()
    defaults = _DEFAULT_PREVIEW_THEME
    color_scheme = _css_token(tokens.get("color_scheme", ""), defaults["color_scheme"])
    if color_scheme not in {"light", "dark"}:
        color_scheme = defaults["color_scheme"]
    bg = _css_token(tokens.get("bg", ""), defaults["bg"])
    surface = _css_token(tokens.get("surface", ""), defaults["surface"])
    surface_strong = _css_token(tokens.get("surface_strong", ""), defaults["surface_strong"])
    border = _css_token(tokens.get("border", ""), defaults["border"])
    text = _css_token(tokens.get("text", ""), defaults["text"])
    link = _css_token(tokens.get("link", ""), defaults["link"])

    # Escape the title for the <title> element.
    safe_title = (
        str(title or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    # The page template: CSS variables from the theme tokens, then typography, code, table and
    # image styles for the README content (doubled braces are literal CSS braces in the f-string).
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="{color_scheme}">
  <base href="{page_url}">
  <title>{safe_title}</title>
  <style>
    :root {{
      color-scheme: {color_scheme};
      --bg: {bg};
      --surface: {surface};
      --surface-strong: {surface_strong};
      --border: {border};
      --text: {text};
      --link: {link};
    }}

    * {{
      box-sizing: border-box;
    }}

    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: "Segoe UI", "Open Sans", sans-serif;
      line-height: 1.58;
      font-size: 14px;
    }}

    body {{
      padding: 8px 12px 20px;
    }}

    .content {{
      max-width: none;
    }}

    h1, h2, h3, h4, h5, h6 {{
      color: var(--text);
      margin: 1.15em 0 0.55em;
      line-height: 1.22;
      font-weight: 700;
    }}

    h1:first-child, h2:first-child, h3:first-child {{
      margin-top: 0;
    }}

    p, ul, ol, blockquote, pre {{
      margin: 0 0 14px;
      color: var(--text);
    }}

    strong, b {{
      color: var(--text);
    }}

    a {{
      color: var(--link);
      text-decoration: none;
    }}

    a:hover {{
      text-decoration: underline;
    }}

    code {{
      font-family: "Cascadia Code", "Consolas", monospace;
      font-size: 0.92em;
      background: var(--surface);
      color: var(--text);
      padding: 2px 6px;
      border-radius: 7px;
    }}

    pre {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      overflow: auto;
      color: var(--text);
    }}

    pre code {{
      background: transparent;
      padding: 0;
      border-radius: 0;
    }}

    ul, ol {{
      padding-left: 22px;
    }}

    li {{
      margin: 6px 0;
      color: var(--text);
    }}

    img {{
      display: block;
      max-width: 100%;
      height: auto;
      margin: 16px auto;
      border-radius: 14px;
    }}

    .table-wrap {{
      width: 100%;
      max-width: 100%;
      overflow-x: auto;
      overflow-y: hidden;
      margin: 16px 0;
      padding-bottom: 2px;
    }}

    table {{
      width: max-content !important;
      min-width: 0 !important;
      max-width: none !important;
      border-collapse: collapse;
      margin: 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      display: table !important;
    }}

    thead, tbody {{
      width: auto;
    }}

    th, td {{
      border-bottom: 1px solid var(--border);
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
      white-space: nowrap;
      color: var(--text);
      font-size: 13px;
    }}

    th {{
      color: var(--text);
      background: var(--surface-strong);
      font-weight: 600;
    }}

    tr:last-child td {{
      border-bottom: 0;
    }}

    blockquote {{
      border-left: 3px solid var(--border);
      padding-left: 12px;
      color: var(--text);
    }}

    hr {{
      border: 0;
      border-top: 1px solid var(--border);
      margin: 18px 0;
    }}
  </style>
</head>
<body>
  <div class="content">
    {inner_html}
  </div>
</body>
</html>"""


# Pull the themed body content back out of a previously written preview HTML file.
# Return an empty string when the document cannot be parsed or has no content container.
def _extract_preview_inner_html(document: str) -> str:
    try:
        soup = _make_soup(document)
    except Exception:
        # An unparsable cached file is treated as having no content; the caller falls back to other sources.
        return ""
    content = soup.select_one("div.content")
    if content is None:
        return ""
    return content.decode_contents()


# Write a themed standalone HTML file for one preview block and return its path. An existing file
# for the same content and theme is reused, because the file name encodes both.
def _write_themed_preview_file(
    *,
    slug: str,
    block_id: str,
    title: str,
    inner_html: str,
    page_url: str,
    theme: dict[str, str] | None = None,
) -> str:
    tokens = theme or _resolve_preview_theme()
    theme_fingerprint = str(tokens.get("fingerprint") or "default")
    content_digest = hashlib.sha256(inner_html.encode("utf-8")).hexdigest()[:16]
    cache_path = _detail_html_cache_path(slug, block_id, content_digest, theme_fingerprint)

    if not downloads_cache.reuse_preview(cache_path):
        html_document = _build_html_document(inner_html, page_url, title, tokens)
        downloads_cache.write_text(cache_path, html_document)

    return str(cache_path)


# Normalize a rendered HTML block (absolute media and link URLs, scrollable tables) and cache it
# as a themed HTML file. Return the file path.
def _create_html_block_file(slug: str, block_id: str, title: str, node_html: str, page_url: str) -> str:
    fragment = _make_soup(node_html)

    # Normalize media links so cached files keep working offline.
    for node in fragment.select("[src]"):
        node["src"] = _absolutize_url(node.get("src"), page_url)

    # Anchor links stay in-page links on the source page; other links become absolute.
    for node in fragment.select("[href]"):
        href = _normalize_text(node.get("href"))
        if href.startswith("#"):
            node["href"] = page_url + href
        else:
            node["href"] = _absolutize_url(href, page_url)

    # Wrap raw tables to preserve layout inside the embedded preview.
    for table in list(fragment.select("table")):
        parent_classes = table.parent.get("class", []) if table.parent else []
        if "table-wrap" in parent_classes:
            continue

        wrapper = fragment.new_tag("div", attrs={"class": "table-wrap"})
        table.wrap(wrapper)

    return _write_themed_preview_file(
        slug=slug,
        block_id=block_id,
        title=title,
        inner_html=fragment.decode_contents(),
        page_url=page_url,
    )


# Rebuild html-file preview paths so cached details follow the current host theme.
# The detail dict is updated in place and returned.
def _retheme_detail_html_blocks(detail: dict[str, Any], slug: str) -> dict[str, Any]:
    blocks = detail.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        return detail

    theme = _resolve_preview_theme()
    theme_fp = str(theme.get("fingerprint") or "default")
    page_url = _normalize_text(detail.get("homepageUrl")) or _resolve_model_page_url(slug)
    updated_blocks: list[Any] = []

    for block in blocks:
        # Only blocks in the html-file format carry a themed file; everything else is kept as is.
        if not isinstance(block, dict):
            updated_blocks.append(block)
            continue

        next_block = dict(block)
        if _normalize_filter_key(next_block.get("format")) != "html-file":
            updated_blocks.append(next_block)
            continue

        content_url = _normalize_text(next_block.get("contentUrl"))
        old_path = Path(content_url) if content_url else None

        # Renew the preview's idle time and recover its inner HTML if the theme changed.
        inner_html = ""
        if old_path is not None and (
            downloads_cache.reuse_preview(old_path) if old_path.parent == DETAIL_HTML_CACHE_DIR else old_path.is_file()
        ):
            if theme_fp in old_path.name:
                updated_blocks.append(next_block)
                continue
            try:
                inner_html = _extract_preview_inner_html(old_path.read_text(encoding="utf-8"))
            except OSError:
                # An unreadable old file is handled like a missing one (inline content fallback below).
                inner_html = ""
        if not inner_html:
            # Fall back to inline markdown/html content when present.
            inner_html = str(next_block.get("content") or "").strip()

        if not inner_html:
            updated_blocks.append(next_block)
            continue

        block_id = _normalize_text(next_block.get("id")) or "readme"
        title = _normalize_text(next_block.get("title")) or f"{slug} {block_id}"
        next_block["contentUrl"] = _write_themed_preview_file(
            slug=slug,
            block_id=block_id,
            title=title,
            inner_html=inner_html,
            page_url=page_url,
            theme=theme,
        )
        updated_blocks.append(next_block)

    detail["blocks"] = updated_blocks
    return detail


# Search query helpers

# Keep supported capabilities once each and sort them so equivalent requests share a cache.
def _normalize_search_query(query_text: str, filter_keys: list[str] | None) -> OllamaSearchQuery:
    capabilities: set[str] = set()
    for value in filter_keys or []:
        filter_key = _normalize_filter_key(value)
        if filter_key.startswith(CAPABILITY_FILTER_PREFIX):
            capability = filter_key.removeprefix(CAPABILITY_FILTER_PREFIX).strip()
            if capability in CAPABILITY_FILTER_VALUES:
                capabilities.add(capability)

    return OllamaSearchQuery(
        query_text=_normalize_text(query_text),
        capabilities=tuple(sorted(capabilities)),
    )


# Send search text and one search parameter per selected capability.
def _build_search_params(search_query: OllamaSearchQuery) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = []

    if search_query.query_text:
        params.append(("q", search_query.query_text))

    for capability in search_query.capabilities:
        params.append(("c", capability))

    return params


# Search parsing helpers

# Strip a trailing label from a meta group such as "263.3K Pulls".
def _strip_trailing_label(text: str, labels: tuple[str, ...]) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""

    lower = normalized.lower()
    for label in labels:
        suffix = f" {label.lower()}"
        if lower.endswith(suffix):
            return normalized[: -len(suffix)].strip()
        if lower == label.lower():
            return ""
    return normalized


# Strip a leading label from a meta group such as "Updated 3 weeks ago".
def _strip_leading_label(text: str, labels: tuple[str, ...]) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""

    lower = normalized.lower()
    for label in labels:
        prefix = f"{label.lower()} "
        if lower.startswith(prefix):
            return normalized[len(prefix) :].strip()
        if lower == label.lower():
            return ""
    return normalized


# Extract pull/tag/updated meta from one Ollama search card (current + legacy markup).
# Return the (pull count, tag count, updated) texts with their labels removed, empty when absent.
def _extract_search_card_meta(list_item: Any) -> tuple[str, str, str]:
    pull_count_text = ""
    tag_count_text = ""
    updated_text = ""

    # Current Ollama cards expose labeled icon+text groups without x-test attributes.
    for group in list_item.select("span.flex.items-center"):
        group_text = _normalize_text(group.get_text(" ", strip=True))
        if not group_text:
            continue
        lower = group_text.lower()

        if "pull" in lower or "download" in lower:
            pull_count_text = _strip_trailing_label(group_text, ("pulls", "pull", "downloads", "download"))
            continue
        if re.search(r"\btags?\b", lower):
            tag_count_text = _strip_trailing_label(group_text, ("tags", "tag"))
            continue
        if "updated" in lower or re.search(r"\bago\b", lower) or lower in {"today", "yesterday", "just now", "now"}:
            updated_text = _strip_leading_label(group_text, ("updated",))
            if not updated_text:
                updated_text = group_text
            continue

    # Legacy x-test selectors kept as a fallback for older cached HTML.
    if not pull_count_text:
        node = list_item.select_one("[x-test-pull-count]")
        pull_count_text = _normalize_text(node.get_text(" ", strip=True) if node else "")
    if not tag_count_text:
        node = list_item.select_one("[x-test-tag-count]")
        tag_count_text = _normalize_text(node.get_text(" ", strip=True) if node else "")
    if not updated_text:
        node = list_item.select_one("[x-test-updated]")
        updated_text = _normalize_text(node.get_text(" ", strip=True) if node else "")

    return pull_count_text, tag_count_text, updated_text


# Read the enabled capability controls from the first search page.
def _parse_filter_payloads(soup: Any, search_query: OllamaSearchQuery) -> list[dict[str, Any]]:
    available_keys = {
        f"{CAPABILITY_FILTER_PREFIX}{_normalize_filter_key(checkbox['value'])}"
        for checkbox in soup.select("input[type='checkbox' i][name='c' i][value]:enabled")
    }
    return _build_search_filters(available_keys, search_query)


# Parse model cards from the Ollama search page into compact catalog items, one per model family.
# Cards that are not library links, point to a tag or repeat a slug are skipped.
def _parse_search_items(soup: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    # Current library search uses a plain role=list grid. Keep legacy x-test cards
    # as a fallback so older cached HTML still parses if present.
    list_items = soup.select("ul[role='list'] > li")
    if not list_items:
        list_items = soup.select("li[x-test-model]")
    if not list_items:
        list_items = soup.select("ul.grid > li")
    if not list_items:
        # Ollama serves subsequent pages as top-level list items.
        list_items = soup.find_all("li", recursive=False)

    for index, list_item in enumerate(list_items):
        # Resolve the card identity from its main library link.
        anchor = list_item.select_one("a[href^='/library/'], a[href*='/library/']")
        if anchor is None:
            anchor = list_item.select_one("a[href]")
        if anchor is None:
            continue

        href = _normalize_text(anchor.get("href"))
        if not href.startswith("/"):
            continue

        if href.startswith("/library/"):
            slug = href.removeprefix("/library/").strip("/")
        else:
            # Ignore non-library links that can appear in the same list shell.
            continue

        # Cards are family-level only; skip accidental tag deep-links.
        if not slug or ":" in slug or slug in seen_slugs:
            continue

        # Read the visible card content (new markup first, legacy selectors second).
        title_node = (
            list_item.select_one("h2")
            or list_item.select_one("[x-test-search-response-title]")
        )
        title = _normalize_text(title_node.get_text(" ", strip=True) if title_node else "")

        header_container = list_item.select_one("div[title]") or anchor.find("div", attrs={"title": True})
        if not title and header_container is not None:
            title = _normalize_text(header_container.get("title"))

        summary_node = None
        if header_container is not None:
            summary_node = header_container.find("p")
        if summary_node is None:
            summary_node = list_item.select_one("p.max-w-lg")
        summary = _normalize_text(summary_node.get_text(" ", strip=True) if summary_node else "")

        tag_container = (
            list_item.select_one("div.flex.flex-wrap")
            or list_item.select_one("div.flex.flex-col > div.flex.flex-wrap")
        )
        if tag_container is not None:
            # Prefer direct badge chips; fall back to all spans inside the wrap.
            badge_nodes = [
                child for child in tag_container.children
                if getattr(child, "name", None) == "span"
            ]
            if not badge_nodes:
                badge_nodes = tag_container.select("span")
            tag_values = _deduplicate_preserving_order(
                [_normalize_text(node.get_text(" ", strip=True)) for node in badge_nodes]
            )
        else:
            tag_values = []

        # Drop labels that are really meta counters, not capability/size chips.
        tag_values = [
            value for value in tag_values
            if value and value.lower() not in {"pulls", "pull", "tags", "tag", "updated", "downloads", "download"}
        ]

        pull_count_text, tag_count_text, updated_text = _extract_search_card_meta(list_item)
        variant_count = _parse_int(tag_count_text)

        # Build the compact bridge card payload used by the ASLM catalog list.
        items.append(
            {
                "resourceKey": f"ollama:{slug}",
                "categoryId": OLLAMA_CATEGORY_ID,
                "groupKey": OLLAMA_GROUP_KEY,
                "title": title or slug,
                "summary": summary,
                "provider": "Ollama",
                "version": "",
                "homepageUrl": f"https://ollama.com{href.split('?', 1)[0]}",
                "details": _build_details(
                    pull_count_text,
                    updated_text,
                ),
                "tags": _build_tags(tag_values),
                "variantCount": variant_count,
                "defaultVariantResourceKey": _variant_resource_key(slug, "latest"),
                "sortOrder": index,
            }
        )
        seen_slugs.add(slug)

    return items


# Exclude a family when any of its capability badges marks it as an embedding or decision model.
def _filter_search_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        item for item in items
        if not any(
            _normalize_filter_key(tag.get("text")) in EXCLUDED_MODEL_CAPABILITIES
            for tag in item.get("tags") or []
        )
    ]


# Read the advertised page number and keep requests on the original search endpoint.
def _next_search_page(soup: Any, current_page: int) -> int | None:
    continuation = soup.select_one("li[hx-get][hx-trigger='revealed']")
    if continuation is None:
        return None

    url = urlsplit(continuation["hx-get"])
    page = parse_qs(url.query).get("page", [""])[0]
    if url.path == "/search" and re.fullmatch(r"[0-9]{1,6}", page) and int(page) > current_page:
        return int(page)
    return None


# Collect unique visible families in site order and keep results from pages already fetched on a timeout.
def _fetch_search_results(
    search_query: OllamaSearchQuery,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    params = _build_search_params(search_query)
    deadline = monotonic() + SEARCH_TIMEOUT_SECONDS
    items_by_key: dict[str, dict[str, Any]] = {}
    filters: list[dict[str, Any]] = []
    warnings: list[str] = []
    page = 1

    # Follow the same continuation as the site, retaining the original search and capabilities.
    for _ in range(SEARCH_PAGE_LIMIT):
        remaining = deadline - monotonic()
        if remaining <= 0:
            warnings.append("Ollama search stopped fetching more pages after the request deadline.")
            break
        fragment = page != 1
        try:
            html = _request_text(
                OLLAMA_SEARCH_URL, [*params, ("page", str(page))] if fragment else params,
                timeout=remaining, fragment=fragment,
            )
        except Exception as exc:
            if not fragment:
                raise
            warnings.append(f"Ollama search could not load page {page}: {exc}")
            break

        soup = _make_soup(html)
        if not fragment:
            filters = _parse_filter_payloads(soup, search_query)

        # An empty fragment can end the search. An unfamiliar page may be a markup change.
        parsed_items = _parse_search_items(soup)
        if not parsed_items and html and not (soup.select_one("ul[role='list']") or
                                             soup.find("li", recursive=False)):
            warnings.append("Ollama search returned an unrecognized results page.")
            break
        for item in _filter_search_items(parsed_items):
            items_by_key.setdefault(item["resourceKey"], item)

        if len(items_by_key) >= SEARCH_ITEM_LIMIT:
            break
        next_page = _next_search_page(soup, page)
        if next_page is None:
            break
        page = next_page

    # The host sorts by sortOrder, so assign it across pages after deduplication.
    items = list(items_by_key.values())[:SEARCH_ITEM_LIMIT]
    for index, item in enumerate(items):
        item["sortOrder"] = index
    return items, filters, warnings


# Load search results with cache fallback. Return (items, filters, warnings).
# Reuse a fresh snapshot when requested and try the provider on a miss or explicit refresh.
def _load_search_payload(
    query_text: str,
    filter_keys: list[str] | None,
    prefer_cached: bool,
    force_refresh: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    # Resolve the cache entry for the current search request.
    search_query = _normalize_search_query(query_text, filter_keys)
    cache_path = _search_cache_path(search_query)
    cached = _read_cache(cache_path)

    # Normalize cached lists when presenting a snapshot from this or an earlier catalog layout.
    def cached_results(snapshot: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        items = _filter_search_items(snapshot.get("items", []))
        filters = _build_search_filters(
            {
                _normalize_filter_key(entry.get("key"))
                for entry in snapshot.get("filters") or ()
                if isinstance(entry, dict)
            },
            search_query,
        )
        return items, filters

    if cached and cached.get("_itemLimit") == SEARCH_ITEM_LIMIT and prefer_cached and not force_refresh:
        return (*cached_results(cached), [])

    try:
        items, filters, warnings = _fetch_search_results(search_query)
    except Exception as exc:
        # The snapshot may have expired while the request was in flight.
        if cached := _read_cache(cache_path):
            return (*cached_results(cached), [f"Using cached Ollama search data: {exc}"])
        raise

    # Only a complete provider response starts a new cache lifetime, including valid empty searches.
    if not warnings:
        try:
            _write_cache(cache_path, {"items": items, "filters": filters, "_itemLimit": SEARCH_ITEM_LIMIT})
        except OSError as exc:
            # A local write failure does not invalidate the provider result.
            warnings.append(f"Could not cache Ollama search data: {exc}")
    elif not items and (cached := _read_cache(cache_path)):
        cached_items, cached_filters = cached_results(cached)
        return cached_items, filters or cached_filters, warnings + ["Kept previous cached Ollama search data."]
    return items, filters, warnings


# Detail parsing helpers

# Convert the provider's decimal (GB) or binary (GiB) size label to whole bytes.
# Use the last endpoint of a range and keep missing or cloud sizes unknown.
# Sizes outside the bridge's int64 byte range cannot be represented and remain unknown.
def _parse_size_bytes(value: str) -> int | None:
    number_pattern = r"\d+(?:\.\d+)?"
    unit_pattern = r"(?:[KMGTPE]i?)?B"
    match = re.fullmatch(
        rf"(?:{number_pattern}\s*{unit_pattern}\s*[-\u2013\u2014]\s*)?({number_pattern})\s*({unit_pattern})",
        _normalize_text(value),
        re.IGNORECASE,
    )
    if match is None:
        return None
    number, unit = match.groups()
    unit = unit.upper()
    exponent = "BKMGTPE".index(unit[0])
    multiplier = (1024 if "I" in unit else 1000) ** exponent
    size = Decimal(number) * multiplier
    return int(size) if size <= MAX_VARIANT_SIZE_BYTES else None


# Parse a context length shown as a count or compact token count, optionally with its mobile label.
def _parse_context_length(value: str) -> int | None:
    match = re.fullmatch(
        r"([0-9]+(?:\.[0-9]+)?)\s*([KMB])?(?:\s+context window)?",
        _normalize_text(value),
        re.IGNORECASE,
    )
    if not match:
        return None
    amount, suffix = match.groups()
    multiplier = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}.get((suffix or "").upper(), 1)
    length = int(Decimal(amount) * multiplier)
    return length or None


# Parse available model variants in page order, including their download sizes and context lengths.
def _parse_variant_payloads(soup: BeautifulSoup, slug: str) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    seen_models: set[str] = set()
    page_path = _resolve_model_page_path(slug)

    # Variant links reuse the model page path and append the tag after a colon.
    prefix = f"{page_path}:"

    # Capture the mobile variant rows first because they include fallback metadata.
    mobile_rows: dict[str, dict[str, str]] = {}
    for mobile_anchor in soup.find_all("a", href=True):
        href = str(mobile_anchor.get("href", "")).strip()
        if not href.startswith(prefix):
            continue

        css_classes = " ".join(str(css_class) for css_class in mobile_anchor.get("class", []))
        if "sm:hidden" not in css_classes:
            continue

        secondary_text = mobile_anchor.find("p", class_=lambda value: value and "text-neutral-500" in value)

        # The mobile row often keeps metadata that is omitted from the desktop grid.
        detail_text = _normalize_separator(_normalize_text(secondary_text.get_text(" ", strip=True) if secondary_text else ""))
        segments = [segment.strip() for segment in detail_text.split("|")]
        mobile_rows[href] = {
            "size": segments[0],
            "context": segments[1] if len(segments) > 1 else "",
            "input": segments[2] if len(segments) > 2 else "",
        }

    # Parse the main grid and backfill missing fields from the mobile rows.
    for row in soup.select("div.group.sm\\:grid"):
        anchor = row.find("a", href=lambda value: isinstance(value, str) and value.startswith(prefix))
        if anchor is None:
            continue

        href = str(anchor.get("href", "")).strip()
        model_name = href.removeprefix("/library/").lstrip("/") if href.startswith("/library/") else href.lstrip("/")

        # Skip duplicates when the same tag appears in multiple responsive containers.
        if model_name in seen_models:
            continue

        tag = model_name.partition(":")[2].strip()
        columns = row.select("p.col-span-2")
        size_text = _normalize_text(columns[0].get_text(" ", strip=True) if len(columns) > 0 else "")
        context_text = columns[1].get_text(" ", strip=True) if len(columns) > 1 else ""
        input_text = _normalize_text(columns[2].get_text(" ", strip=True) if len(columns) > 2 else "")

        mobile_row = mobile_rows.get(href, {})
        if not size_text:
            size_text = mobile_row.get("size", "")
        if not input_text:
            input_text = mobile_row.get("input", "")
        size_bytes = _parse_size_bytes(size_text)
        context_length = _parse_context_length(context_text) or _parse_context_length(mobile_row.get("context", ""))
        summary = input_text if input_text else ""

        variants.append(
            {
                "resourceKey": _variant_resource_key(slug, tag),
                "title": tag or "latest",
                "summary": summary,
                "size": size_bytes if size_bytes is not None else 0,
                "hasSize": size_bytes is not None,
                "_contextLength": context_length,
                "homepageUrl": f"https://ollama.com{prefix}{tag}" if tag else f"https://ollama.com{page_path}",
                "sortOrder": len(variants),
            }
        )
        seen_models.add(model_name)

    return variants


# Extract the raw markdown readme from the page's editor textarea. Return an empty string when
# the page has none.
def _extract_readme_markdown(soup: BeautifulSoup) -> str:
    editor = soup.select_one("textarea#editor")
    if editor is None:
        return ""

    markdown = unescape(editor.get_text("\n", strip=False))
    lines = [line.rstrip() for line in markdown.splitlines()]
    return "\n".join(lines).strip()


# Extract and cache the rendered HTML readme block. Return the cached file path, or an empty
# string when the page has no rendered readme.
def _extract_readme_html_file(slug: str, soup: BeautifulSoup, page_url: str) -> str:
    readme_node = soup.select_one("#readme #display") or soup.select_one("#display")
    if readme_node is None:
        return ""

    return _create_html_block_file(
        slug=slug,
        block_id="readme",
        title=f"{slug} Readme",
        node_html=readme_node.decode_contents(),
        page_url=page_url,
    )


# Extract pull/download and updated labels from a model detail page.
# Return the (pull count, updated) texts with their labels removed, empty when absent.
def _extract_detail_page_meta(soup: Any) -> tuple[str, str]:
    pull_count_text = ""
    updated_text = ""

    # Legacy x-test markers (older library pages).
    pull_count_node = soup.select_one("[x-test-pull-count]")
    updated_node = soup.select_one("[x-test-updated]")
    if pull_count_node is not None:
        pull_count_text = _normalize_text(pull_count_node.get_text(" ", strip=True))
    if updated_node is not None:
        updated_text = _normalize_text(updated_node.get_text(" ", strip=True))

    # Current library pages use plain "18.7M Downloads" / "Updated 2 weeks ago" groups.
    # Prefer leaf span groups; parent p.flex often concatenates both labels.
    if not pull_count_text or not updated_text:
        for group in soup.select("span.flex.items-center"):
            group_text = _normalize_text(group.get_text(" ", strip=True))
            if not group_text or len(group_text) > 64:
                continue
            lower = group_text.lower()

            if not pull_count_text and re.search(r"\b(downloads?|pulls?)\b", lower):
                pull_count_text = _strip_trailing_label(
                    group_text,
                    ("downloads", "download", "pulls", "pull"),
                )
                continue
            if not updated_text and ("updated" in lower or re.search(r"\bago\b", lower) or
                                     lower in {"today", "yesterday", "just now", "now"}):
                updated_text = _strip_leading_label(group_text, ("updated",))
                if not updated_text:
                    updated_text = group_text

    return pull_count_text, updated_text


# Parse full item details from the model page: title, summary, counters, variants and the readme
# block (rendered HTML file preferred, markdown as fallback).
def _parse_item_detail(slug: str, html: str) -> dict[str, Any]:
    soup = _make_soup(html)
    page_url = _resolve_model_page_url(slug)

    # Read the primary page metadata.
    title = _normalize_text(soup.title.get_text(" ", strip=True) if soup.title else slug)
    summary_node = soup.select_one("textarea#summary-textarea")
    summary = _normalize_text(summary_node.get_text(" ", strip=True) if summary_node else "")

    pull_count_text, updated_text = _extract_detail_page_meta(soup)

    # Resolve variants; host platform filtering is applied later so cached details
    # stay reusable and are filtered at serve time.
    variants = _parse_variant_payloads(soup, slug)
    details = _build_details(
        pull_count_text,
        updated_text,
    )
    default_variant = _select_default_variant_key(variants)

    # Prefer the rendered readme block because it matches the source page styling.
    # Keep markdown as a fallback for pages that do not expose the rendered section.
    readme_html_file = _extract_readme_html_file(slug, soup, page_url)
    readme = _extract_readme_markdown(soup)
    blocks: list[dict[str, Any]] = []

    if readme_html_file:
        blocks.append(
            {
                "id": "readme",
                "title": "Readme",
                "format": "html-file",
                "content": "",
                "contentUrl": readme_html_file,
                "sourceUrl": page_url,
                "sortOrder": 10,
            }
        )
    elif readme:
        blocks.append(
            {
                "id": "readme",
                "title": "Readme",
                "format": "markdown",
                "content": readme,
                "contentUrl": "",
                "sourceUrl": page_url,
                "sortOrder": 10,
            }
        )

    # Assemble the detail payload.
    return {
        "resourceKey": f"ollama:{slug}",
        "categoryId": OLLAMA_CATEGORY_ID,
        "groupKey": OLLAMA_GROUP_KEY,
        "title": title or slug,
        "summary": summary,
        "provider": "Ollama",
        "version": "",
        "homepageUrl": page_url,
        "details": details,
        # Capability tags remain inherited from list_items; this page does not always expose them.
        "defaultVariantResourceKey": default_variant,
        "variants": variants,
        "blocks": blocks,
    }


# Sanitize detail payloads loaded from cache or network: drop retired blocks and the variants
# that cannot run on this host.
def _sanitize_detail_payload(detail: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(detail or {})
    blocks = normalized.get("blocks")
    if isinstance(blocks, list):
        # Older cached payloads may still contain blocks removed from the new UI.
        normalized["blocks"] = [
            block for block in blocks
            if _normalize_filter_key((block or {}).get("id")) != "quick-start"
        ]

    # Drop MLX or classic variants that cannot run on this host OS.
    return _apply_platform_variant_filter(normalized)


# Load detail payloads with cache fallback. Return (detail, warnings).
# Serve fresh cached details when requested and reload the variants and README together.
def _load_item_detail(
    slug: str,
    prefer_cached: bool,
    force_refresh: bool,
) -> tuple[dict[str, Any], list[str]]:
    # Resolve the cache entry for the requested model.
    cache_path = _detail_cache_path(slug)
    cached = _read_cache(cache_path)

    # Older details have no context field. Refresh them once, even when their download sizes are known.
    if cached:
        cached.pop("_sizeRangesParsed", None)
        has_context_fields = all("_contextLength" in variant for variant in cached.get("variants", []))
        if prefer_cached and not force_refresh and has_context_fields:
            detail = _retheme_detail_html_blocks(_sanitize_detail_payload(cached), slug)
            return detail, []

    try:
        # Cache the full variant list so the details can be formatted for the current host on read.
        detail = _retheme_detail_html_blocks(
            _parse_item_detail(slug, _request_text(_resolve_model_page_url(slug))),
            slug,
        )
    except Exception as exc:
        # Recheck the expiry after a failed provider request.
        if prefer_cached and (cached := _read_cache(cache_path)):
            cached.pop("_sizeRangesParsed", None)
            detail = _retheme_detail_html_blocks(_sanitize_detail_payload(cached), slug)
            return detail, [f"Using cached details for {slug}: {exc}"]
        raise

    warnings = []
    try:
        _write_cache(cache_path, detail)
    except OSError as exc:
        # A local write failure does not invalidate the provider result.
        warnings.append(f"Could not cache Ollama details for {slug}: {exc}")
    return _sanitize_detail_payload(detail), warnings


# Manifest builders

# Build an install manifest for a selected resource: a single ollama_pull action for the model.
# Raise ValueError when the key is empty or the model format cannot run on this host.
def _build_install_manifest(resource_key: str) -> dict[str, Any]:
    model_name = _resource_key_to_slug(resource_key)
    if not model_name:
        raise ValueError("Missing resourceKey for resolve_install.")
    _assert_resource_allowed_on_host(resource_key)

    return {
        "resourceKey": f"ollama:{model_name}",
        "categoryId": OLLAMA_CATEGORY_ID,
        "title": model_name,
        "version": "",
        "targetRef": OLLAMA_TARGET_REF,
        "actions": [
            {
                "type": "ollama_pull",
                "title": f"Pull {model_name} from the Ollama library",
                "engineId": "ollama-service",
                "targetRef": OLLAMA_TARGET_REF,
                "model": model_name,
            }
        ],
    }


# Build an uninstall manifest for a selected resource: a single ollama_remove action for the model.
# Raise ValueError when the key is empty.
def _build_uninstall_manifest(resource_key: str) -> dict[str, Any]:
    model_name = _resource_key_to_slug(resource_key)
    if not model_name:
        raise ValueError("Missing resourceKey for resolve_uninstall.")

    # Uninstall is allowed for any previously installed ref, including formats
    # that are no longer offered for this host (e.g. leftover MLX on Windows).
    # Only block clearly malformed keys; platform install guard stays on install.
    return {
        "resourceKey": f"ollama:{model_name}",
        "categoryId": OLLAMA_CATEGORY_ID,
        "title": model_name,
        "version": "",
        "targetRef": OLLAMA_TARGET_REF,
        "actions": [
            {
                "type": "ollama_remove",
                "title": f"Remove {model_name} from the local Ollama library",
                "engineId": "ollama-service",
                "targetRef": OLLAMA_TARGET_REF,
                "model": model_name,
            }
        ],
    }


# Bridge operation handlers

# Return the state key for the exact tag that a user could remove.
def _downloaded_variant_key(model: ollama_inventory.LocalModel) -> str:
    if model.provider == "ollama":
        return _variant_resource_key(model.family, model.tag)
    if model.reference.lower().startswith("hf.co/"):
        if imported := huggingface_catalog.imported_resource_key(model.family, model.tag):
            return imported
        if huggingface_catalog.is_model_file(model.tag):
            return f"hf:{model.family}:{model.tag}"
    return f"{LOCAL_VARIANT_PREFIX}{model.reference}"


# Group the observed installation keys by provider category for the ASLM inventory.
def inventory_resources(models: tuple[ollama_inventory.LocalModel, ...]) -> dict[str, list[str]]:
    inventory = {OLLAMA_CATEGORY_ID: [], huggingface_catalog.CATEGORY_ID: []}
    for model in models:
        category = huggingface_catalog.CATEGORY_ID if model.provider == "hf" else OLLAMA_CATEGORY_ID
        inventory[category].append(_downloaded_variant_key(model))
    return inventory


# Return the ordinary bridge toggle used by both providers.
def _downloaded_filter(selected: bool) -> dict[str, Any]:
    return {
        "key": DOWNLOADED_FILTER_KEY,
        "title": "Downloaded",
        "kind": "availability",
        "selected": selected,
        "sortOrder": 90,
    }


# Build a family row with local metadata so listing the inventory needs no upstream requests.
def _downloaded_family(models: list[ollama_inventory.LocalModel], category_id: str) -> dict[str, Any]:
    first = models[0]
    is_hf = first.provider == "hf"
    namespace, _, name = first.family.rpartition("/")
    return {
        "resourceKey": f"{DOWNLOADED_ITEM_PREFIX}{first.provider}:{first.family}",
        "categoryId": category_id,
        "groupKey": category_id,
        "title": name if is_hf else first.family,
        "provider": namespace if is_hf else "Ollama",
        "homepageUrl": (
            f"{huggingface_catalog.HUB_URL}/{first.family}" if is_hf else _resolve_model_page_url(first.family)
        ),
        "tags": _build_tags([
            capability for model in models for capability in model.capabilities
            if capability.casefold() in CAPABILITY_FILTER_VALUES
        ]),
        "variantCount": len(models),
        "defaultVariantResourceKey": _downloaded_variant_key(first),
    }


# Read the active inventory for the requested catalog before applying any search text.
def _downloaded_models(category_id: str) -> list[ollama_inventory.LocalModel]:
    provider = "hf" if category_id == huggingface_catalog.CATEGORY_ID else "ollama"
    try:
        return [model for model in ollama_inventory.list_models() if model.provider == provider]
    except (requests.RequestException, ValueError):
        # A failed scan cannot confirm that there are local models to show in this catalog.
        return []


# Return downloaded families, preserving all their tags when any tag matches the search.
def _list_downloaded_items(
    category_id: str, query_text: str, inventory: list[ollama_inventory.LocalModel],
) -> dict[str, Any]:
    families: dict[str, list[ollama_inventory.LocalModel]] = {}
    for model in inventory:
        families.setdefault(model.family.casefold(), []).append(model)
    query = query_text.casefold()
    items = [
        _downloaded_family(models, category_id)
        for models in families.values()
        if any(query in model.reference.casefold() for model in models)
    ]
    return _response(items=items, filters=[_downloaded_filter(True)])


# Keep original variant keys and match HF aliases only with evidence from the named file or its weights.
def _match_downloaded_variant(
    model: ollama_inventory.LocalModel,
    variants: list[dict[str, Any]],
    allow_digest: bool,
) -> dict[str, Any] | None:
    if model.provider == "ollama":
        keys = {_variant_resource_key(model.family, model.tag).casefold()}
        if model.tag.casefold() == "latest":
            keys.add(_variant_resource_key(model.family, "").casefold())
        return next((variant for variant in variants if variant["resourceKey"].casefold() in keys), None)

    key = f"hf:{model.family}:{model.tag}".casefold()
    exact = [variant for variant in variants if variant["resourceKey"].casefold() == key]
    if len(exact) == 1:
        return exact[0]
    if not allow_digest or not any(variant.get("_blobDigest") for variant in variants):
        return None
    try:
        digest = ollama_inventory.gguf_digest(model)
    except (requests.RequestException, ValueError):
        # A local tag remains visible when this version of Ollama cannot resolve its source file.
        return None
    matching = [variant for variant in variants if digest and digest == variant.get("_blobDigest")]
    return matching[0] if len(matching) == 1 else None


# Keep original alternatives and use the exact installed key for any separately tagged copy.
def _merge_downloaded_variants(detail: dict[str, Any], models: list[ollama_inventory.LocalModel]) -> None:
    originals = detail.get("variants", [])
    variants = [*originals]
    known_keys = {variant["resourceKey"].casefold() for variant in variants}
    digest_deadline = monotonic() + 1.0
    for model in models:
        key = _downloaded_variant_key(model)
        if key.casefold() in known_keys:
            continue
        original = _match_downloaded_variant(model, originals, monotonic() < digest_deadline)
        variants.append({
            **(original or {}),
            "resourceKey": key,
            "title": model.tag,
            "size": model.size,
            "hasSize": model.size > 0,
            "sortOrder": len(variants),
        })
        known_keys.add(key.casefold())
    detail["variants"] = variants
    if models:
        detail["defaultVariantResourceKey"] = _downloaded_variant_key(models[0])


# Resolve an aliased Hugging Face removal to the same exact tag recorded by the inventory.
def _resolve_local_uninstall(resource_key: str) -> dict[str, Any]:
    try:
        model = next((
            tag for tag in ollama_inventory.list_models()
            if tag.provider == "hf" and _downloaded_variant_key(tag).casefold() == resource_key.casefold()
        ), None)
    except (requests.RequestException, ValueError):
        model = None
    if model is None:
        return _response(success=False, error="The tag is no longer available in the active Ollama instance.")
    manifest = {
        "resourceKey": resource_key,
        "categoryId": huggingface_catalog.CATEGORY_ID,
        "title": model.tag,
        "targetRef": OLLAMA_TARGET_REF,
        "actions": [{
            "type": "ollama_remove",
            "title": f"Remove {model.reference}",
            "engineId": "ollama-service",
            "targetRef": OLLAMA_TARGET_REF,
            "model": model.reference,
        }],
    }
    return _response(uninstall_manifest=manifest)


# Load the upstream detail for a selected local family, retaining the local card if the source is gone.
def _describe_downloaded_item(
    category_id: str, resource_key: str, prefer_cached: bool, force_refresh: bool,
) -> dict[str, Any]:
    original_key = resource_key.removeprefix(DOWNLOADED_ITEM_PREFIX)
    provider, _, family = original_key.partition(":")
    expected_provider = "hf" if category_id == huggingface_catalog.CATEGORY_ID else "ollama"
    if provider != expected_provider or not family:
        return _response(success=False, error="Invalid downloaded model resourceKey.")

    # Read the current tags again: the family may have changed since the host requested the list.
    warnings = []
    try:
        models = [
            model for model in ollama_inventory.list_models()
            if model.provider == provider and model.family.casefold() == family.casefold()
        ]
    except (requests.RequestException, ValueError):
        models = []
        warnings.append("The active Ollama instance did not return its local models.")

    # Use the same provider detail methods as the online list, including their document loaders.
    try:
        if provider == "hf":
            result = huggingface_catalog.describe_item(original_key, prefer_cached and not force_refresh)
            detail, upstream_warnings = result["item_detail"], result["warnings"]
        else:
            detail, upstream_warnings = _load_item_detail(family, prefer_cached, force_refresh)
        warnings.extend(upstream_warnings)
    except (requests.RequestException, ValueError) as exc:
        if not models:
            return _response(success=False, error=str(exc))
        detail = _downloaded_family(models, category_id)
        warnings.append(f"Could not load catalog data for {family}: {exc}")

    detail["resourceKey"] = resource_key
    _merge_downloaded_variants(detail, models)
    return _response(item_detail=detail, warnings=warnings)


# Handle the list_categories operation.
def _handle_list_categories() -> dict[str, Any]:
    return _response(categories=[_build_ollama_category(), huggingface_catalog.CATEGORY])


# List the selected catalog and return to its defaults when it has no downloaded models left.
def _handle_list_items(
    category_id: str,
    query_text: str,
    filter_keys: list[str],
    prefer_cached: bool,
    force_refresh: bool,
) -> dict[str, Any]:
    if category_id not in {OLLAMA_CATEGORY_ID, huggingface_catalog.CATEGORY_ID}:
        return _response(success=False, error=f"Unsupported categoryId: {category_id}")

    inventory = _downloaded_models(category_id)
    if DOWNLOADED_FILTER_KEY in filter_keys:
        if inventory:
            return _list_downloaded_items(category_id, query_text, inventory)
        filter_keys = []

    try:
        if category_id == huggingface_catalog.CATEGORY_ID:
            result = huggingface_catalog.list_items(query_text, filter_keys, prefer_cached and not force_refresh)
            items, filters, warnings = result["items"], result["filters"], result["warnings"]
        else:
            items, filters, warnings = _load_search_payload(query_text, filter_keys, prefer_cached, force_refresh)
    except requests.RequestException as exc:
        # Keep the downloaded option usable during an upstream outage if the runtime reported local models.
        provider = "Hugging Face" if category_id == huggingface_catalog.CATEGORY_ID else "Ollama"
        items, filters, warnings = [], [], [f"Could not load the {provider} catalog: {exc}"]
    if inventory:
        filters = [*filters, _downloaded_filter(False)]
    return _response(items=items, filters=filters, warnings=warnings)


# Handle the describe_item operation: return the detail of one model family (the variant tag of
# the resource key is ignored).
def _handle_describe_item(
    category_id: str,
    resource_key: str,
    prefer_cached: bool,
    force_refresh: bool,
) -> dict[str, Any]:
    if category_id != OLLAMA_CATEGORY_ID:
        return _response(success=False, error=f"Unsupported categoryId: {category_id}")

    slug = _resource_key_to_slug(resource_key).split(":", 1)[0].strip()
    if not slug:
        return _response(success=False, error="Missing resourceKey for describe_item.")

    item_detail, warnings = _load_item_detail(slug, prefer_cached, force_refresh)
    return _response(item_detail=item_detail, warnings=warnings)


# Handle the resolve_install operation.
def _handle_resolve_install(category_id: str, resource_key: str) -> dict[str, Any]:
    if category_id != OLLAMA_CATEGORY_ID:
        return _response(success=False, error=f"Unsupported categoryId: {category_id}")

    try:
        return _response(install_manifest=_build_install_manifest(resource_key))
    except ValueError as exc:
        return _response(success=False, error=str(exc))


# Handle the resolve_uninstall operation.
def _handle_resolve_uninstall(category_id: str, resource_key: str) -> dict[str, Any]:
    if category_id != OLLAMA_CATEGORY_ID:
        return _response(success=False, error=f"Unsupported categoryId: {category_id}")

    try:
        return _response(uninstall_manifest=_build_uninstall_manifest(resource_key))
    except ValueError as exc:
        return _response(success=False, error=str(exc))


# Dispatch helpers

# Route a bridge request to the matching handler. The request fields are operation, categoryId,
# resourceKey, queryText, filters, preferCached and forceRefresh; an unknown operation returns an
# error response.
def dispatch(request: dict[str, Any]) -> dict[str, Any]:
    # Normalize the incoming request fields first.
    operation = _normalize_text(request.get("operation")).lower()
    category_id = _normalize_text(request.get("categoryId"))
    # Accept a category ID already loaded by ASLM before the module was updated.
    category_id = {
        "ollama-library": OLLAMA_CATEGORY_ID,
        "huggingface-ollama": huggingface_catalog.CATEGORY_ID,
    }.get(category_id, category_id)
    resource_key = _normalize_text(request.get("resourceKey"))
    query_text = _normalize_text(request.get("queryText"))
    raw_filters = request.get("filters") if isinstance(request.get("filters"), list) else []
    filter_keys = [_normalize_text(value) for value in raw_filters if _normalize_text(value)]
    prefer_cached = bool(request.get("preferCached"))
    force_refresh = bool(request.get("forceRefresh"))

    # Local discovery uses the same protocol as the online providers.
    if category_id in {OLLAMA_CATEGORY_ID, huggingface_catalog.CATEGORY_ID}:
        if operation == "describe_item" and resource_key.startswith(DOWNLOADED_ITEM_PREFIX):
            return _describe_downloaded_item(category_id, resource_key, prefer_cached, force_refresh)
        if operation == "resolve_uninstall" and category_id == huggingface_catalog.CATEGORY_ID and resource_key.startswith(
            LOCAL_VARIANT_PREFIX
        ):
            return _resolve_local_uninstall(resource_key)
        if operation in {"resolve_install", "resolve_uninstall"} and resource_key.startswith(
            (LOCAL_VARIANT_PREFIX, DOWNLOADED_ITEM_PREFIX)
        ):
            return _response(success=False, error="Manage this local tag in the active Ollama instance.")

    # Route the Hugging Face category independently of the official library.
    if category_id == huggingface_catalog.CATEGORY_ID:
        use_cache = prefer_cached and not force_refresh
        if operation in {"describe_item", "resolve_install", "resolve_uninstall"}:
            try:
                if operation == "describe_item":
                    return _response(**huggingface_catalog.describe_item(resource_key, use_cache))
                manifest = huggingface_catalog.build_manifest(
                    resource_key, uninstall=operation == "resolve_uninstall", prefer_cached=use_cache,
                )
                if operation == "resolve_uninstall":
                    return _response(uninstall_manifest=manifest)
                return _response(install_manifest=manifest)
            except (requests.RequestException, ValueError) as exc:
                return _response(success=False, error=str(exc))

    # Route the request explicitly so unsupported operations fail clearly.
    if operation == "list_categories":
        return _handle_list_categories()
    if operation == "list_items":
        return _handle_list_items(category_id, query_text, filter_keys, prefer_cached, force_refresh)
    if operation == "describe_item":
        return _handle_describe_item(category_id, resource_key, prefer_cached, force_refresh)
    if operation == "resolve_install":
        return _handle_resolve_install(category_id, resource_key)
    if operation == "resolve_uninstall":
        return _handle_resolve_uninstall(category_id, resource_key)

    return _response(success=False, error=f"Unsupported downloads bridge operation: {operation or '<empty>'}")


# CLI entry point

# Execute the bridge in stdin/stdout mode: read one JSON request from stdin and print one JSON
# response to stdout. An unexpected error becomes an error response, and the exit code is 0.
def run_cli() -> int:
    try:
        request = _read_request()
        if _normalize_text(request.get("operation")).lower() in {"list_items", "describe_item"}:
            _prune_disk_cache()
        response = dispatch(request)
    except Exception as exc:
        # Report the failure in the response so the host always receives valid JSON.
        response = _response(success=False, error=str(exc))

    print(json.dumps(response, ensure_ascii=True))
    return 0
