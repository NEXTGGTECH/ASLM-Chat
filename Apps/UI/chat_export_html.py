# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import base64
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from Apps.UI.host_locale_bridge import build_host_locale_template_context
from Apps.UI.host_theme_bridge import build_host_theme_template_context
from Apps.UI.locale_catalog import translate


# Static asset locations inside the Django app.
_STATIC_ROOT = Path(__file__).resolve().parent / "static"
_VIEWER_ENTRY = "js/export/viewer.js"
_EXPORT_ASSET_PREFIX = "assets/"

# Stylesheets matching the order in the main page template.
_CSS_FILES = (
    "css/main/base.css",
    "css/main/main.css",
    "css/main/markdown.css",
    "css/main/browser-portal.css",
    "css/main/deep-research.css",
    "css/main/generative-ui.css",
    "css/vendor/katex.min.css",
    "css/vendor/atom-one-dark.min.css",
)

# Classic scripts bundled before the export viewer module graph starts loading.
_VENDOR_SCRIPT_FILES = (
    "js/jquery.min.js",
    "js/vendor/marked.min.js",
    "js/vendor/purify.min.js",
    "js/vendor/katex.min.js",
    "js/vendor/mermaid.min.js",
    "js/vendor/highlight.min.js",
)
# Loader script appended after the vendor bundle and module bundle assignment.
_LOADER_SCRIPT_FILE = "js/export/loader.js"
# MIME types for assets inlined into the bundled stylesheet.
_MIME_TYPES = {
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
}
# Matches one CSS url() reference with an optional quote pair.
_CSS_URL_RE = re.compile(r"url\(\s*(['\"]?)(?P<url>[^)'\"]+)\1\s*\)", re.I)
# Matches one quoted /static/ asset URL inside a module source string.
_STATIC_URL_RE = re.compile(r"(?P<quote>['\"])(?P<path>/static/[^'\"\s]+)\1")

# Icon keys and their files relative to the static folder, mirroring the main page template.
_UI_ICON_FILES = {
    "stopSquare": "img/ui/stop-square.svg",
    "send": "img/ui/send.svg",
    "addMenu": "img/ui/add-2.svg",
    "removeAttachment": "img/ui/x.svg",
    "copy": "img/ui/copy.svg",
    "refresh": "img/ui/refresh.svg",
    "branch": "img/ui/branch.svg",
    "pen": "img/ui/pen.svg",
    "trash": "img/ui/trash.svg",
    "check": "img/ui/check.svg",
    "arrowLeft": "img/ui/arrow-left.svg",
    "chatBubble": "img/ui/chat-bubble.svg",
    "eye": "img/ui/eye.svg",
    "globe": "img/ui/globe.svg",
    "webSearch": "img/ui/web-search.svg",
    "webSearchError": "img/ui/web-search-error.svg",
    "toolBash": "img/ui/tools/bash.svg",
    "toolCode": "img/ui/tools/code.svg",
    "toolTerminal": "img/ui/tools/terminal.svg",
    "toolMakeFile": "img/ui/tools/make_file.svg",
    "toolEditFile": "img/ui/tools/edit_file.svg",
    "toolSearch": "img/ui/tools/search.svg",
    "toolImageView": "img/ui/tools/eye_tracking.svg",
    "browserCursor": "img/ui/tools/browser/cursor.svg",
    "browserKeyboard": "img/ui/tools/browser/keyboard.svg",
    "browserNavigate": "img/ui/tools/browser/navigate.svg",
    "browserScroll": "img/ui/tools/browser/scroll.svg",
    "browserType": "img/ui/tools/browser/type.svg",
    "browserDisconnected": "img/ui/tools/browser/disconnected.svg",
    "ellipsisVertical": "img/ui/ellipsis-vertical.svg",
    "play": "img/ui/play.svg",
    "pause": "img/ui/pause.svg",
    "volume": "img/ui/volume.svg",
    "volumeMuted": "img/ui/volume-muted.svg",
    "fullscreen": "img/ui/fullscreen.svg",
    "fullscreenExit": "img/ui/fullscreen-exit.svg",
    "popout": "img/ui/popout.svg",
    "dock": "img/ui/dock.svg",
    "download": "img/ui/download.svg",
    "video": "img/ui/video.svg",
    "skillsFolder": "img/ui/skills/folder.svg",
    "skillsFolderOpen": "img/ui/skills/folder-open.svg",
    "skillsFile": "img/ui/skills/file.svg",
    "skillsManage": "img/ui/skills-manage.svg",
    "mcpEdit": "img/ui/mcp-edit.svg",
    "mcpReload": "img/ui/mcp-reload.svg",
}

# Matches one top-level ES import statement, including multi-line named import lists.
_IMPORT_RE = re.compile(
    r"^(?P<head>import\s+(?:[^;'\"]*?\s+from\s+)?)(?P<quote>['\"])(?P<specifier>[^'\"]+)(?P=quote)(?P<tail>[ \t]*;?)",
    re.M,
)
# Keys whose values name a source domain or URL for favicon lookup.
_FAVICON_DOMAIN_KEYS = ("domain", "display_domain", "displayDomain")
_FAVICON_URL_KEYS = ("url", "link", "href", "source_url", "page_url", "thumbnail_url")
# Matches one absolute http(s) URL inside tool-result text.
_FAVICON_URL_RE = re.compile(r"https?://[^\s\[\]\"'<>)\\}]+", re.I)
# Maximum time spent fetching missing favicons during one export, and the worker count for those fetches.
_FAVICON_RESOLVE_TIMEOUT_SECONDS = 8
_FAVICON_RESOLVE_WORKERS = 6
# Archive file suffixes for the favicon MIME types accepted by the application.
_FAVICON_SUFFIXES = {
    "image/x-icon": ".ico",
    "image/vnd.microsoft.icon": ".ico",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/svg+xml": ".svg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
# Matches the wrapper <svg> tag of a standalone icon file.
_SVG_WRAPPER_RE = re.compile(
    r"^\s*(?:<\?xml[^>]*>\s*)?<svg\b(?P<attrs>[^>]*)>(?P<body>[\s\S]*)</svg>\s*$",
    re.I,
)
# Matches one XML attribute declaration inside an SVG opening tag.
_SVG_ATTR_RE = re.compile(r"([\w:-]+)\s*=\s*\"([^\"]*)\"")
# SVG root attributes that belong to the file wrapper rather than its drawing content.
_SVG_WRAPPER_ATTRS = {"xmlns", "viewbox", "width", "height", "id"}

# Page-specific stylesheet that turns the app message stream into a standalone scrollable document.
_EXPORT_PAGE_CSS = """
html,
body {
  height: auto;
  min-height: 100%;
  overflow: auto;
}

body.export-page {
  display: block;
}

.export-page-shell {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

.export-header {
  width: 100%;
  max-width: var(--content-w);
  margin: 0 auto;
  padding: 24px 24px 0;
}

.export-title {
  margin: 0;
  font-size: var(--font-size-title-2);
  font-weight: 600;
  color: var(--c-text);
  overflow-wrap: anywhere;
}

.export-page .messages-area {
  flex: none;
  overflow: visible;
}

.export-page .messages-inner {
  padding-bottom: 48px;
}

.export-page .msg-actions,
.export-page .msg-branch-divider,
.export-page .msg-shared-file-reveal {
  display: none !important;
}

.export-load-error {
  margin: 24px auto;
  padding: 16px;
  width: calc(100% - 48px);
  max-width: var(--content-w);
  border: 1px solid var(--c-danger);
  border-radius: var(--r-md);
  color: var(--c-danger);
  overflow-wrap: anywhere;
}
"""


# HTML escaping helpers

# Escape JSON for embedding in an application/json script tag without closing the tag early.
def _json_for_script_tag(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


# Read the inner markup of one standalone SVG icon file relative to the static folder, preserving the root
# presentation attributes that the icon drawing relies on.
def _inline_svg_markup(relative_path: str) -> str:
    source = (_STATIC_ROOT / relative_path).read_text(encoding="utf-8")
    match = _SVG_WRAPPER_RE.match(source)
    if not match:
        raise ValueError(f"Unsupported SVG icon structure: {relative_path}")
    body = match.group("body").replace(' id="icon"', "").strip()
    root_attrs = [
        f'{name}="{value}"'
        for name, value in _SVG_ATTR_RE.findall(match.group("attrs"))
        if name.lower() not in _SVG_WRAPPER_ATTRS
    ]
    return f'<g {" ".join(root_attrs)}>{body}</g>' if root_attrs else body


# Return the archive path of one bundled static asset under the export assets folder.
def _export_asset_path(relative_path: str) -> str:
    return f"{_EXPORT_ASSET_PREFIX}{relative_path}"


# Return the stable icon token used to key inline icon markup and icon data URIs.
def _icon_token(relative_path: str) -> str:
    return f"icon/{relative_path}"


# Encode one static file as a data URI for inlining into the bundled stylesheet or HTML.
def _static_file_data_url(relative_path: str, mime_type: str = "") -> str:
    path = _STATIC_ROOT / relative_path
    if not mime_type:
        mime_type = _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


# Stylesheet bundling

# Convert one relative CSS url() reference into a data URI so the bundled stylesheet is self-contained.
def _css_url_to_data_uri(raw_url: str, css_path: Path) -> str:
    cleaned = raw_url.strip()
    if not cleaned or cleaned.startswith(("data:", "http:", "https:", "//", "#")):
        return f'url("{cleaned}")'
    target = (css_path.parent / cleaned).resolve()
    try:
        target.relative_to(_STATIC_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"CSS asset escapes the static folder: {cleaned}") from exc
    if not target.is_file():
        return f'url("{cleaned}")'
    relative_path = target.relative_to(_STATIC_ROOT).as_posix()
    return f'url("{_static_file_data_url(relative_path)}")'


# Replace every relative url() reference in one stylesheet with an inlined data URI.
def _inline_css_urls(css_text: str, css_path: Path) -> str:
    # Rewrite one matched url() token through the data URI converter.
    def replace(match: re.Match[str]) -> str:
        return _css_url_to_data_uri(match.group("url"), css_path)

    return _CSS_URL_RE.sub(replace, css_text)


# Build the combined stylesheet of the main page and the export page with assets inlined as data URIs.
@lru_cache(maxsize=1)
def _export_style_text() -> str:
    parts: list[str] = []
    for relative_path in _CSS_FILES:
        css_path = _STATIC_ROOT / relative_path
        css_text = css_path.read_text(encoding="utf-8")
        if "</style" in css_text.lower():
            raise ValueError(f"Unsupported style closing tag inside stylesheet: {relative_path}")
        parts.append(_inline_css_urls(css_text, css_path))
    parts.append(_EXPORT_PAGE_CSS)
    return "\n".join(parts)


# Build the single classic script with vendor libraries, the module bundle and the viewer loader.
@lru_cache(maxsize=1)
def _export_script_text() -> str:
    parts: list[str] = []
    for relative_path in _VENDOR_SCRIPT_FILES:
        parts.append((_STATIC_ROOT / relative_path).read_text(encoding="utf-8"))
    parts.append(f"window.__aslmExportModules = {_export_module_bundle_json()};")
    parts.append((_STATIC_ROOT / _LOADER_SCRIPT_FILE).read_text(encoding="utf-8"))
    return "\n;\n".join(parts)


# Replace one quoted /static/ asset URL inside a module source with an inline data URI.
def _inline_static_asset_url(match: re.Match[str]) -> str:
    relative_path = match.group("path")[len("/static/"):]
    if not (_STATIC_ROOT / relative_path).is_file():
        return match.group(0)
    quote = match.group("quote")
    return f"{quote}{_static_file_data_url(relative_path)}{quote}"


# Module graph bundling

# Resolve one relative module import against the importing module path relative to the static folder.
def _resolve_module_id(module_id: str, specifier: str) -> str:
    if not specifier.startswith("."):
        raise ValueError(f"Unsupported bare module import in {module_id}: {specifier}")
    parts: list[str] = []
    for part in (*Path(module_id).parent.parts, *Path(specifier).parts):
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise ValueError(f"Module import escapes the static folder: {module_id} -> {specifier}")
            parts.pop()
        else:
            parts.append(part)
    resolved = Path(*parts).as_posix()
    if not (_STATIC_ROOT / resolved).is_file():
        raise FileNotFoundError(f"Missing imported module: {resolved}")
    return resolved


# Read one ES module and recursively collect every rewrite-ready dependency source.
def _collect_modules(
    module_id: str,
    modules: dict[str, str],
    visiting: set[str],
) -> None:
    if module_id in modules:
        return
    if module_id in visiting:
        raise ValueError(f"Circular module import detected at {module_id}")
    visiting.add(module_id)
    source = (_STATIC_ROOT / module_id).read_text(encoding="utf-8")

    # Rewrite each import specifier into a canonical token that the page loader resolves to a blob URL.
    def rewrite(match: re.Match[str]) -> str:
        dependency_id = _resolve_module_id(module_id, match.group("specifier"))
        _collect_modules(dependency_id, modules, visiting)
        quote = match.group("quote")
        return f"{match.group('head')}{quote}aslm-export-module:{dependency_id}{quote}{match.group('tail')}"

    rewritten = _IMPORT_RE.sub(rewrite, source)
    rewritten = _STATIC_URL_RE.sub(_inline_static_asset_url, rewritten)
    modules[module_id] = rewritten
    visiting.remove(module_id)


# Build the JSON module bundle embedded into the exported page, keyed by static-relative module id.
@lru_cache(maxsize=1)
def _export_module_bundle_json() -> str:
    modules: dict[str, str] = {}
    _collect_modules(_VIEWER_ENTRY, modules, set())
    bundle = {
        "entry": _VIEWER_ENTRY,
        "modules": {module_id: modules[module_id] for module_id in sorted(modules)},
    }
    return _json_for_script_tag(bundle)


# Export assets

# Build the map of icon tokens to inline SVG markup used by the exported viewer.
@lru_cache(maxsize=1)
def _export_icon_markup() -> dict[str, str]:
    markup: dict[str, str] = {}
    for relative_path in _UI_ICON_FILES.values():
        source_path = _STATIC_ROOT / relative_path
        if source_path.suffix.lower() == ".svg":
            markup[_icon_token(relative_path)] = _inline_svg_markup(relative_path)
    return markup


# Build the icon token map used by the shared icon factory.
@lru_cache(maxsize=1)
def _export_icon_paths() -> dict[str, str]:
    return {
        key: _icon_token(relative_path)
        for key, relative_path in _UI_ICON_FILES.items()
    }


# Build the data URI map for icons rendered through plain image tags.
@lru_cache(maxsize=1)
def _export_icon_sources() -> dict[str, str]:
    return {
        _icon_token(relative_path): _static_file_data_url(relative_path)
        for relative_path in _UI_ICON_FILES.values()
    }


# Bundle all static assets referenced by the export viewer into one stylesheet and one script.
@lru_cache(maxsize=1)
def export_assets() -> tuple[tuple[str, bytes], ...]:
    return (
        (_export_asset_path("app.css"), _export_style_text().encode("utf-8")),
        (_export_asset_path("app.js"), _export_script_text().encode("utf-8")),
    )


# Favicon export

# Normalize one domain or URL into the lowercase host used as the favicon lookup key.
def _normalize_favicon_domain(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    candidate = raw if re.match(r"^https?://", raw, re.I) else f"https://{raw}"
    try:
        host = (urlparse(candidate).hostname or "").strip().rstrip(".")
    except ValueError:
        return ""
    if not host:
        return ""
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return ""
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    if (
        not host
        or len(host) > 253
        or not re.match(r"^[a-z0-9.-]+$", host)
        or host in {"localhost", "localhost.localdomain"}
    ):
        return ""
    return host


# Recursively collect source domains from one activity segment payload.
def _collect_favicon_domains(value: Any, domains: set[str]) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if key in _FAVICON_DOMAIN_KEYS and isinstance(nested, str):
                domain = _normalize_favicon_domain(nested)
                if domain:
                    domains.add(domain)
            elif key in _FAVICON_URL_KEYS and isinstance(nested, str):
                domain = _normalize_favicon_domain(nested)
                if domain:
                    domains.add(domain)
            _collect_favicon_domains(nested, domains)
    elif isinstance(value, list):
        for item in value:
            _collect_favicon_domains(item, domains)
    elif isinstance(value, str):
        for match in _FAVICON_URL_RE.finditer(value):
            domain = _normalize_favicon_domain(match.group(0))
            if domain:
                domains.add(domain)


# Collect cached or resolved favicons for sources referenced by the exported messages and extra URLs.
def collect_export_favicons(
    messages: list[dict[str, Any]],
    extra_urls: Iterable[str] = (),
) -> tuple[list[tuple[str, bytes]], dict[str, str]]:
    domains: set[str] = set()
    for message in messages:
        for segment in message.get("activity_segments") or []:
            if isinstance(segment, dict) and segment.get("type") != "text":
                _collect_favicon_domains(segment, domains)
    for url in extra_urls:
        domain = _normalize_favicon_domain(url)
        if domain:
            domains.add(domain)
    if not domains:
        return [], {}

    try:
        from Apps.UI.views import _get_favicon_payload
    except Exception:
        # Without the favicon resolver the viewer simply keeps its letter fallback.
        return [], {}

    payloads: dict[str, tuple[str, bytes] | None] = {}
    executor = ThreadPoolExecutor(max_workers=min(_FAVICON_RESOLVE_WORKERS, len(domains)))
    try:
        futures = {executor.submit(_get_favicon_payload, domain): domain for domain in sorted(domains)}
        done, pending = wait(futures, timeout=_FAVICON_RESOLVE_TIMEOUT_SECONDS)
        for future in pending:
            future.cancel()
        for future in done:
            domain = futures[future]
            try:
                payloads[domain] = future.result()
            except Exception:
                # A failed lookup only omits that favicon; the viewer falls back to the domain letter.
                payloads[domain] = None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    entries: list[tuple[str, bytes]] = []
    mapping: dict[str, str] = {}
    for domain in sorted(payloads):
        payload = payloads[domain]
        if not payload:
            continue
        content_type, content = payload
        suffix = _FAVICON_SUFFIXES.get(str(content_type or "").lower(), ".png")
        archive_path = _export_asset_path(f"favicons/{domain}{suffix}")
        entries.append((archive_path, content))
        mapping[domain] = archive_path
    return entries, mapping


# HTML document

# Build the drawer shell markup cloned from the main page so shared message UI controls work.
def _export_overlay_markup() -> str:
    close_icon = _export_icon_markup().get(_icon_token("img/ui/x.svg"), "")
    reasoning_title = html.escape(translate("reasoning.title", fallback="Reasoning"))
    reasoning_panel = html.escape(translate("reasoning.panel", fallback="Reasoning panel"))
    reasoning_close = html.escape(translate("reasoning.closePanel", fallback="Close reasoning panel"))
    sources_title = html.escape(translate("sources.title", fallback="Sources"))
    sources_panel = html.escape(translate("sources.panel", fallback="Sources panel"))
    sources_close = html.escape(translate("sources.closePanel", fallback="Close sources panel"))
    close_svg = (
        f'<svg width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" '
        f'viewBox="0 0 24 24" aria-hidden="true">{close_icon}</svg>'
    )
    return f"""
<div class="reasoning-drawer" id="reasoningDrawer" aria-label="{reasoning_panel}" role="dialog" aria-modal="false">
    <div class="reasoning-drawer-resize-handle" id="reasoningDrawerResizeHandle" aria-hidden="true"></div>
    <div class="reasoning-drawer-header">
        <div class="reasoning-drawer-header-left">
            <span class="reasoning-drawer-icon" aria-hidden="true"></span>
            <span class="reasoning-drawer-title">{reasoning_title}</span>
            <span class="reasoning-drawer-summary" id="reasoningDrawerSummary"></span>
        </div>
        <button class="reasoning-drawer-close" id="reasoningDrawerClose" type="button" aria-label="{reasoning_close}">
            {close_svg}
        </button>
    </div>
    <div class="reasoning-drawer-body" id="reasoningDrawerBody"></div>
</div>
<div class="reasoning-drawer-backdrop" id="reasoningDrawerBackdrop"></div>
<div class="reasoning-drawer sources-drawer" id="sourcesDrawer" aria-label="{sources_panel}" role="dialog" aria-modal="false">
    <div class="reasoning-drawer-header">
        <div class="reasoning-drawer-header-left">
            <span class="reasoning-drawer-title">{sources_title}</span>
            <span class="reasoning-drawer-summary" id="sourcesDrawerCount"></span>
        </div>
        <button class="reasoning-drawer-close" id="sourcesDrawerClose" type="button" aria-label="{sources_close}">
            {close_svg}
        </button>
    </div>
    <div class="reasoning-drawer-body sources-drawer-body" id="sourcesDrawerBody"></div>
</div>
<div class="reasoning-drawer-backdrop" id="sourcesDrawerBackdrop"></div>
<div id="floating-media-root"></div>
<div class="export-hidden-controls" hidden aria-hidden="true">
    <textarea id="chatInput"></textarea>
    <textarea id="chatInputConv"></textarea>
    <button id="sendBtn" type="button"></button>
    <button id="sendBtnConv" type="button"></button>
    <input id="imageInput" type="file">
    <input id="imageInputConv" type="file">
    <div id="imagePreviewStrip"></div>
    <div id="imagePreviewStripConv"></div>
    <button id="attachBtn" type="button"></button>
    <button id="attachBtnConv" type="button"></button>
</div>
"""


# Build one standalone HTML document rendering the given chat messages with the app's UI modules.
def build_chat_html(
    title: str,
    messages: list[dict[str, Any]],
    favicon_map: dict[str, str] | None = None,
) -> str:
    locale_context = build_host_locale_template_context()
    theme_context = build_host_theme_template_context()
    html_lang = html.escape(str(locale_context.get("html_lang") or "en"))
    text_direction = html.escape(str(locale_context.get("text_direction") or "ltr"))
    color_scheme = "light" if theme_context.get("host_theme_effective") == "light" else "dark"
    safe_title = html.escape(str(title or "Chat"))
    export_payload = {"title": str(title or ""), "messages": messages}
    favicons = favicon_map if isinstance(favicon_map, dict) else {}
    host_theme_style = ""
    if theme_context.get("host_theme_available"):
        host_theme_style = (
            f'<style id="aslm-host-theme">{theme_context.get("host_theme_css_variables", "")}</style>'
        )
    style_tags = f'<link rel="stylesheet" href="{_export_asset_path("app.css")}">'
    script_tags = f'<script src="{_export_asset_path("app.js")}"></script>'
    return f"""<!DOCTYPE html>
<html lang="{html_lang}" dir="{text_direction}" style="color-scheme: {color_scheme};">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{safe_title}</title>
<link rel="icon" type="image/x-icon" href="{_static_file_data_url("favicon.ico", "image/x-icon")}">
{style_tags}
{host_theme_style}
<script type="application/json" id="aslmHostThemeData">{theme_context.get("host_theme_json", "{}")}</script>
<script type="application/json" id="aslmHostLocaleData">{locale_context.get("host_locale_json", "{}")}</script>
<script type="application/json" id="uiIconPathsData">{_json_for_script_tag(_export_icon_paths())}</script>
<script type="application/json" id="aslmExportIconData">{_json_for_script_tag(_export_icon_markup())}</script>
<script type="application/json" id="aslmExportIconSources">{_json_for_script_tag(_export_icon_sources())}</script>
<script type="application/json" id="aslmExportFavicons">{_json_for_script_tag(favicons)}</script>
<script type="application/json" id="aslmExportData">{_json_for_script_tag(export_payload)}</script>
</head>
<body class="export-page">
<div class="export-page-shell">
    <header class="export-header">
        <h1 class="export-title">{safe_title}</h1>
    </header>
    <div class="messages-area" id="messagesArea">
        <div class="messages-inner" id="messagesInner"></div>
    </div>
</div>
{_export_overlay_markup()}
{script_tags}
</body>
</html>
"""
