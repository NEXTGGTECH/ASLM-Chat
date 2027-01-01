# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import base64
import calendar
import html
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from Tools.generative_ui.server import widget_payload


# Static paths and rendering constants.
_STATIC_ROOT = Path(__file__).resolve().parent / "static"
_TONES = ("blue", "teal", "green", "orange", "purple", "pink", "gray")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


# Return the application theme tokens declared by the base stylesheet.
@lru_cache(maxsize=1)
def _base_root_variables() -> str:
    base_css = (_STATIC_ROOT / "css" / "main" / "base.css").read_text(encoding="utf-8")
    root_match = re.search(r":root\s*\{(.*?)\}", base_css, re.S)
    return root_match.group(1) if root_match else ""


# Return the real preview stylesheet kept beside the custom widget renderer.
@lru_cache(maxsize=1)
def _widget_preview_style() -> str:
    source_path = _STATIC_ROOT / "js" / "generative_ui" / "widget-preview-theme.js"
    source = source_path.read_text(encoding="utf-8")
    match = re.search(r"export const WIDGET_PREVIEW_STYLE = `(.*?)`;", source, re.S)
    return match.group(1) if match else ""


# Build the embedded Inter font-face declarations used by the widget interface.
def _font_face_css() -> str:
    faces = []
    for weight in (300, 400, 500, 600, 700):
        font_path = _STATIC_ROOT / "css" / "fonts" / "inter" / f"inter-latin-{weight}-normal.woff2"
        encoded = base64.b64encode(font_path.read_bytes()).decode("ascii")
        faces.append(
            '@font-face{font-family:"Inter";'
            f'src:url("data:font/woff2;base64,{encoded}") format("woff2");'
            f"font-weight:{weight};font-display:swap}}"
        )
    return "".join(faces)


# Return the stylesheet used by widgets embedded into Markdown exports.
@lru_cache(maxsize=1)
def widget_export_stylesheet() -> str:
    widget_css = (_STATIC_ROOT / "css" / "main" / "generative-ui.css").read_text(encoding="utf-8")
    root_vars = _base_root_variables()
    stylesheet = (
        "<style>\n"
        f"{_font_face_css()}\n"
        f".aslm-widget-export {{{root_vars}}}\n"
        ":where(.aslm-widget-export),\n"
        ":where(.aslm-widget-export) *,\n"
        ":where(.aslm-widget-export) *::before,\n"
        ":where(.aslm-widget-export) *::after {\n"
        "  box-sizing: border-box;\n"
        "  margin: 0;\n"
        "  padding: 0;\n"
        "}\n"
        ":where(.aslm-widget-export) {\n"
        "  color-scheme: dark;\n"
        "  accent-color: var(--c-primary);\n"
        "  color: var(--c-text);\n"
        "  font-family: var(--font);\n"
        "  font-size: var(--text-base);\n"
        "  line-height: var(--leading-ui);\n"
        "  -webkit-font-smoothing: antialiased;\n"
        "}\n"
        ":where(.aslm-widget-export) a {\n"
        "  color: var(--c-link);\n"
        "  text-decoration: none;\n"
        "  transition: color var(--t-fast);\n"
        "}\n"
        ":where(.aslm-widget-export) a:hover { color: var(--c-primary); }\n"
        ":where(.aslm-widget-export) button {\n"
        "  font-family: var(--font);\n"
        "  cursor: pointer;\n"
        "  border: none;\n"
        "  background: none;\n"
        "  color: inherit;\n"
        "}\n"
        ":where(.aslm-widget-export) input,\n"
        ":where(.aslm-widget-export) textarea,\n"
        ":where(.aslm-widget-export) select {\n"
        "  font-family: var(--font);\n"
        "  font-size: var(--text-base);\n"
        "  color: var(--c-text);\n"
        "  background: none;\n"
        "  border: none;\n"
        "  outline: none;\n"
        "}\n"
        ":where(.aslm-widget-export) pre,\n"
        ":where(.aslm-widget-export) code { direction: ltr; unicode-bidi: isolate; }\n"
        f"{widget_css}\n"
        "</style>"
    )
    if "</style" in widget_css.lower():
        raise ValueError("Unsupported style closing tag inside widget stylesheet")
    return stylesheet


# Escape one value for text or attribute contexts.
def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


# Validate an absolute web URL and return its normalized form or an empty string.
def _web_url(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        return ""
    return raw


# Render template-authored prose with minimal safe Markdown formatting.
def _format_text(value: Any) -> str:
    text = _esc(str(value or ""))
    text = _INLINE_CODE_RE.sub(r"<code>\1</code>", text)
    text = _BOLD_RE.sub(r"<strong>\1</strong>", text)
    text = _LINK_RE.sub(
        lambda match: (
            f'<a href="{match.group(2)}" target="_blank" rel="noopener noreferrer">{match.group(1)}</a>'
        ),
        text,
    )
    return text.replace("\n", "<br>")


# Return whether a value is truthy using the JavaScript widget expression semantics.
def _truth(value: Any) -> bool:
    if isinstance(value, list):
        return bool(value)
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0 and not math.isnan(value)
    return bool(value)


# Convert a number to the compact display text used by widget metrics.
def _format_number(value: Any, decimals: Any = None) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return "N/A"
    if isinstance(decimals, int) and not isinstance(decimals, bool) and 0 <= decimals <= 8:
        return f"{value:.{decimals}f}"
    if float(value).is_integer():
        return str(int(value))
    return format(value, ".6g")


# Evaluate a validated widget expression tree against the current control values.
def _evaluate(node: Any, values: dict[str, Any], depth: int = 0) -> Any:
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return node
    if isinstance(node, str):
        return values.get(node, float("nan"))
    if not isinstance(node, list) or not node or depth >= 32:
        return float("nan")
    op = node[0]
    if op == "text":
        return node[1] if len(node) > 1 and isinstance(node[1], str) else float("nan")
    a = _evaluate(node[1], values, depth + 1) if len(node) > 1 else float("nan")

    # Handle conditions and value helpers before binary arithmetic.
    if op == "if":
        return _evaluate(node[2] if _truth(a) else node[3], values, depth + 1)
    if op == "and":
        return 1 if _truth(a) and all(_truth(_evaluate(item, values, depth + 1)) for item in node[2:]) else 0
    if op == "or":
        return 1 if _truth(a) or any(_truth(_evaluate(item, values, depth + 1)) for item in node[2:]) else 0
    if op == "not":
        return 0 if _truth(a) else 1
    if op == "at":
        return a[node[2]] if isinstance(a, list) and isinstance(node[2], int) and 0 <= node[2] < len(a) else float("nan")
    if op == "len":
        return len(a) if isinstance(a, (str, list)) else float("nan")
    if op == "lower":
        return a.lower() if isinstance(a, str) else float("nan")
    if op == "sum":
        return sum(a) if isinstance(a, list) and all(isinstance(item, (int, float)) for item in a) else float("nan")
    if op == "abs":
        return abs(a) if isinstance(a, (int, float)) else float("nan")
    if op == "sqrt":
        return math.sqrt(a) if isinstance(a, (int, float)) and a >= 0 else float("nan")
    if op == "sin":
        return math.sin(a) if isinstance(a, (int, float)) else float("nan")
    if op == "cos":
        return math.cos(a) if isinstance(a, (int, float)) else float("nan")
    if op == "log":
        return math.log(a) if isinstance(a, (int, float)) and a > 0 else float("nan")
    if op == "floor":
        return math.floor(a) if isinstance(a, (int, float)) and math.isfinite(a) else float("nan")
    if op == "ceil":
        return math.ceil(a) if isinstance(a, (int, float)) and math.isfinite(a) else float("nan")

    b = _evaluate(node[2], values, depth + 1) if len(node) > 2 else float("nan")
    if op == "contains":
        return 1 if isinstance(a, (str, list)) and b in a else 0
    if op in ("in", "not in"):
        included = isinstance(b, (str, list)) and a in b
        return 1 if included == (op == "in") else 0
    if op in ("==", "!="):
        if isinstance(a, float) and math.isnan(a) or isinstance(b, float) and math.isnan(b):
            return float("nan")
        return 1 if (a == b) == (op == "==") else 0
    if op == "+" and (isinstance(a, str) or isinstance(b, str)):
        return f"{a}{b}"[:1000]
    if op in ("min", "max"):
        numbers = [a, b, *(_evaluate(item, values, depth + 1) for item in node[3:])]
        return (min(numbers) if op == "min" else max(numbers)) if all(
            isinstance(item, (int, float)) and math.isfinite(item) for item in numbers
        ) else float("nan")
    if op == "round" and isinstance(a, (int, float)) and math.isfinite(a):
        digits = 0 if len(node) < 3 else max(-8, min(8, round(b if isinstance(b, (int, float)) else 0)))
        factor = 10 ** digits
        return math.floor(a * factor + 0.5) / factor
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    if op == "clamp":
        upper = _evaluate(node[3], values, depth + 1)
        return min(upper, max(b, a)) if isinstance(upper, (int, float)) else float("nan")
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b if b != 0 else float("nan")
    if op == "%":
        return ((a % b) + b) % b if b != 0 else float("nan")
    if op == "**":
        try:
            return a ** b
        except (OverflowError, ValueError):
            return float("nan")
    if op == "<":
        return int(a < b)
    if op == "<=":
        return int(a <= b)
    if op == ">":
        return int(a > b)
    if op == ">=":
        return int(a >= b)
    return float("nan")


# Return whether a block or item is visible for the current expression scope.
def _visible(item: Any, values: dict[str, Any]) -> bool:
    if not isinstance(item, dict):
        return False
    return item.get("when") is None or _truth(_evaluate(item["when"], values))


# Resolve a tone class from optional tone and conditional tone rules.
def _tone(item: Any, index: int = 0, values: dict[str, Any] | None = None) -> str:
    values = values or {}
    source = item if isinstance(item, dict) else {"tone": item}
    selected = None
    for rule in source.get("tone_when") or []:
        if isinstance(rule, dict) and _visible(rule, values):
            selected = rule.get("tone")
            break
    selected = selected or source.get("tone")
    return f"widget-tone-{selected if selected in _TONES else _TONES[index % len(_TONES)]}"


# Format a value with an optional unit and decimal precision.
def _display(value: Any, unit: Any = "", decimals: Any = None) -> str:
    if isinstance(value, str):
        return value
    text = _format_number(value, decimals)
    return " ".join(part for part in (text, str(unit or "").strip()) if part)


# Resolve the numeric or text value of one metric or bar item.
def _item_value(item: dict[str, Any], values: dict[str, Any]) -> Any:
    if "expression" in item:
        return _evaluate(item["expression"], values)
    return item.get("text") if item.get("text") is not None else item.get("value")


# Format a metric value with matching labels or a secondary expression.
def _display_value(item: dict[str, Any], value: Any, values: dict[str, Any], unit: Any) -> str:
    for label in item.get("labels") or []:
        if isinstance(label, dict) and label.get("value") == value:
            return str(label.get("label") or "")
    if "secondary_expression" in item:
        second = _evaluate(item["secondary_expression"], values)
        if isinstance(value, (int, float)) and isinstance(second, (int, float)):
            return f"({_format_number(value, item.get('decimals'))}, {_format_number(second, item.get('decimals'))})"
        return "N/A"
    return _display(value, item.get("unit") or unit, item.get("decimals"))


# Resolve a card value or text expression against the current scope.
def _card_value(card: dict[str, Any], values: dict[str, Any]) -> Any:
    if "value_expression" in card:
        return _evaluate(card["value_expression"], values)
    return card.get("value", "")


# Resolve a card description expression against the current scope.
def _card_text(card: dict[str, Any], values: dict[str, Any]) -> str:
    if "text_expression" in card:
        return _display(_evaluate(card["text_expression"], values))
    return str(card.get("text") or "")


# Render the wrapper block shared by all widget component types.
def _block_shell(
    block: dict[str, Any],
    content: str,
    first: bool,
    widget_title: str,
    values: dict[str, Any],
) -> str:
    title = str(block.get("title") or "")
    if first and title == widget_title:
        title = ""
    classes = f"widget-block widget-block-{block.get('type', 'unknown')}"
    if block.get("tone") or block.get("tone_when"):
        classes += f" {_tone(block, 0, values)}"
    style = f' data-style="{_esc(block["style"])}"' if block.get("style") not in (None, "", "auto") else ""
    title_html = f'<h4 class="widget-block-title">{_esc(title)}</h4>' if title else ""
    note = f'<p class="widget-note">{_format_text(block.get("note"))}</p>' if block.get("note") else ""
    source = _render_source(block.get("source"))
    return (
        f'<div class="{classes}"{style}>{title_html}'
        f'<div class="widget-block-content">{content}</div>{note}{source}</div>'
    )


# Render a block source caption with an optional external link.
def _render_source(source: Any) -> str:
    if not isinstance(source, dict):
        return ""
    label = str(source.get("label") or "").strip()
    if not label:
        return ""
    url = _web_url(source.get("url"))
    caption = (
        f'<a class="widget-link" href="{_esc(url)}" target="_blank" rel="noopener noreferrer">{_esc(label)}</a>'
        if url else f"<span>{_esc(label)}</span>"
    )
    as_of = f'<span>{_esc(source.get("as_of"))}</span>' if source.get("as_of") else ""
    return f'<div class="widget-source">{caption}{as_of}</div>'


# Render an optional image reference, skipping local file IDs that are not embedded.
def _render_image(image: Any, css_class: str = "widget-card-image") -> tuple[str, str]:
    if not isinstance(image, dict):
        return "", ""
    src = _web_url(image.get("url")) or _web_url(image.get("thumbnail_url"))
    alt = str(image.get("alt") or "")
    if not src:
        return "", alt
    attrs = []
    for key in ("ratio", "fit"):
        value = image.get(key)
        if value and value != "original":
            attrs.append(f'data-{key}="{_esc(value)}"')
    attrs_text = (" " + " ".join(attrs)) if attrs else ""
    class_attr = f' class="{css_class}"' if css_class else ""
    return (
        f'<img{class_attr} src="{_esc(src)}" alt="{_esc(alt)}" loading="lazy" '
        f'referrerpolicy="no-referrer"{attrs_text}>',
        alt,
    )


# Render a metrics grid block.
def _render_metrics(block: dict[str, Any], values: dict[str, Any]) -> str:
    cells = []
    layout = ' data-layout="stretch"' if block.get("layout") == "stretch" else ""
    for index, item in enumerate(block.get("items") or []):
        if not _visible(item, values):
            continue
        classes = f"widget-metric {_tone(item, index, values)}"
        if item.get("tone") or item.get("tone_when"):
            classes += " widget-accented"
        value = _item_value(item, values)
        shown = _display_value(item, value, values, block.get("unit"))
        cells.append(
            f'<div class="{classes}"><dt>{_esc(item.get("label"))}</dt><dd>{_esc(shown)}</dd></div>'
        )
    return f'<dl class="widget-metrics"{layout}>{"".join(cells)}</dl>'


# Render progress bars or a stacked allocation block.
def _render_bars(block: dict[str, Any], values: dict[str, Any]) -> str:
    # Resolve visible items and the denominator shared by their bar widths.
    items = [item for item in block.get("items") or [] if _visible(item, values)]
    quantities = [{**item, "_value": _item_value(item, values)} for item in items]
    sizes = [abs(item["_value"]) if isinstance(item["_value"], (int, float)) else 0 for item in quantities]
    stacked = block.get("type") == "stacked"
    total = max(sum(sizes) if stacked else (max(sizes) if sizes else 0),
                float(block.get("total") or 0) if isinstance(block.get("total"), (int, float)) else 0) or 1

    # Build either one shared stacked track or individual progress rows.
    rows = []
    stack_parts = []
    for index, item in enumerate(quantities):
        tone = _tone(item, index, values)
        width = 100 * sizes[index] / total
        shown = _display_value(item, item["_value"], values, block.get("unit"))
        if stacked:
            stack_parts.append(f'<span class="widget-bar-fill {tone}" style="width:{width:.4f}%"></span>')
        else:
            track = (
                f'<span class="widget-bar-track"><span class="widget-bar-fill {tone}" '
                f'style="width:{width:.4f}%"></span></span>'
            )
            rows.append(
                '<div class="widget-bar-row"><div class="widget-value-row">'
                f'<span>{_esc(item.get("label"))}</span><strong>{_esc(shown)}</strong></div>{track}</div>'
            )
    if stacked:
        track = f'<div class="widget-bar-track" aria-hidden="true">{"".join(stack_parts)}</div>'
        rows = [
            '<div class="widget-bar-row"><div class="widget-value-row">'
            f'<span class="widget-legend-label {_tone(item, index, values)}">{_esc(item.get("label"))}</span>'
            f'<strong>{_esc(_display_value(item, item["_value"], values, block.get("unit")))}</strong>'
            "</div></div>"
            for index, item in enumerate(quantities)
        ]
        return f'<div class="widget-bars">{track}{"".join(rows)}</div>'
    return f'<div class="widget-bars">{"".join(rows)}</div>'


# Render one card tile used by grids, lists, comparisons, and carousels.
def _render_card(card: dict[str, Any], values: dict[str, Any], layout: str, heading: str = "") -> str:
    # Resolve visibility, image, link, and card classes before building its content.
    if not isinstance(card, dict) or not _visible(card, values):
        return ""
    image_html, alt = _render_image(card.get("image"))
    href = _web_url(card.get("href")) or _web_url((card.get("image") or {}).get("page_url"))
    tag = "a" if href else "article"
    attributes = f' href="{_esc(href)}" target="_blank" rel="noopener noreferrer"' if href else ""
    classes = "widget-card"
    if image_html:
        classes += " widget-photo-card"
    if layout == "media":
        classes += " widget-media-card"
    if card.get("tone") or card.get("tone_when"):
        classes += f" widget-accented {_tone(card, 0, values)}"

    # Build title, value, and text only from the fields present on the card.
    content = []
    title = str(card.get("title") or "")
    if title and not (title == heading and (image_html or card.get("value") or card.get("text"))):
        icon = f'<span class="widget-card-icon">{_esc(card.get("icon"))}</span>' if card.get("icon") else ""
        content.append(f'<h5 class="widget-card-title">{icon}{_esc(title)}</h5>')
    elif card.get("icon"):
        content.append(f'<h5 class="widget-card-title">{_esc(card.get("icon"))}</h5>')
    value = _card_value(card, values)
    if value not in ("", None):
        content.append(f'<strong class="widget-card-value"><bdi>{_esc(_display(value))}</bdi></strong>')
    text = _card_text(card, values)
    if text:
        content.append(f'<div class="widget-card-text">{_format_text(text)}</div>')
    content_html = f'<div class="widget-card-content">{"".join(content)}</div>' if content else ""
    note = f'<p class="widget-note">{_esc(alt)}</p>' if (card.get("image") and not image_html and alt) else ""
    return f'<{tag} class="{classes}"{attributes}>{image_html}{content_html}{note}</{tag}>'


# Render a grid or media card list.
def _render_cards(block: dict[str, Any], values: dict[str, Any], layout: str, heading: str = "") -> str:
    cards = [
        card for card in (block.get("cards") or [])
        if _visible(card, values)
    ]
    rendered = "".join(_render_card(card, values, layout, heading if len(cards) == 1 else "") for card in cards[:12])
    if layout == "media":
        side = f' data-side="{_esc(block["side"])}"' if block.get("side") else ""
        size = f' data-size="{_esc(block["size"])}"' if block.get("size") else ""
        return f'<div class="widget-media"{side}{size}>{rendered}</div>'
    columns = max(1, min(int(block.get("grid_columns") or 4), len(cards) or 1))
    layout_name = block.get("layout") if block.get("type") == "grid" and block.get("layout") else "auto"
    style = f' style="--widget-columns:{columns}"'
    classes = "widget-grid"
    if len(cards) == 1 and not any(card.get("image") for card in cards):
        classes += " widget-grid-single"
    return f'<div class="{classes}" data-layout="{_esc(layout_name)}"{style}>{rendered}</div>'


# Render paired or stacked comparison blocks.
def _render_comparison(block: dict[str, Any], values: dict[str, Any], heading: str = "") -> str:
    before = block.get("cards") or []
    after = block.get("after") or []
    labels = block.get("labels") or []
    transition = str(block.get("transition") or "")
    layout = block.get("layout") or "stacked"

    # Render paired states side by side, or keep independent before/after groups.
    if layout == "paired" and len(after) == len(before):
        rows = []
        for index, (left, right) in enumerate(zip(before, after)):
            left_html = _render_card(left, values, "grid") if _visible(left, values) else "<span></span>"
            right_html = _render_card(right, values, "grid") if _visible(right, values) else "<span></span>"
            rows.append(f'<div class="widget-pair-cells">{left_html}{right_html}</div>')
        label_html = "".join(
            f'<strong class="widget-card-title">{_esc(label)}</strong>' for label in labels if label
        )
        transition_html = f'<div class="widget-transition">{_esc(transition)}</div>' if transition else ""
        return f'<div class="widget-comparison widget-comparison-paired">{label_html}{transition_html}{"".join(rows)}</div>'
    groups = []
    for index, cards in enumerate((before, after)):
        label = f'<strong class="widget-card-title">{_esc(labels[index])}</strong>' if index < len(labels) and labels[index] else ""
        cards_html = "".join(
            _render_card(card, values, "grid") for card in cards if _visible(card, values)
        )
        groups.append(f'<div class="widget-comparison-state">{label}<div class="widget-grid">{cards_html}</div></div>')
    transition_html = f'<div class="widget-transition">{_esc(transition)}</div>' if transition else ""
    return f'<div class="widget-comparison widget-comparison-{_esc(layout)}">{groups[0]}{transition_html}{groups[1]}</div>'


# Render a carousel as static slides for every visible card.
def _render_carousel(block: dict[str, Any], values: dict[str, Any]) -> str:
    cards = [card for card in block.get("cards") or [] if _visible(card, values)]
    slides = "".join(
        f'<div class="widget-carousel-slide">{_render_card(card, values, "grid")}</div>'
        for card in cards[:12]
    )
    return f'<div class="widget-carousel">{slides}</div>'


# Render a before/after image comparison block.
def _render_image_comparison(block: dict[str, Any]) -> str:
    figures = []
    for key in ("before", "after"):
        image = block.get(key) or {}
        image_html, alt = _render_image({**image, "ratio": image.get("ratio") or "wide"})
        label = str(image.get("label") or "")
        caption = f"<figcaption>{_esc(label)}</figcaption>" if label else ""
        fallback = f'<span class="widget-note">{_esc(alt)}</span>' if not image_html and alt else ""
        figures.append(f'<figure class="widget-figure">{image_html}{fallback}{caption}</figure>')
    mode = block.get("mode") or "side_by_side"
    return f'<div class="widget-image-comparison widget-image-comparison-{_esc(mode)}"><div class="widget-image-pair">{"".join(figures)}</div></div>'


# Render a table block with optional rank column and footer row.
def _render_table(block: dict[str, Any], values: dict[str, Any] | None = None) -> str:
    # Build the header, body rows, and optional footer from the normalized table fields.
    columns = [str(column) for column in (block.get("columns") or [])[:8]]
    head_cells = []
    if block.get("rank"):
        head_cells.append('<th class="widget-row-rank" scope="col">#</th>')
    head_cells.extend(f'<th scope="col">{_esc(column)}</th>' for column in columns)
    body_rows = []
    for index, record in enumerate(block.get("rows") or []):
        cells = [f'<td>{_esc(value if isinstance(value, str) else _format_number(value))}</td>' for value in record[:len(columns)]]
        rank = '<td class="widget-row-rank">#</td>' if block.get("rank") else ""
        if block.get("rank"):
            rank = f'<td class="widget-row-rank">{index + 1}</td>'
        body_rows.append(f"<tr>{rank}{''.join(cells)}</tr>")
    foot = ""
    if block.get("footer"):
        cells = "".join(
            f'<td>{_esc(cell if isinstance(cell, str) else _format_number(cell))}</td>'
            for cell in block["footer"][:len(columns)]
        )
        rank = '<td class="widget-row-rank"></td>' if block.get("rank") else ""
        foot = f"<tfoot><tr>{rank}{cells}</tr></tfoot>"
    return (
        '<div class="widget-table-container"><table class="widget-table">'
        f'<thead><tr>{"".join(head_cells)}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>{foot}</table></div>'
    )


# Render one tab or details panel body.
def _render_panel(panel: dict[str, Any], values: dict[str, Any], heading: str = "") -> str:
    parts = []
    text = str(panel.get("text") or "")
    if text:
        parts.append(f'<div class="widget-card-text widget-prose">{_format_text(text)}</div>')
    if panel.get("columns") or panel.get("rows"):
        parts.append(_render_table(panel, values))
    if panel.get("blocks"):
        parts.append(_render_blocks(panel["blocks"], values, heading))
    return "".join(parts)


# Render a tabs block as labeled static panels inside the shared panel container.
def _render_tabs(block: dict[str, Any], values: dict[str, Any], heading: str = "") -> str:
    panels = []
    for tab in block.get("tabs") or []:
        if not _visible(tab, values):
            continue
        label = str(tab.get("label") or "")
        heading_html = f'<strong class="widget-card-title">{_esc(label)}</strong>' if label else ""
        panels.append(
            f'<div class="widget-panel">{heading_html}{_render_panel(tab, values, label or heading)}</div>'
        )
    return f'<div class="widget-panels"><div class="widget-panel-content">{"".join(panels)}</div></div>'


# Render a details block using native disclosure elements.
def _render_details(block: dict[str, Any], values: dict[str, Any], heading: str = "") -> str:
    sections = []
    for section in block.get("sections") or []:
        if not _visible(section, values):
            continue
        opened = " open" if section.get("open") else ""
        sections.append(
            f'<details class="widget-details"{opened}><summary>{_esc(section.get("label"))}</summary>'
            f'<div class="widget-panel">{_render_panel(section, values, heading)}</div></details>'
        )
    return f'<div class="widget-panels">{"".join(sections)}</div>'


# Render an editor or code block as static preformatted text.
def _render_editor(block: dict[str, Any]) -> str:
    language = str(block.get("language") or "")
    label = f'<span class="widget-code-language">{_esc(language)}</span>' if language else ""
    css_class = "widget-code language-" + re.sub(r"[^a-z0-9_-]+", "", language.lower()) if language else "widget-code"
    return (
        f'<div class="widget-editor">{label}<pre class="{css_class}">'
        f'<code>{_esc(block.get("text") or "")}</code></pre></div>'
    )


# Render a bounded line diff block.
def _render_diff(block: dict[str, Any]) -> str:
    lines = []
    for op, line in (block.get("lines") or [])[:360]:
        kind = "add" if op == "+" else ("remove" if op == "-" else "keep")
        lines.append(f'<span class="widget-diff-{kind}">{_esc(f"{op} {line}\n")}</span>')
    return f'<pre class="widget-diff">{"".join(lines)}</pre>'


# Render action buttons as safe links or plain labels.
def _render_actions(block: dict[str, Any]) -> str:
    actions = []
    for action in block.get("actions") or []:
        label = _esc(action.get("label"))
        href = _web_url(action.get("href"))
        if href:
            actions.append(
                f'<a class="widget-link" href="{_esc(href)}" target="_blank" rel="noopener noreferrer">{label}</a>'
            )
        elif action.get("prompt"):
            actions.append(f'<span class="widget-button">{label}</span>')
    return f'<div class="widget-switches">{"".join(actions)}</div>'


# Render a static converter showing the default source and target values.
def _render_converter(block: dict[str, Any]) -> str:
    units = block.get("units") or []
    by_id = {unit.get("id"): unit for unit in units if isinstance(unit, dict)}
    source = by_id.get(block.get("from")) or (units[0] if units else {})
    target = by_id.get(block.get("to")) or (units[1] if len(units) > 1 else {})
    value = block.get("value")
    try:
        result = (float(value) * float(source.get("factor", 1)) + float(source.get("offset", 0))
                  - float(target.get("offset", 0))) / float(target.get("factor", 1))
    except (TypeError, ValueError, ZeroDivisionError):
        result = float("nan")

    # Build the unit select markup with the requested unit preselected.
    def unit_select(selected_id: Any) -> str:
        options = "".join(
            f'<option value="{_esc(unit.get("id"))}"'
            f'{" selected" if unit.get("id") == selected_id else ""}>{_esc(unit.get("label"))}</option>'
            for unit in units if isinstance(unit, dict)
        )
        return f"<select>{options}</select>"

    # Render one converter field using the same input and select elements as the app widget.
    def field(unit: Any, amount: Any, label: str) -> str:
        return (
            '<div class="widget-converter-field">'
            f'<input type="number" step="any" readonly value="{_esc(_format_number(amount))}" '
            f'aria-label="{_esc(label)}">'
            f'{unit_select(unit.get("id"))}</div>'
        )
    return (
        f'<div class="widget-converter">{field(source, value, "Source amount")}'
        '<button class="widget-button widget-converter-swap" type="button" aria-label="Swap units">⇄</button>'
        f'{field(target, result, "Target amount")}</div>'
    )


# Render a schedule or event list block.
def _render_events(block: dict[str, Any]) -> str:
    rows = []
    for item in (block.get("items") or [])[:48]:
        time_text = " · ".join(part for part in (str(item.get("date") or ""), str(item.get("time") or "")) if part)
        title = _esc(item.get("title"))
        href = _web_url(item.get("href"))
        title_html = (
            f'<a class="widget-link" href="{_esc(href)}" target="_blank" rel="noopener noreferrer">{title}</a>'
            if href else f"<strong>{title}</strong>"
        )
        time_html = f'<time class="widget-event-time">{_esc(time_text)}</time>' if time_text else ""
        detail_html = f'<span class="widget-note">{_esc(item.get("detail"))}</span>' if item.get("detail") else ""
        rows.append(f'<li class="widget-event {_tone(item)}">{time_html}{title_html}{detail_html}</li>')
    return f'<ul class="widget-event-list">{"".join(rows)}</ul>'


# Render a compact month calendar with the events for the first occupied day.
def _render_calendar(block: dict[str, Any]) -> str:
    month = str(block.get("month") or "")
    items = block.get("items") or []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        grouped.setdefault(str(item.get("date") or ""), []).append(item)
    try:
        year, month_number = (int(part) for part in month.split("-", 1))
        weeks = calendar.Calendar(firstweekday=0).monthdayscalendar(year, month_number)
        month_label = f"{calendar.month_name[month_number]} {year}"
    except (ValueError, IndexError):
        year, month_number, weeks, month_label = 0, 0, [], month
    weekdays = "".join(
        f'<span class="widget-calendar-weekday">{_esc(calendar.day_abbr[index])}</span>' for index in range(7)
    )
    selected_date = next((date for date in sorted(grouped) if date.startswith(f"{year:04d}-{month_number:02d}")), "")
    days = []
    for week in weeks:
        for day in week:
            if not day:
                days.append("<span></span>")
                continue
            date = f"{year:04d}-{month_number:02d}-{day:02d}"
            if date in grouped:
                pressed = "true" if date == selected_date else "false"
                days.append(
                    f'<button class="widget-button" type="button" data-date="{date}" '
                    f'aria-pressed="{pressed}" aria-label="{date}">{day}</button>'
                )
            else:
                days.append(f'<span class="widget-calendar-day">{day}</span>')
    details = (
        '<div class="widget-calendar-details">'
        f'{_render_events({"items": grouped.get(selected_date, [])})}</div>'
        if selected_date else '<div class="widget-calendar-details"></div>'
    )
    return (
        f'<div class="widget-calendar"><strong class="widget-calendar-month">{_esc(month_label)}</strong>'
        f'<div class="widget-calendar-days">{weekdays}{"".join(days)}</div>{details}</div>'
    )


# Render a checklist block with read-only checkboxes.
def _render_checklist(block: dict[str, Any], values: dict[str, Any]) -> str:
    items = [item for item in block.get("items") or [] if _visible(item, values)][:32]
    done = sum(1 for item in items if item.get("checked"))
    heading = ""
    if items and block.get("progress") is not False:
        heading = (
            '<div class="widget-value-row"><progress class="widget-task-progress" value="%d" max="%d">'
            '</progress><output class="widget-note widget-task-count">%d / %d</output></div>'
            % (done, len(items), done, len(items))
        )
    rows = []
    for item in items:
        checked = " checked" if item.get("checked") else ""
        detail = f'<small class="widget-note">{_esc(item.get("detail"))}</small>' if item.get("detail") else ""
        rows.append(
            f'<label class="widget-task"><input type="checkbox" disabled{checked}>'
            f'<span class="widget-task-label">{_esc(item.get("label"))}{detail}</span></label>'
        )
    return f'<div class="widget-checklist">{heading}{"".join(rows)}</div>'


# Render a quiz block with read-only answer choices.
def _render_quiz(block: dict[str, Any], values: dict[str, Any]) -> str:
    groups = []
    for item in [item for item in block.get("items") or [] if _visible(item, values)][:32]:
        choices = []
        for index, option in enumerate(item.get("options") or []):
            checked = " checked" if item.get("answer") == index else ""
            choices.append(
                f'<label class="widget-choice"><input type="radio" disabled{checked}>'
                f'<span>{_esc(option)}</span></label>'
            )
        groups.append(
            f'<fieldset class="widget-quiz-question"><legend>{_esc(item.get("question"))}</legend>'
            f'{"".join(choices)}</fieldset>'
        )
    return f'<div class="widget-quiz">{"".join(groups)}</div>'


# Render flashcards as closed native disclosure panels.
def _render_flashcards(block: dict[str, Any], values: dict[str, Any]) -> str:
    cards = []
    for item in [item for item in block.get("items") or [] if _visible(item, values)][:32]:
        cards.append(
            '<div class="widget-panel"><details class="widget-details">'
            f'<summary>{_esc(item.get("front"))}</summary>'
            f'<p class="widget-card-text">{_esc(item.get("back"))}</p></details></div>'
        )
    return f'<div class="widget-flashcards">{"".join(cards)}</div>'


# Render a scoreboard block with team scores and optional period stats.
def _render_scoreboard(block: dict[str, Any], values: dict[str, Any], heading: str = "") -> str:
    # Render the optional match heading and the two team summaries.
    out_parts = []
    event = str(block.get("event") or "")
    venue = str(block.get("venue") or "")
    if event or venue:
        heading_parts = []
        if event:
            heading_parts.append(f"<strong>{_esc(event)}</strong>")
        if venue:
            heading_parts.append(f'<span class="widget-note">{_esc(venue)}</span>')
        out_parts.append(f'<div class="widget-match-heading">{"".join(heading_parts)}</div>')
    teams = [team for team in (block.get("teams") or [])[:2] if isinstance(team, dict)]
    is_final = block.get("final")
    if is_final is None:
        is_final = str(block.get("status") or "").strip().lower() == "final"
    team_html = []
    for index, team in enumerate(teams):
        classes = "widget-team widget-team-away" if index else "widget-team widget-team-home"
        own_score, other_score = team.get("score"), teams[1 - index].get("score") if len(teams) == 2 else None
        if is_final and len(teams) == 2 and isinstance(own_score, (int, float)) and isinstance(other_score, (int, float)):
            if own_score > other_score:
                classes += " is-winner"
        identity = []
        image_html, _alt = _render_image(team.get("image"), "")
        if image_html:
            identity.append(image_html)
        record = f'<small class="widget-note">{_esc(team.get("record"))}</small>' if team.get("record") else ""
        identity.append(f'<div class="widget-team-name">{_esc(team.get("name"))}{record}</div>')
        team_html.append(
            f'<div class="{classes}"><div class="widget-team-identity">{"".join(identity)}</div>'
            f'<strong class="widget-team-score">{_esc(_format_number(team.get("score")))}</strong></div>'
        )

    # Place the status/date block between the home and away teams.
    match_parts = []
    if team_html:
        match_parts.append(team_html[0])
    info_parts = []
    if block.get("status"):
        info_parts.append(f'<strong>{_esc(block.get("status"))}</strong>')
    if block.get("date"):
        info_parts.append(f'<time class="widget-note">{_esc(block.get("date"))}</time>')
    if info_parts:
        match_parts.append(f'<div class="widget-match-info">{"".join(info_parts)}</div>')
    if len(team_html) > 1:
        match_parts.append(team_html[1])
    out_parts.append(f'<div class="widget-scoreboard-match">{"".join(match_parts)}</div>')

    # Render the period table and any statistics tabs with the shared tab renderer.
    periods = block.get("periods") or []
    if periods and teams:
        period_heads = "".join(
            f'<th scope="col">{_esc(period.get("label"))}</th>' for period in periods if isinstance(period, dict)
        )
        period_rows = []
        for index, team in enumerate(teams):
            cells = []
            for period in periods:
                scores = period.get("scores") if isinstance(period, dict) else None
                if isinstance(scores, list) and len(scores) > index:
                    cells.append(f'<td>{_esc(_format_number(scores[index]))}</td>')
            cells.append(f'<td>{_esc(_format_number(team.get("score")))}</td>')
            short_name = str(team.get("short_name") or team.get("name") or "")
            title = f' title="{_esc(team.get("name"))}"' if team.get("short_name") else ""
            period_rows.append(f'<tr><th scope="row"{title}>{_esc(short_name)}</th>{"".join(cells)}</tr>')
        out_parts.append(
            '<div class="widget-table-container"><table class="widget-table widget-score-periods">'
            f'<thead><tr><th scope="col">Team</th>{period_heads}<th scope="col">Total</th></tr></thead>'
            f'<tbody>{"".join(period_rows)}</tbody></table></div>'
        )
    tabs = block.get("tabs") or []
    if tabs:
        out_parts.append(_render_tabs({"tabs": tabs}, values, heading))
    return f'<div class="widget-scoreboard">{"".join(out_parts)}</div>'


# Render a matrix or segments grid with the shared cell layout classes.
def _render_cells(block: dict[str, Any], values: dict[str, Any]) -> str:
    columns = block.get("columns") or []
    lanes = block.get("lanes") or []
    matrix = block.get("type") == "matrix"
    row_headings = matrix and any(lane.get("label") for lane in lanes)
    count = max([1, len(columns)] + [len(lane.get("cells") or []) for lane in lanes])
    parts = []
    if columns:
        header = '<div class="widget-cell-line">' + "".join(
            f'<span class="widget-note">{_esc(column)}</span>' for column in columns
        ) + "</div>"
        if row_headings:
            parts.append(f'<div class="widget-matrix-row"><span class="widget-matrix-corner"></span>{header}</div>')
        else:
            parts.append(header)
    for lane in lanes:
        cells = []
        for index, cell in enumerate((lane.get("cells") or [])[:24]):
            if not _visible(cell, values):
                continue
            style = f' style="grid-column-start:{index + 1}"' if matrix else ""
            cells.append(
                f'<span class="widget-cell {_tone(cell, 0, values)}"{style}>{_esc(cell.get("label"))}</span>'
            )
        cell_line = f'<div class="widget-cell-line">{"".join(cells)}</div>'
        label = str(lane.get("label") or "")
        label_html = f'<strong class="widget-lane-label">{_esc(label)}</strong>' if (row_headings or label) else ""
        if row_headings:
            parts.append(f'<div class="widget-matrix-row">{label_html}{cell_line}</div>')
        else:
            if label_html:
                parts.append(label_html)
            parts.append(cell_line)
    return (
        f'<div class="widget-cells" style="--widget-cell-columns:{count}">'
        f'{"".join(parts)}<output class="widget-cell-detail" hidden></output></div>'
    )


# Render a sequence diagram with actor columns and directed message arrows.
def _render_sequence(block: dict[str, Any], values: dict[str, Any]) -> str:
    actors = [str(actor) for actor in (block.get("actors") or [])]
    headers = "".join(f'<strong class="widget-sequence-actor">{_esc(actor)}</strong>' for actor in actors)
    rows = [f'<div class="widget-sequence-row">{headers}</div>']
    for item in block.get("messages") or []:
        if not _visible(item, values):
            continue
        start = int(item.get("from", 0))
        end = int(item.get("to", 0))
        if not (0 <= start < len(actors) and 0 <= end < len(actors)):
            continue
        direction = "right" if start < end else "left"
        reply = " is-reply" if item.get("reply") else ""
        column_start = min(start, end) + 1
        column_end = max(start, end) + 2
        rows.append(
            '<div class="widget-sequence-row widget-sequence-message">'
            f'<div class="widget-sequence-arrow{reply}" data-direction="{direction}" '
            f'style="grid-column:{column_start} / {column_end}" '
            f'aria-label="{_esc(actors[start])} → {_esc(actors[end])} · {_esc(item.get("label"))}">'
            f'{_esc(item.get("label"))}</div></div>'
        )
    return (
        '<div class="widget-sequence-scroll">'
        f'<div class="widget-sequence" style="--widget-actor-count:{len(actors)}">{"".join(rows)}</div></div>'
    )


# Render a flow diagram as layered HTML nodes with edge captions.
def _render_flow(block: dict[str, Any], values: dict[str, Any]) -> str:
    # Group the visible nodes by their computed level and render one row per level.
    nodes = [node for node in block.get("nodes") or [] if _visible(node, values)][:24]
    levels = {}
    for node in nodes:
        levels.setdefault(node.get("level", 0), []).append(node)
    rows = []
    for level in sorted(levels):
        row_nodes = []
        for index, node in enumerate(levels[level]):
            kind = f' data-kind="{_esc(node["kind"])}"' if node.get("kind") else ""
            group = f'<small class="widget-flow-group">{_esc(node.get("group"))}</small>' if node.get("group") else ""
            detail = f'<small>{_esc(node.get("detail"))}</small>' if node.get("detail") else ""
            row_nodes.append(
                f'<div class="widget-flow-node {_tone(node, index, values)}"{kind}>{group}'
                f'<strong>{_esc(node.get("label"))}</strong>{detail}</div>'
            )
        rows.append(f'<div class="widget-flow-row">{"".join(row_nodes)}</div>')
    edge_labels = [
        f'{_esc(edge.get("source"))} → {_esc(edge.get("target"))}'
        + (f' ({_esc(edge.get("label"))})' if edge.get("label") else "")
        for edge in block.get("edges") or []
    ]
    edges_html = f'<p class="widget-note">{" · ".join(edge_labels)}</p>' if edge_labels else ""
    direction = ' data-direction="horizontal"' if block.get("direction") == "horizontal" else ""
    return f'<div class="widget-flow-scroll"><div class="widget-flow"{direction}>{"".join(rows)}{edges_html}</div></div>'


# Render a timeline or Gantt block with positioned interval bars.
def _render_timeline(block: dict[str, Any], values: dict[str, Any]) -> str:
    # Resolve visible lanes and the finite axis range used to position each interval.
    lanes = []
    all_spans = []
    for lane in block.get("lanes") or []:
        if not _visible(lane, values):
            continue
        spans = []
        for span in lane.get("spans") or []:
            if not _visible(span, values):
                continue
            start = _evaluate(span["start_expression"], values) if "start_expression" in span else span.get("start")
            end = _evaluate(span["end_expression"], values) if "end_expression" in span else span.get("end")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start:
                spans.append({**span, "_start": start, "_end": end})
                all_spans.append((start, end))
        lanes.append((lane, spans))
    if not all_spans:
        return ""
    if block.get("fixed_x") and isinstance(block.get("x"), list) and len(block["x"]) == 2:
        low, high = block["x"]
    else:
        low = min(start for start, _end in all_spans)
        high = max(end for _start, end in all_spans)
    span = high - low or 1
    rows = []
    for lane_index, (lane, spans) in enumerate(lanes):
        bars = []
        for index, item in enumerate(spans):
            left = 100 * (item["_start"] - low) / span
            width = 100 * (item["_end"] - item["_start"]) / span
            bars.append(
                f'<span class="widget-interval {_tone(item, index, values)}" '
                f'style="left:{left:.3f}%;width:{width:.3f}%" '
                f'title="{_esc(item.get("label"))}">{_esc(item.get("label"))}</span>'
            )
        label = f'<strong class="widget-lane-label">{_esc(lane.get("label"))}</strong>' if lane.get("label") else ""
        rows.append(f'{label}<div class="widget-lane">{"".join(bars)}</div>')
    return f'<div class="widget-timeline"><div class="widget-timeline-tracks">{"".join(rows)}</div></div>'


# Sample a formula series for a static chart render.
def _plot_points(series: dict[str, Any], dataset: dict[str, Any], values: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(series.get("points"), list):
        return [point for point in series["points"] if isinstance(point, dict)]
    if "expression" not in series:
        return []
    bounds = dataset.get("x")
    if not isinstance(bounds, list) or len(bounds) != 2:
        return []
    points = []
    for index in range(41):
        x = bounds[0] + (bounds[1] - bounds[0]) * index / 40
        y = _evaluate(series["expression"], {**values, "x": x})
        points.append({"x": x, "y": y})
    return points


# Render a static SVG or proportion plot using the shared widget chart classes.
def _render_plot(block: dict[str, Any], values: dict[str, Any]) -> str:
    kind = block.get("kind") or "line"

    # Draw pie, donut, and gauge charts with SVG sectors and the shared value legend.
    if kind in ("pie", "donut", "gauge"):
        items = [item for item in block.get("items") or [] if _visible(item, values)]
        amounts = []
        for item in items:
            item_amount = _item_value(item, values)
            amounts.append(
                max(0.0, float(item_amount))
                if isinstance(item_amount, (int, float)) and math.isfinite(item_amount) else 0.0
            )
        given_total = block.get("total")
        total = max(
            float(given_total) if isinstance(given_total, (int, float)) else 0,
            sum(amounts),
        ) or 1
        svg_parts = []
        if kind == "pie":
            svg_parts.append('<circle cx="80" cy="80" r="66" class="widget-share-background"></circle>')
        else:
            svg_parts.append('<circle cx="80" cy="80" r="59" class="widget-share-track"></circle>')
        legend = []
        cursor = 0.0
        for index, item in enumerate(items):
            amount = amounts[index]
            tone = _tone(item, index, values)
            if amount > 0:
                portion = 100 * amount / total
                svg_parts.append(
                    f'<circle cx="80" cy="80" r="{33 if kind == "pie" else 59}" pathLength="100" '
                    f'transform="rotate(-90 80 80)" class="widget-share {tone}" '
                    f'stroke-width="{66 if kind == "pie" else 16}" '
                    f'stroke-dasharray="{portion:.4f} 100" stroke-dashoffset="{-cursor:.4f}">'
                    f'<title>{_esc(item.get("label"))} · {_esc(_format_number(portion))}%</title></circle>'
                )
                cursor += portion
            shown = _display_value(item, _item_value(item, values), values, block.get("unit"))
            legend.append(
                f'<li class="widget-legend-label {tone}">'
                f'{_esc(item.get("label"))} · {_esc(shown)}</li>'
            )
        if kind != "pie":
            centre = (
                f'{_format_number(100 * sum(amounts) / total)}%' if kind == "gauge"
                else _display(sum(amounts), block.get("unit"))
            )
            svg_parts.append(
                f'<text x="80" y="85" text-anchor="middle" class="widget-share-value">{_esc(centre)}</text>'
            )
        legend_html = (
            f'<ul class="widget-share-legend">{"".join(legend)}</ul>'
            if block.get("legend") is not False and items else ""
        )
        empty = '<span class="widget-note">No data</span>' if not items else ""
        return (
            f'<div class="widget-proportions widget-proportions-{_esc(kind)}">'
            f'<svg viewBox="0 0 160 160" role="img" '
            f'aria-label="{_esc(block.get("title") or "Distribution")}">'
            f'{"".join(svg_parts)}</svg>{legend_html}{empty}</div>'
        )

    # Collect the visible series and derive finite x/y bounds for the static SVG.
    dataset = (block.get("periods") or [block])[0] if block.get("periods") else block
    series = [item for item in dataset.get("series") or [] if _visible(item, values)][:8]
    sampled = []
    for index, item in enumerate(series):
        points = _plot_points(item, dataset, values)
        valid = [
            point for point in points
            if isinstance(point.get("y"), (int, float)) and math.isfinite(point["y"])
        ]
        if valid:
            sampled.append((index, item, valid))
    if not sampled:
        return (
            f'<div class="widget-plot widget-plot-{_esc(kind)}"><div class="widget-plot-body">'
            '<p class="widget-note">No data to plot</p></div></div>'
        )
    xs = [
        point["x"] for _index, _item, points in sampled for point in points
        if isinstance(point.get("x"), (int, float))
    ]
    ys = [point["y"] for _index, _item, points in sampled for point in points]
    if not xs or not ys:
        return (
            f'<div class="widget-plot widget-plot-{_esc(kind)}"><div class="widget-plot-body">'
            '<p class="widget-note">No data to plot</p></div></div>'
        )
    bar_kind = kind in ("bar", "grouped_bar", "stacked_bar", "histogram", "waveform")
    x_min, x_max = min(xs), max(xs)
    explicit_y = block.get("y")
    if isinstance(explicit_y, list) and len(explicit_y) == 2 and all(
        isinstance(value, (int, float)) for value in explicit_y
    ):
        y_min, y_max = explicit_y
    else:
        y_min, y_max = min(ys), max(ys)
        if bar_kind:
            y_min, y_max = min(y_min, 0.0), max(y_max, 0.0)
    if y_min == y_max:
        y_min, y_max = y_min - 1, y_max + 1
    if x_min == x_max:
        x_min, x_max = x_min - 1, x_max + 1
    width, height, pad = 640, 240, 28

    # Map a data value to the chart x coordinate.
    def px(value: float) -> float:
        return pad + (value - x_min) * (width - 2 * pad) / (x_max - x_min)

    # Map a data value to the chart y coordinate.
    def py(value: float) -> float:
        return height - pad - (value - y_min) * (height - 2 * pad) / (y_max - y_min)

    # Draw series marks using the same widget-curve, widget-area, and widget-marker classes.
    marks = [
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{height - 2 * pad}" '
        'class="widget-plot-frame"></rect>'
    ]
    for tick_index in range(1, 4):
        tick_y = pad + (height - 2 * pad) * tick_index / 4
        marks.append(
            f'<line x1="{pad}" y1="{tick_y:.2f}" x2="{width - pad}" y2="{tick_y:.2f}" '
            'class="widget-grid-line"></line>'
        )
    for series_index, item, points in sampled:
        tone = _tone(item, series_index, values)
        coords = [
            (px(float(point["x"])), py(float(point["y"]))) for point in points
            if isinstance(point.get("x"), (int, float))
        ]
        if not coords:
            continue
        if bar_kind:
            bar_width = max(2.0, min(18.0, (width - 2 * pad) / max(1, len(coords) * max(1, len(sampled)))))
            for x_pos, y_pos in coords:
                marks.append(
                    f'<rect x="{x_pos - bar_width / 2:.2f}" y="{min(y_pos, py(0)):.2f}" '
                    f'width="{bar_width:.2f}" height="{abs(py(0) - y_pos):.2f}" '
                    f'rx="1.5" class="widget-marker {tone}"></rect>'
                )
        elif kind == "scatter":
            for x_pos, y_pos in coords:
                marks.append(
                    f'<circle cx="{x_pos:.2f}" cy="{y_pos:.2f}" r="3.5" '
                    f'class="widget-marker {tone}"></circle>'
                )
        elif kind in ("candlestick", "range"):
            for point in points:
                if not isinstance(point.get("x"), (int, float)):
                    continue
                low = point.get("low", point.get("y"))
                high = point.get("high", point.get("y"))
                if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                    x_pos = px(float(point["x"]))
                    marks.append(
                        f'<line x1="{x_pos:.2f}" x2="{x_pos:.2f}" y1="{py(float(high)):.2f}" '
                        f'y2="{py(float(low)):.2f}" class="widget-curve {tone}"></line>'
                    )
        else:
            points_attr = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
            if kind == "area":
                marks.append(
                    f'<polygon points="{coords[0][0]:.2f},{py(0):.2f} {points_attr} '
                    f'{coords[-1][0]:.2f},{py(0):.2f}" class="widget-area {tone}"></polygon>'
                )
            marks.append(f'<polyline points="{points_attr}" class="widget-curve {tone}"></polyline>')

    # Add the shared plot header with the series legend and axis captions.
    header_parts = []
    if block.get("legend") is not False and len(series) > 1:
        legend = "".join(
            f'<span class="widget-legend-label {_tone(item, index, values)}">'
            f'{_esc(item.get("label") or f"Series {index + 1}")}</span>'
            for index, item in enumerate(series)
        )
        header_parts.append(f'<div class="widget-plot-legend">{legend}</div>')
    axes = [
        " ".join(part for part in (str(block.get("x_label") or "").strip(), f'({block.get("x_unit")})' if block.get("x_unit") else "") if part),
        " ".join(part for part in (str(block.get("y_label") or "").strip(), f'({block.get("y_unit")})' if block.get("y_unit") else "") if part),
    ]
    axis_caption = " · ".join(caption for caption in axes if caption)
    if axis_caption:
        header_parts.append(f'<div class="widget-axis-caption">{_esc(axis_caption)}</div>')
    header = f'<div class="widget-plot-header">{"".join(header_parts)}</div>' if header_parts else ""
    axes_lines = (
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" class="widget-axis-line"></line>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" class="widget-axis-line"></line>'
    )
    return (
        f'<div class="widget-plot widget-plot-{_esc(kind)}">{header}<div class="widget-plot-body">'
        f'<div class="widget-plot-stage"><svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(block.get("title") or "Chart")}">'
        f'{"".join(marks)}{axes_lines}</svg></div></div></div>'
    )


# Render one widget block by type and wrap it with its title, note, and source.
def _render_block(block: dict[str, Any], values: dict[str, Any], heading: str = "", first: bool = False) -> str:
    # Dispatch hidden blocks and each normalized component type to its static renderer.
    if not _visible(block, values):
        return ""
    kind = block.get("type")
    if kind == "metrics":
        content = _render_metrics(block, values)
    elif kind in ("bars", "stacked"):
        content = _render_bars(block, values)
    elif kind in ("grid", "media"):
        content = _render_cards(block, values, kind, heading)
    elif kind == "comparison":
        content = _render_comparison(block, values, heading)
    elif kind == "carousel":
        content = _render_carousel(block, values)
    elif kind == "image_comparison":
        content = _render_image_comparison(block)
    elif kind == "table":
        content = _render_table(block, values)
    elif kind == "tabs":
        content = _render_tabs(block, values, heading)
    elif kind == "details":
        content = _render_details(block, values, heading)
    elif kind == "editor":
        content = _render_editor(block)
    elif kind == "diff":
        content = _render_diff(block)
    elif kind == "actions":
        content = _render_actions(block)
    elif kind == "text":
        if "expression" in block:
            content = f'<p class="widget-prose">{_esc(_display(_evaluate(block["expression"], values)))}</p>'
        else:
            content = f'<div class="widget-prose widget-formatted">{_format_text(block.get("text"))}</div>'
    elif kind == "template":
        content = _render_blocks(block.get("blocks") or [], values, heading)
    elif kind == "converter":
        content = _render_converter(block)
    elif kind in ("events", "calendar"):
        content = _render_events(block) if kind == "events" else _render_calendar(block)
    elif kind == "checklist":
        content = _render_checklist(block, values)
    elif kind == "quiz":
        content = _render_quiz(block, values)
    elif kind == "flashcards":
        content = _render_flashcards(block, values)
    elif kind == "scoreboard":
        content = _render_scoreboard(block, values, heading)
    elif kind in ("matrix", "segments"):
        content = _render_cells(block, values)
    elif kind == "sequence":
        content = _render_sequence(block, values)
    elif kind == "flow":
        content = _render_flow(block, values)
    elif kind == "timeline":
        content = _render_timeline(block, values)
    elif kind == "plot":
        content = _render_plot(block, values)
    else:
        content = f'<p class="widget-note">{_esc(block.get("note") or "")}</p>'
    return _block_shell(block, content, first, heading, values)


# Render a list of top-level blocks.
def _render_blocks(blocks: list[dict[str, Any]], values: dict[str, Any], heading: str = "") -> str:
    return "".join(
        _render_block(block, values, heading, index == 0)
        for index, block in enumerate(blocks[:12])
    )


# Build the preview theme variables used inside an isolated custom widget frame.
def _widget_preview_variables() -> str:
    mapping = {
        "bg": "var(--surface-primary)",
        "surface": "var(--surface-secondary)",
        "text": "var(--c-text)",
        "muted": "var(--c-text-muted)",
        "border": "var(--c-border)",
        "accent": "var(--c-primary)",
        "elevated": "var(--surface-tertiary)",
        "link": "var(--c-link)",
        "hover": "var(--surface-hover-strong)",
        "selected": "var(--surface-blue-soft)",
        "success": "var(--c-success)",
        "warning": "var(--c-warning)",
        "danger": "var(--c-danger)",
        "message": "var(--surface-secondary)",
        "system-blue": "var(--c-system-blue)",
        "system-green": "var(--c-system-green)",
        "system-indigo": "var(--c-system-indigo)",
        "system-orange": "var(--c-system-orange)",
        "system-pink": "var(--c-system-pink)",
        "system-purple": "var(--c-system-purple)",
        "system-red": "var(--c-system-red)",
        "system-teal": "var(--c-system-teal)",
        "system-yellow": "var(--c-system-yellow)",
        "system-mint": "var(--c-system-mint)",
    }
    return "".join(f"--preview-{name}:{value};" for name, value in mapping.items())


# Render a custom widget inside an isolated sandboxed frame with its inline document.
def _render_custom_widget(widget: dict[str, Any]) -> str:
    custom = widget.get("custom") or {}
    html_source = str(custom.get("html") or "")
    css = str(custom.get("css") or "").replace("</style", "<\\/style")
    script = str(custom.get("javascript") or "").replace("</script", "<\\/script")
    root_id = f"widget-{widget.get('id') or 'custom'}"
    preview_css = _widget_preview_style().replace("</style", "<\\/style")
    document = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        f"<style>:root{{{_base_root_variables()}{_widget_preview_variables()}color-scheme:dark}}"
        "html,body{height:auto;min-height:0;margin:0;padding:0;overflow:hidden;background:transparent}"
        f"#{root_id}{{display:flow-root;max-width:100%;padding:6px;overflow-wrap:anywhere}}"
        f"{preview_css}{css}</style>"
        f"</head><body><main id=\"{root_id}\">{html_source}</main>"
        + (f"<script>{{\n{script}\n}}</script>" if script else "")
        + "</body></html>"
    )
    height = int(custom.get("height") or 360)
    title = str(widget.get("title") or widget.get("summary") or "Widget")
    srcdoc = html.escape(document, quote=True).replace("\n", "&#10;")
    return (
        f'<iframe class="widget-custom-frame" sandbox="allow-scripts" '
        f'title="{_esc(title)}" style="--widget-preview-inset:6px;height:{height}px" srcdoc="{srcdoc}">'
        f'</iframe>'
    )


# Render one stored widget as a self-contained HTML block for Markdown export.
def render_widget(widget: Any) -> str:
    if not isinstance(widget, dict):
        return ""
    title = str(widget.get("title") or "")
    summary = str(widget.get("summary") or "")

    # Render custom source in a sandboxed frame, or evaluate the structured widget defaults and blocks.
    is_custom = bool(widget.get("custom"))
    if is_custom:
        body = _render_custom_widget(widget)
    else:
        controls = widget.get("controls") or []
        values = {
            control["id"]: control.get("value")
            for control in controls
            if isinstance(control, dict) and control.get("id") and control.get("type") != "presets"
        }
        for computed in widget.get("computed") or []:
            if isinstance(computed, dict) and computed.get("id"):
                values[computed["id"]] = _evaluate(computed.get("expression"), values)
        body = _render_blocks(widget.get("blocks") or [], values, title)
    if not body:
        body = f'<p class="widget-note">{_format_text(summary or title)}</p>'

    # Resolve the presentation style and wrap the rendered blocks with widget metadata.
    style = widget.get("style")
    if style not in ("inline", "surface", "panel"):
        controls = widget.get("controls") or []
        blocks = widget.get("blocks") or []
        style = "surface" if len(controls) > 1 or any(
            isinstance(block, dict) and block.get("type") in ("calculator", "converter", "quiz") for block in blocks
        ) else "inline"
    title_html = f'<h3 class="widget-title">{_esc(title)}</h3>' if title else ""
    aria_parts = list(dict.fromkeys(part for part in (title, summary) if part))
    aria = _esc(" — ".join(aria_parts) or "Widget")
    classes = "chat-widget widget-custom" if is_custom else "chat-widget"
    return (
        '<div class="aslm-widget-export"><div class="msg-widget">'
        f'<section class="{classes}" data-style="{_esc(style)}" aria-label="{aria}">'
        f'{title_html}{body}</section></div></div>'
    )


# Render one widget transcript entry as a self-contained HTML block for Markdown export.
def render_widget_block(entry: Any) -> str:
    return render_widget(widget_payload(entry))
