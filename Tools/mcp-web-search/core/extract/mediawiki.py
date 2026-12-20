# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass
from typing import Any

# selectolax is optional: when it is missing the HTML renderer falls back to plain stripped text.
try:
    from selectolax.parser import HTMLParser  # type: ignore
    _HAS_SELECTOLAX = True
except Exception:  # noqa: BLE001 — the parser has a regex fallback without selectolax
    HTMLParser = None  # type: ignore[assignment]
    _HAS_SELECTOLAX = False


# Markup rules of the wikitext converter.
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TEMPLATESTYLES_RE = re.compile(
    r"<templatestyles\b[^>]*/>|<templatestyles\b[^>]*>.*?</templatestyles>",
    re.IGNORECASE | re.DOTALL,
)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_GALLERY_RE = re.compile(r"<gallery\b[^>]*>.*?</gallery>", re.IGNORECASE | re.DOTALL)
_REF_RE = re.compile(r"<ref\b[^>]*/>|<ref\b[^>]*>.*?</ref>", re.IGNORECASE | re.DOTALL)
_REFERENCES_RE = re.compile(
    r"<references\b[^>]*/>|<references\b[^>]*>.*?</references>",
    re.IGNORECASE | re.DOTALL,
)
_MATH_RE = re.compile(r"<math\b[^>]*>(.*?)</math>", re.IGNORECASE | re.DOTALL)
_NOWIKI_RE = re.compile(r"<nowiki\b[^>]*>(.*?)</nowiki>", re.IGNORECASE | re.DOTALL)
_CODE_TAG_RE = re.compile(r"<code\b[^>]*>(.*?)</code>", re.IGNORECASE | re.DOTALL)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_HEADING_RE = re.compile(r"^\s*(={1,6})\s*(.+?)\s*\1\s*$")
_LIST_RE = re.compile(r"^\s*([*#:;]+)\s*(.*)$")
_RULE_RE = re.compile(r"^-{4,}$")
_SWITCH_RE = re.compile(r"__[A-Z0-9_]+__")
_LINK_RE = re.compile(r"\[\[([^\[\]]*)\]\]")
_EXT_LINK_RE = re.compile(r"\[(https?://[^\s\]]+)(?:\s+([^\]]+))?\]")
_LETTER_RUN_RE = re.compile(r"[^\W\d_]{2,}")
_HEX_COLOR_RE = re.compile(r"#?[0-9a-fA-F]{3,8}")
_PARAM_KEY_RE = re.compile(r"^[\w .-]+$")
_FILE_OPTION_RE = re.compile(
    r"^(?:thumb|thumbnail|frame|framed|border|frameless|left|right|center|none|upright|"
    r"\d+\s*x?\s*px|x\d+px|alt|link|class|lang|page|start|end|thumbtime|upright|"
    r"baseline|middle|sub|super|top|text-top|bottom|text-bottom)\b",
    re.IGNORECASE,
)

# Wikitext namespaces whose links carry files or categories instead of readable article text.
_FILE_NAMESPACES = (
    "file:", "image:", "файл:", "изображение:", "media:",
)
_CATEGORY_NAMESPACES = ("category:", "категория:")

# Template parameters that only name an image file and add noise to the rendered text.
_SKIP_TEMPLATE_KEYS = frozenset({
    "image", "image_size", "imagesize", "image_upright", "img", "logo",
})

# Page title magic words replaced with the document title when known.
_TITLE_MAGIC_WORDS = frozenset({
    "pagename", "fullpagename", "basepagename", "subjectpagename",
})

# Maximum number of infobox facts kept in the rendered markdown table.
_INFOBOX_FACT_LIMIT = 40

# HTML nodes removed before the rendered article is converted to markdown.
_NOISE_SELECTORS = (
    "script", "style", "link", "meta", "audio", "video", ".mw-editsection",
    "sup.reference", ".reference", ".navbox", ".navbox-styles", ".toc", "#toc",
    ".mw-jump-link", ".ambox", ".metadata", ".mw-empty-elt", ".mw-references-wrap",
    ".references", ".printfooter", ".catlinks", ".mw-hidden-catlinks",
)


# Content of a MediaWiki API response: page title, raw markup and its kind (wikitext, html, text).
@dataclass(slots=True)
class MediaWikiContent:
    title: str
    text: str
    kind: str


# Hold extracted fragments behind NUL-delimited tokens so later passes leave their markup intact.
class _Fragments:
    # Create an empty fragment store.
    def __init__(self) -> None:
        self._items: list[str] = []

    # Store one markdown fragment and return the placeholder token that stands for it.
    def add(self, value: str) -> str:
        self._items.append(value)
        return f"\x00{len(self._items) - 1}\x00"

    # Replace tokens in the text with their fragments, expanding nested tokens after their parent.
    def restore(self, text: str) -> str:
        for index in range(len(self._items) - 1, -1, -1):
            token = f"\x00{index}\x00"
            if token in text:
                text = text.replace(token, self._items[index])
        return text


# MediaWiki API payload extraction

# Return the text value held by a string field or a MediaWiki {"*": ...} wrapper.
def _mw_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("content", "*"):
            item = value.get(key)
            if isinstance(item, str):
                return item
    return ""


# Return the wikitext of the first revision that carries content, supporting both API format versions.
def _revision_content(revisions: Any) -> str:
    if not isinstance(revisions, list):
        return ""
    for revision in revisions:
        if not isinstance(revision, dict):
            continue
        slots = revision.get("slots")
        if isinstance(slots, dict):
            content = _mw_value(slots.get("main"))
            if content.strip():
                return content
        content = _mw_value(revision)
        if content.strip():
            return content
    return ""


# Extract the readable page content of a MediaWiki Action API payload, or None for other JSON.
def mediawiki_api_content(payload: Any) -> MediaWikiContent | None:
    if not isinstance(payload, dict):
        return None

    # action=parse returns either the raw wikitext or the rendered article HTML.
    parse_data = payload.get("parse")
    if isinstance(parse_data, dict):
        title = " ".join(str(parse_data.get("title") or "").split())
        wikitext = _mw_value(parse_data.get("wikitext"))
        if wikitext.strip():
            return MediaWikiContent(title=title, text=wikitext, kind="wikitext")
        rendered = _mw_value(parse_data.get("text"))
        if rendered.strip():
            return MediaWikiContent(title=title, text=rendered, kind="html")

    # action=query exposes plain extracts or revision content inside its pages list.
    query_data = payload.get("query")
    if isinstance(query_data, dict):
        pages = query_data.get("pages")
        if isinstance(pages, dict):
            page_items = list(pages.values())
        elif isinstance(pages, list):
            page_items = pages
        else:
            page_items = []
        for page in page_items:
            if not isinstance(page, dict):
                continue
            title = " ".join(str(page.get("title") or "").split())
            extract = page.get("extract")
            if isinstance(extract, str) and extract.strip():
                return MediaWikiContent(title=title, text=extract, kind="text")
            content = _revision_content(page.get("revisions"))
            if content.strip():
                return MediaWikiContent(title=title, text=content, kind="wikitext")
    return None


# Wikitext helpers

# Collapse every whitespace run to a single space and trim the text.
def _collapse_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# Remove HTML tags from a fragment and collapse its whitespace.
def _strip_tags(text: str) -> str:
    return _TAG_RE.sub("", text or "")


# Convert math markup content into an inline LaTeX expression.
def _math_markdown(inner: str) -> str:
    tex = _collapse_space(html_lib.unescape(_strip_tags(inner)))
    return f"${tex}$" if tex else ""


# Convert inline code tag content into a backtick span.
def _code_markdown(inner: str) -> str:
    code = _collapse_space(html_lib.unescape(_strip_tags(inner)))
    if not code:
        return ""
    return f"`{code}`" if "`" not in code else code


# Find the index right after the closing "}}" of the template that starts at start, or -1.
def _find_template_end(text: str, start: int) -> int:
    depth = 0
    index = start
    length = len(text)
    while index < length - 1:
        pair = text[index:index + 2]
        if pair == "{{":
            depth += 1
            index += 2
            continue
        if pair == "}}":
            depth -= 1
            index += 2
            if depth <= 0:
                return index
            continue
        index += 1
    return -1


# Split text on a separator that sits outside nested templates and wiki links.
def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    start = 0
    index = 0
    length = len(text)
    brace = bracket = 0
    while index < length:
        pair = text[index:index + 2]
        if pair == "{{":
            brace += 1
            index += 2
            continue
        if pair == "}}":
            brace = max(0, brace - 1)
            index += 2
            continue
        if pair == "[[":
            bracket += 1
            index += 2
            continue
        if pair == "]]":
            bracket = max(0, bracket - 1)
            index += 2
            continue
        if text[index] == separator and brace == 0 and bracket == 0:
            parts.append(text[start:index])
            start = index + 1
        index += 1
    parts.append(text[start:])
    return parts


# Split one template argument into a named parameter when it starts with a top-level "key =".
def _split_assignment(argument: str) -> tuple[str, str] | None:
    index = 0
    length = len(argument)
    brace = bracket = 0
    while index < length:
        pair = argument[index:index + 2]
        if pair == "{{":
            brace += 1
            index += 2
            continue
        if pair == "}}":
            brace = max(0, brace - 1)
            index += 2
            continue
        if pair == "[[":
            bracket += 1
            index += 2
            continue
        if pair == "]]":
            bracket = max(0, bracket - 1)
            index += 2
            continue
        if argument[index] == "=" and brace == 0 and bracket == 0:
            key = argument[:index].strip()
            if key and _PARAM_KEY_RE.fullmatch(key) and any(ch.isalpha() for ch in key):
                return key, argument[index + 1:]
            return None
        index += 1
    return None


# Return whether a positional template argument carries readable words rather than a color or number.
def _meaningful_argument(argument: str) -> bool:
    text = _collapse_space(argument)
    if not text or _HEX_COLOR_RE.fullmatch(text):
        return False
    return bool(_LETTER_RUN_RE.search(text))


# Render one template call (the text inside "{{" and "}}") as readable markdown.
def _render_template(inner: str, *, block: bool, title: str, depth: int) -> str:
    if depth > 6:
        return ""
    parts = _split_top_level(inner, "|")
    name = _collapse_space(parts[0]).lstrip(":")
    if not name:
        return ""
    if name == "!":
        return "|"
    if name == "=":
        return "="
    if name.startswith("#") or name.startswith("{"):
        return ""
    if name.casefold() in _TITLE_MAGIC_WORDS:
        return title
    arguments = parts[1:]
    if not arguments:
        return ""

    # Separate named parameters from positional arguments, preserving their order.
    named: list[tuple[str, str]] = []
    positional: list[str] = []
    for argument in arguments:
        pair = _split_assignment(argument)
        if pair is None:
            positional.append(argument)
        else:
            named.append(pair)

    # Infobox-like templates render as a key/value list; inline uses become compact "key: value" text.
    if named:
        rows: list[tuple[str, str]] = []
        for key, value in named:
            clean_key = _collapse_space(key)
            if not clean_key or clean_key.casefold() in _SKIP_TEMPLATE_KEYS:
                continue
            clean_value = _inline_markdown(value, title, depth + 1)
            if not clean_value:
                continue
            rows.append((clean_key, clean_value))
        if not rows:
            return ""
        if block:
            lines = [f"**{name}**"]
            lines.extend(f"- {key}: {value}" for key, value in rows)
            return "\n".join(lines)
        return "; ".join(f"{key}: {value}" for key, value in rows)

    cleaned = [_inline_markdown(value, title, depth + 1) for value in positional]
    meaningful = [value for value in cleaned if _meaningful_argument(value)]
    if not meaningful:
        return ""
    if name.casefold() in {"color", "colour"}:
        return meaningful[-1]
    return " ".join(meaningful)


# Replace inline template calls in the text with their rendered text.
def _replace_inline_templates(text: str, title: str, depth: int) -> str:
    if "{{" not in text:
        return text
    parts: list[str] = []
    position = 0
    while True:
        start = text.find("{{", position)
        if start == -1:
            parts.append(text[position:])
            break
        end = _find_template_end(text, start)
        if end == -1:
            parts.append(text[position:start + 2])
            position = start + 2
            continue
        parts.append(text[position:start])
        rendered = _render_template(text[start + 2:end - 2], block=False, title=title, depth=depth)
        parts.append(rendered)
        position = end
    return "".join(parts)


# Render one wiki link target into readable text, keeping image descriptions and dropping categories.
def _render_link(inner: str, title: str, depth: int) -> str:
    parts = inner.split("|")
    target = parts[0].strip()
    if target.startswith(":"):
        target = target[1:].strip()
    lowered = target.casefold()

    # File links keep their alt text or caption when one is present.
    if lowered.startswith(_FILE_NAMESPACES):
        alt = ""
        caption = ""
        for part in parts[1:]:
            option = part.strip()
            option_lower = option.casefold()
            if option_lower.startswith("alt="):
                alt = option[4:]
            elif option and not _FILE_OPTION_RE.match(option_lower):
                caption = option
        label = alt or caption
        return _inline_markdown(label, title, depth + 1) if label else ""

    # Category links only organize the page and carry no readable prose.
    if lowered.startswith(_CATEGORY_NAMESPACES):
        return ""

    if len(parts) > 1 and parts[1].strip():
        return _inline_markdown(parts[1].strip(), title, depth + 1)
    return target.replace("_", " ")


# Replace wiki links in a line with their labels and external links with markdown links.
def _replace_links(text: str, title: str, depth: int) -> str:
    if "[[" in text:
        text = _LINK_RE.sub(lambda match: _render_link(match.group(1), title, depth), text)
        text = _LINK_RE.sub(lambda match: _render_link(match.group(1), title, depth), text)

    # External links become markdown links when they carry a label, otherwise bare URLs.
    def external(match: re.Match[str]) -> str:
        url = match.group(1)
        label = (match.group(2) or "").strip()
        if not label:
            return url
        return f"[{_inline_markdown(label, title, depth + 1)}]({url})"

    return _EXT_LINK_RE.sub(external, text)


# Convert wiki inline markup (templates, links, quotes, switches) inside one text fragment.
def _inline_markdown(text: str, title: str = "", depth: int = 0) -> str:
    if depth > 8:
        return _collapse_space(text)
    value = text
    for _ in range(5):
        previous = value
        value = _replace_inline_templates(value, title, depth)
        value = _replace_links(value, title, depth)
        if value == previous:
            break
    value = _SWITCH_RE.sub("", value)
    value = value.replace("'''", "**").replace("''", "*")
    value = value.replace("{{{", "").replace("}}}", "").replace("{{", "").replace("}}", "")
    return _collapse_space(value)


# Replace standalone template blocks on their own lines with rendered key/value fragments.
def _replace_block_templates(text: str, title: str, fragments: _Fragments) -> str:
    parts: list[str] = []
    position = 0
    length = len(text)
    while True:
        start = text.find("{{", position)
        if start == -1:
            parts.append(text[position:])
            break
        line_start = text.rfind("\n", 0, start) + 1
        if text[line_start:start].strip():
            parts.append(text[position:start + 2])
            position = start + 2
            continue
        end = _find_template_end(text, start)
        if end == -1:
            parts.append(text[position:start + 2])
            position = start + 2
            continue
        line_end = text.find("\n", end)
        if line_end == -1:
            line_end = length
        if text[end:line_end].strip():
            parts.append(text[position:start + 2])
            position = start + 2
            continue

        rendered = _render_template(text[start + 2:end - 2], block=True, title=title, depth=0)
        parts.append(text[position:line_start])
        parts.append(fragments.add(f"\n{rendered}\n") if rendered else "")
        position = line_end
    return "".join(parts)


# Table conversion

# Split one table line into raw cells at separators outside links and templates.
def _split_table_cells(text: str, separators: frozenset[str]) -> list[str]:
    cells: list[str] = []
    start = 0
    index = 0
    length = len(text)
    brace = bracket = 0
    while index < length:
        pair = text[index:index + 2]
        if pair == "{{":
            brace += 1
            index += 2
            continue
        if pair == "}}":
            brace = max(0, brace - 1)
            index += 2
            continue
        if pair == "[[":
            bracket += 1
            index += 2
            continue
        if pair == "]]":
            bracket = max(0, bracket - 1)
            index += 2
            continue
        if brace == 0 and bracket == 0 and pair in separators:
            cells.append(text[start:index])
            start = index + 2
            index += 2
            continue
        index += 1
    cells.append(text[start:])
    return cells


# Return whether the left side of a cell pipe looks like a cell attribute block.
def _looks_like_attributes(text: str) -> bool:
    if not text or len(text) > 200 or "[" in text or "{" in text:
        return False
    return bool(re.match(
        r"^(?:[a-zA-Z-]+\s*=|style\b|class\b|colspan\b|rowspan\b|align\b|valign\b|"
        r"scope\b|width\b|height\b|bgcolor\b|data-)",
        text,
        re.IGNORECASE,
    ))


# Strip a leading attribute block ("style=..." | value) from one table cell.
def _strip_cell_attributes(cell: str) -> str:
    text = cell.strip()
    if not text:
        return ""
    index = 0
    length = len(text)
    brace = bracket = 0
    while index < length:
        pair = text[index:index + 2]
        if pair == "{{":
            brace += 1
            index += 2
            continue
        if pair == "}}":
            brace = max(0, brace - 1)
            index += 2
            continue
        if pair == "[[":
            bracket += 1
            index += 2
            continue
        if pair == "]]":
            bracket = max(0, bracket - 1)
            index += 2
            continue
        if text[index] == "|" and brace == 0 and bracket == 0:
            left = text[:index].strip()
            if left and _looks_like_attributes(left):
                return text[index + 1:].strip()
            break
        index += 1
    return text


# Parse a raw wikitext table block (lines between "{|" and "|}") into rows of header/data cells.
def _parse_wikitext_table(lines: list[str]) -> tuple[list[tuple[bool, list[str]]], str]:
    rows: list[tuple[bool, list[str]]] = []
    caption = ""
    current: list[str] | None = None
    current_header = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("|+"):
            caption = line[2:].strip()
            continue
        if line.startswith("|-"):
            current = None
            current_header = False
            continue
        if line.startswith("!"):
            if current is None:
                current = []
                current_header = True
                rows.append((current_header, current))
            current_header = True
            if rows:
                rows[-1] = (True, current)
            for part in _split_table_cells(line[1:], frozenset({"||", "!!"})):
                cell = _strip_cell_attributes(part)
                current.append(cell)
            continue
        if line.startswith("|"):
            if current is None:
                current = []
                current_header = False
                rows.append((current_header, current))
            for part in _split_table_cells(line[1:], frozenset({"||"})):
                current.append(_strip_cell_attributes(part))
            continue
        if current:
            current[-1] = f"{current[-1]} {line}".strip()

    # Drop rows without any non-empty cell and return the caption alongside them.
    return [(is_header, cells) for is_header, cells in rows if any(cell.strip() for cell in cells)], caption


# Render one parsed wikitext table as a GitHub-flavoured markdown table.
def _render_wikitext_table(
    rows: list[tuple[bool, list[str]]],
    caption: str,
    title: str,
    fragments: _Fragments,
) -> str:
    width = max((len(cells) for _header, cells in rows), default=0)
    if width == 0:
        return ""

    # Clean every cell to a single-line markdown string without bare pipes.
    def clean(raw: str) -> str:
        value = fragments.restore(_inline_markdown(raw, title))
        value = html_lib.unescape(_collapse_space(value))
        return value.replace("|", "¦")

    cleaned_rows = [(is_header, [clean(cell) for cell in cells]) for is_header, cells in rows]
    header_index = next(
        (index for index, (is_header, cells) in enumerate(cleaned_rows) if is_header),
        None,
    )
    if header_index is not None:
        header = cleaned_rows[header_index][1]
        body = [cells for index, (_is_header, cells) in enumerate(cleaned_rows) if index != header_index]
    else:
        header = []
        body = [cells for _is_header, cells in cleaned_rows]
    width = max(width, len(header))
    header = header + [""] * (width - len(header))

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for cells in body:
        padded = cells + [""] * (width - len(cells))
        lines.append("| " + " | ".join(padded) + " |")
    table = "\n".join(lines)
    clean_caption = clean(caption) if caption.strip() else ""
    if clean_caption:
        return f"*{clean_caption}*\n\n{table}"
    return table


# Replace every wikitext table in the text with a markdown table fragment placeholder.
def _convert_tables(text: str, title: str, fragments: _Fragments) -> str:
    if "{|" not in text:
        return text
    output: list[str] = []
    lines = text.split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.lstrip().startswith("{|"):
            output.append(line)
            index += 1
            continue
        depth = 1
        closed = False
        body: list[str] = []
        index += 1
        while index < len(lines) and depth > 0:
            current = lines[index]
            stripped = current.lstrip()
            if stripped.startswith("{|"):
                depth += 1
            elif stripped.startswith("|}"):
                depth -= 1
                if depth == 0:
                    closed = True
                    index += 1
                    break
            body.append(current)
            index += 1
        rows, caption = _parse_wikitext_table(body)
        table = _render_wikitext_table(rows, caption, title, fragments) if closed else ""
        if table:
            output.append(fragments.add(f"\n{table}\n"))
        else:
            output.extend([line, *body])
    return "\n".join(output)


# Convert MediaWiki wikitext to readable markdown without site-specific rules.
def wikitext_to_markdown(text: str, *, title: str = "") -> str:
    if not text:
        return ""
    fragments = _Fragments()
    source = text.replace("\r\n", "\n").replace("\r", "\n")

    # Drop non-content markup and protect math, nowiki and inline code spans.
    source = _COMMENT_RE.sub("", source)
    source = _TEMPLATESTYLES_RE.sub("", source)
    source = _SCRIPT_STYLE_RE.sub("", source)
    source = _GALLERY_RE.sub("", source)
    source = _REF_RE.sub("", source)
    source = _REFERENCES_RE.sub("", source)
    source = _MATH_RE.sub(lambda match: fragments.add(_math_markdown(match.group(1))), source)
    source = _NOWIKI_RE.sub(
        lambda match: fragments.add(html_lib.unescape(_strip_tags(match.group(1)))),
        source,
    )
    source = _CODE_TAG_RE.sub(lambda match: fragments.add(_code_markdown(match.group(1))), source)
    source = _BR_RE.sub("\n", source)
    source = _TAG_RE.sub("", source)

    # Convert tables and standalone templates before the line-level pass.
    source = _convert_tables(source, title, fragments)
    source = _replace_block_templates(source, title, fragments)

    lines: list[str] = []
    for raw_line in source.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            lines.append("")
            continue
        heading = _HEADING_RE.match(raw_line)
        if heading:
            heading_text = _inline_markdown(heading.group(2), title)
            if heading_text:
                lines.append(f"{'#' * min(6, len(heading.group(1)))} {heading_text}")
            continue
        if _RULE_RE.match(stripped):
            lines.append("---")
            continue
        list_match = _LIST_RE.match(raw_line)
        if list_match:
            prefix, body = list_match.groups()
            level = max(0, len(prefix) - 1)
            marker = "1. " if prefix[0] == "#" else ("  " if prefix[0] == ":" else "- ")
            lines.append("  " * level + marker + _inline_markdown(body, title))
            continue
        lines.append(_inline_markdown(raw_line, title))

    result = fragments.restore("\n".join(lines))
    result = html_lib.unescape(result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = "\n".join(line.rstrip() for line in result.split("\n"))
    return result.strip()


# Rendered MediaWiki HTML conversion

# Return direct child nodes of an element in document order.
def _children(node: Any):
    child = node.child
    while child is not None:
        yield child
        child = child.next


# Return the nearest ancestor table node of a row, or None.
def _nearest_table(node: Any) -> Any | None:
    parent = node.parent
    while parent is not None:
        if (parent.tag or "").lower() == "table":
            return parent
        parent = parent.parent
    return None


# Strip the TeX display-style wrapper MediaWiki adds to math alt text.
def _math_alt_text(alt: str) -> str:
    text = alt.strip()
    if text.startswith("{\\displaystyle") and text.endswith("}"):
        text = text[len("{\\displaystyle"):-1].strip()
    return _collapse_space(text)


# Return whether a link target points at the same host as the page URL.
def _same_host(href: str, base_url: str) -> bool:
    from urllib.parse import urlparse

    if not base_url:
        return False
    try:
        left = urlparse(href).netloc.lower().removeprefix("www.")
        right = urlparse(base_url).netloc.lower().removeprefix("www.")
    except ValueError:
        return False
    return bool(left and right and left == right)


# Render one DOM child node as inline markdown, preserving emphasis, code, math, links and alt text.
def _render_child(child: Any, base_url: str = "") -> str:
    tag = (child.tag or "").lower()
    if tag == "-text":
        return child.text() or ""
    if tag in ("script", "style"):
        return ""
    if tag == "math":
        alt = (child.attributes or {}).get("alttext") or child.text() or ""
        tex = _math_alt_text(str(alt))
        return f"${tex}$" if tex else ""
    if tag == "br":
        return " "
    if tag == "img":
        alt = str((child.attributes or {}).get("alt") or "").strip()
        if alt.startswith("{\\displaystyle"):
            tex = _math_alt_text(alt)
            return f"${tex}$" if tex else ""
        if alt and not alt.lower().startswith("file:"):
            return alt
        return ""
    if tag in ("b", "strong"):
        inner = _render_inline(child, base_url).strip()
        return f"**{inner}**" if inner else ""
    if tag in ("i", "em", "cite"):
        inner = _render_inline(child, base_url).strip()
        return f"*{inner}*" if inner else ""
    if tag in ("code", "tt", "kbd", "samp"):
        inner = _collapse_space(child.text() or "")
        if not inner:
            return ""
        return f"`{inner}`" if "`" not in inner else inner
    if tag == "a":
        inner = _render_inline(child, base_url).strip()
        href = str((child.attributes or {}).get("href") or "").strip()
        if href.startswith(("http://", "https://")) and inner and inner != href and not _same_host(href, base_url):
            return f"[{inner}]({href})"
        if inner:
            return inner
        if href.startswith(("http://", "https://")):
            return href
        return ""
    if tag == "span":
        style = str((child.attributes or {}).get("style") or "").replace(" ", "").lower()
        return "" if "display:none" in style else _render_inline(child, base_url)
    if tag in ("p", "div", "li", "dd", "dt", "tr", "figure", "figcaption"):
        inner = _render_inline(child, base_url).strip()
        return f" {inner} " if inner else ""
    return _render_inline(child, base_url)


# Render inline DOM content as markdown, preserving emphasis, code, math, links and image alt text.
def _render_inline(node: Any, base_url: str = "") -> str:
    return "".join(_render_child(child, base_url) for child in _children(node))


# Return plain text of a DOM node with math alt text preserved and without markdown formatting.
def _plain_text(node: Any) -> str:
    parts: list[str] = []
    for child in _children(node):
        tag = (child.tag or "").lower()
        if tag == "-text":
            parts.append(child.text() or "")
        elif tag in ("script", "style"):
            continue
        elif tag == "img":
            alt = str((child.attributes or {}).get("alt") or "").strip()
            if alt.startswith("{\\displaystyle"):
                tex = _math_alt_text(alt)
                if tex:
                    parts.append(f"${tex}$")
        elif tag == "math":
            alt = str((child.attributes or {}).get("alttext") or child.text() or "")
            tex = _math_alt_text(alt)
            if tex:
                parts.append(f"${tex}$")
        elif tag == "br":
            parts.append(" ")
        elif tag == "span":
            style = str((child.attributes or {}).get("style") or "").replace(" ", "").lower()
            if "display:none" not in style:
                parts.append(_plain_text(child))
        else:
            parts.append(_plain_text(child))
    return _collapse_space("".join(parts))


# Render a list element as markdown bullet or numbered lines, recursing into nested lists.
def _render_list(list_node: Any, *, ordered: bool, base_url: str, depth: int = 0) -> list[str]:
    lines: list[str] = []
    number = 0
    for child in _children(list_node):
        if (child.tag or "").lower() != "li":
            continue
        number += 1
        marker = f"{number}. " if ordered else "- "
        inline_parts: list[str] = []
        nested: list[str] = []
        for inner in _children(child):
            inner_tag = (inner.tag or "").lower()
            if inner_tag in ("ul", "ol"):
                nested.extend(_render_list(
                    inner, ordered=(inner_tag == "ol"), base_url=base_url, depth=depth + 1,
                ))
            elif inner_tag == "-text":
                inline_parts.append(inner.text() or "")
            else:
                inline_parts.append(_render_child(inner, base_url))
        text = _collapse_space("".join(inline_parts))
        if text or not nested:
            lines.append("  " * depth + marker + text)
        lines.extend(nested)
    return lines


# Return the colspan of a table cell clamped to a safe range.
def _colspan(cell: Any) -> int:
    try:
        value = int(str((cell.attributes or {}).get("colspan") or "1"))
    except (TypeError, ValueError):
        value = 1
    return max(1, min(20, value))


# Render one HTML table cell as single-line markdown with pipes replaced outside the table grid.
def _cell_markdown(cell: Any, base_url: str) -> str:
    blocks = _render_blocks(cell, base_url)
    text = _collapse_space(" ".join(blocks))
    return text.replace("|", "¦")


# Render an HTML table element as a GitHub-flavoured markdown table with a caption when present.
def _render_html_table(table: Any, base_url: str) -> str:
    rows: list[tuple[bool, list[str], list[bool]]] = []
    for tr in table.css("tr"):
        if _nearest_table(tr) != table:
            continue
        cells = [cell for cell in tr.css("th, td") if cell.parent == tr]
        if not cells:
            continue
        row_cells: list[str] = []
        header_flags: list[bool] = []
        for cell in cells:
            tag = (cell.tag or "").lower()
            text = _cell_markdown(cell, base_url)
            span = _colspan(cell)
            row_cells.append(text)
            header_flags.append(tag == "th")
            for _ in range(span - 1):
                row_cells.append("")
                header_flags.append(tag == "th")
        if not any(row_cells):
            continue
        rows.append((bool(header_flags) and all(header_flags), row_cells, header_flags))
    if not rows:
        return ""

    width = max(len(cells) for _is_header, cells, _flags in rows)
    header_index = next((index for index, (is_header, _cells, _flags) in enumerate(rows) if is_header), None)
    if header_index is not None:
        header = rows[header_index][1]
        body = [cells for index, (_is_header, cells, _flags) in enumerate(rows) if index != header_index]
    else:
        header = []
        body = [cells for _is_header, cells, _flags in rows]
    header = header + [""] * (width - len(header))

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for cells in body:
        padded = cells + [""] * (width - len(cells))
        lines.append("| " + " | ".join(padded) + " |")
    table_text = "\n".join(lines)

    caption_node = table.css_first("caption")
    caption = _collapse_space(_render_inline(caption_node, base_url)) if caption_node is not None else ""
    return f"*{caption}*\n\n{table_text}" if caption else table_text


# Render a figure element from its caption or image alt text.
def _render_figure(figure: Any, base_url: str) -> str:
    caption_node = figure.css_first("figcaption")
    if caption_node is not None:
        caption = _collapse_space(_render_inline(caption_node, base_url))
        if caption:
            return f"*{caption}*"
    for image in figure.css("img"):
        alt = str((image.attributes or {}).get("alt") or "").strip()
        if alt:
            return alt
    return ""


# Render a preformatted code element as a fenced code block.
def _render_code_block(pre: Any) -> str:
    code = (pre.text() or "").strip("\n")
    if not code:
        return ""
    language = ""
    classes = str((pre.attributes or {}).get("class") or "").split()
    for name in classes:
        if name.startswith(("language-", "lang-")):
            language = name.split("-", 1)[1]
            break
    fence = "````" if "```" in code else "```"
    return f"{fence}{language}\n{code}\n{fence}"


# Render block-level DOM content of an element into a list of markdown blocks.
def _render_blocks(node: Any, base_url: str = "") -> list[str]:
    blocks: list[str] = []
    for child in _children(node):
        tag = (child.tag or "").lower()
        if tag == "-text":
            text = _collapse_space(child.text() or "")
            if text:
                blocks.append(text)
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            text = _collapse_space(_render_inline(child, base_url))
            if text:
                blocks.append(f"{'#' * int(tag[1])} {text}")
        elif tag == "p":
            text = _collapse_space(_render_inline(child, base_url))
            if text:
                blocks.append(text)
        elif tag in ("ul", "ol"):
            lines = _render_list(child, ordered=(tag == "ol"), base_url=base_url)
            if lines:
                blocks.append("\n".join(lines))
        elif tag == "dl":
            lines = []
            for item in _children(child):
                item_tag = (item.tag or "").lower()
                text = _collapse_space(_render_inline(item, base_url))
                if not text:
                    continue
                if item_tag == "dt":
                    lines.append(f"- **{text}**")
                else:
                    lines.append(f"  {text}")
            if lines:
                blocks.append("\n".join(lines))
        elif tag == "pre":
            code = _render_code_block(child)
            if code:
                blocks.append(code)
        elif tag == "table":
            table = _render_html_table(child, base_url)
            if table:
                blocks.append(table)
        elif tag == "blockquote":
            inner = _render_blocks(child, base_url)
            if inner:
                joined = "\n\n".join(inner)
                blocks.append("\n".join("> " + line if line else ">" for line in joined.split("\n")))
        elif tag == "figure":
            text = _render_figure(child, base_url)
            if text:
                blocks.append(text)
        elif tag == "hr":
            blocks.append("---")
        elif tag in ("nav", "footer", "script", "style", "noscript"):
            continue
        elif tag in ("div", "section", "article", "main", "center", "body", "header", "aside"):
            blocks.extend(_render_blocks(child, base_url))
        else:
            text = _collapse_space(_render_child(child, base_url))
            if text:
                blocks.append(text)
    return [block for block in blocks if block.strip()]


# Extract facts from MediaWiki infoboxes (portable infoboxes and infobox tables) as markdown blocks.
def _extract_infoboxes(tree: Any, base_url: str) -> list[str]:
    candidates = [
        node for node in tree.css("aside, table")
        if "infobox" in str((node.attributes or {}).get("class") or "").casefold()
    ]
    infobox_nodes: list[Any] = []
    for node in candidates:
        parent = node.parent
        nested = False
        while parent is not None:
            if any(parent == other for other in candidates):
                nested = True
                break
            parent = parent.parent
        if not nested:
            infobox_nodes.append(node)

    blocks: list[str] = []
    for node in infobox_nodes:
        facts: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        caption = ""

        # Add one distinct key/value fact within the per-infobox limit.
        def add(label: str, value: str) -> None:
            clean_label = _collapse_space(label).strip(" :;")
            clean_value = _collapse_space(value).strip()
            if not clean_label or not clean_value:
                return
            if clean_label.casefold() in _SKIP_TEMPLATE_KEYS:
                return
            marker = (clean_label.casefold(), clean_value)
            if marker not in seen and len(facts) < _INFOBOX_FACT_LIMIT:
                seen.add(marker)
                facts.append((clean_label, clean_value))

        tag = (node.tag or "").lower()
        if tag == "aside":
            for item in node.css(".pi-data"):
                label_node = item.css_first(".pi-data-label")
                value_node = item.css_first(".pi-data-value")
                if label_node is not None and value_node is not None:
                    add(_plain_text(label_node), _plain_text(value_node))
        else:
            caption_node = node.css_first("caption")
            if caption_node is not None:
                caption = _collapse_space(_plain_text(caption_node))
            for tr in node.css("tr"):
                if _nearest_table(tr) != node:
                    continue
                cells = [cell for cell in tr.css("th, td") if cell.parent == tr]
                if len(cells) < 2:
                    continue
                add(_plain_text(cells[0]), " ".join(_plain_text(cell) for cell in cells[1:]))

        node.decompose()
        if not facts:
            if caption:
                blocks.append(f"**{caption}**")
            continue
        lines: list[str] = []
        if caption:
            lines.extend([f"**{caption}**", ""])
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        for label, value in facts:
            lines.append(f"| {label.replace('|', '¦')} | {value.replace('|', '¦')} |")
        blocks.append("\n".join(lines))
    return blocks


# Convert MediaWiki rendered article HTML (mw-parser-output or a fragment) to markdown.
def mediawiki_html_to_markdown(html_text: str, *, title: str = "", base_url: str = "") -> str:
    if not html_text or not html_text.strip():
        return ""
    if not _HAS_SELECTOLAX:
        return _collapse_space(html_lib.unescape(_strip_tags(html_text)))

    tree = HTMLParser(html_text)
    for selector in _NOISE_SELECTORS:
        for node in tree.css(selector):
            node.decompose()

    blocks = _extract_infoboxes(tree, base_url)
    root = (
        tree.css_first(".mw-parser-output")
        or tree.css_first("#mw-content-text")
        or tree.css_first("article")
        or tree.body
        or tree.root
    )
    if root is not None:
        blocks.extend(_render_blocks(root, base_url))

    content = "\n\n".join(block for block in blocks if block.strip())
    content = re.sub(r"\n{3,}", "\n\n", content)
    return content.strip()
