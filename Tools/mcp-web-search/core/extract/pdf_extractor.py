# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse


# Largest PDF download that is processed, and the cap on the extracted markdown length.
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_TEXT_CHARS = 80_000

# Three or more consecutive newlines, collapsed to a single blank line in the final document.
_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Tokens of a raw PDF file; several of them in decoded text mean it is a PDF dump, not prose.
_PDF_DUMP_MARKERS = (
    "%PDF-",
    "endobj",
    "/FlateDecode",
    "xref",
    "startxref",
)


# Return True when the URL path or query indicates a PDF resource (.pdf suffix, an arXiv /pdf/
# path, or format=pdf in the query).
def looks_like_pdf_url(url: str) -> bool:
    parsed = urlparse(url)
    path = parsed.path.lower()
    if path.endswith(".pdf"):
        return True
    if parsed.netloc.lower().endswith("arxiv.org") and path.startswith("/pdf/"):
        return True
    if "format=pdf" in parsed.query.lower():
        return True
    return False


# Return True when the raw bytes start (after leading whitespace) with the PDF magic header.
def looks_like_pdf_bytes(data: bytes) -> bool:
    return data.lstrip().startswith(b"%PDF-")


# Return True when decoded text looks like a PDF object stream, not article body: it starts with
# the PDF header or its first 12000 characters hold at least three of the PDF dump markers.
def looks_like_pdf_text_dump(text: str) -> bool:
    if not text:
        return False
    head = text.lstrip()[:12000]
    if head.startswith("%PDF-"):
        return True
    marker_count = sum(1 for marker in _PDF_DUMP_MARKERS if marker in head)
    return marker_count >= 3


# Return True when text is likely arbitrary binary decoded as UTF-8: a PDF dump, or a sample of
# the first 12000 characters with more than 0.5% control characters or 1% replacement characters.
def looks_like_decoded_binary(text: str) -> bool:
    if looks_like_pdf_text_dump(text):
        return True
    sample = text[:12000]
    if not sample:
        return False
    printable_controls = {"\t", "\n", "\r"}
    control_count = sum(1 for ch in sample if ord(ch) < 32 and ch not in printable_controls)
    replacement_count = sample.count("\ufffd")
    length = max(1, len(sample))
    return control_count / length > 0.005 or replacement_count / length > 0.01


# Write PDF bytes to a temp file, extract markdown, then delete the temp file. Return "" for empty,
# oversized or non-PDF data.
def pdf_bytes_to_markdown(
    *,
    url: str,
    data: bytes,
    title: str = "",
    max_chars: int = MAX_PDF_TEXT_CHARS,
) -> str:
    if not data:
        return ""
    if len(data) > MAX_PDF_BYTES:
        return ""
    if not looks_like_pdf_bytes(data):
        return ""

    # The extractor needs a real file path, so spool the bytes to disk and always remove the file.
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as handle:
            handle.write(data)
            tmp_path = Path(handle.name)
        return pdf_file_to_markdown(url=url, path=tmp_path, title=title, max_chars=max_chars)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                # Failing to delete a temp file must not mask the extraction result.
                pass


# Escape and flatten a table cell for a GitHub-flavoured markdown table.
def _table_cell(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).replace("|", "\\|").strip()


# Convert pdfplumber table rows into a GFM markdown table block, or return an empty string.
def _table_to_markdown(rows: list[list[object]] | None) -> str:
    cleaned: list[list[str]] = []
    for row in rows or []:
        cells = [_table_cell(cell) for cell in (row or [])]
        if any(cells):
            cleaned.append(cells)
    if len(cleaned) < 2:
        return ""

    width = max(len(row) for row in cleaned)
    if width == 0:
        return ""
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    lines = [
        "| " + " | ".join(cleaned[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in cleaned[1:])
    return "\n".join(lines)


# Return True when a pdfplumber layout object is not a character inside one of the table boxes.
def _keep_outside_table_boxes(
    obj: dict,
    table_boxes: list[tuple[float, float, float, float]],
) -> bool:
    if obj.get("object_type") != "char":
        return True
    try:
        center_x = (float(obj.get("x0", 0)) + float(obj.get("x1", 0))) / 2
        center_y = (float(obj.get("top", 0)) + float(obj.get("bottom", 0))) / 2
    except (TypeError, ValueError):
        # An object without numeric bounds cannot belong to a table box.
        return True
    return not any(
        x0 <= center_x <= x1 and top <= center_y <= bottom
        for x0, top, x1, bottom in table_boxes
    )


# Truncate markdown at the last full line before max_chars and append a truncation marker.
def _truncate_markdown(body: str, max_chars: int) -> str:
    if len(body) <= max_chars:
        return body
    return body[:max_chars].rsplit("\n", 1)[0].rstrip() + "\n\n[...truncated]"


# Extract bounded markdown with pdfplumber page text, markdown tables and page headers.
def _extract_with_pdfplumber(path: Path, *, max_chars: int) -> str:
    import pdfplumber

    parts: list[str] = []
    with pdfplumber.open(str(path)) as document:
        for index, page in enumerate(document.pages, start=1):
            table_blocks: list[str] = []
            table_boxes: list[tuple[float, float, float, float]] = []
            try:
                tables = page.find_tables() or []
            except Exception:
                # Table detection is optional; keep the page text when it fails.
                tables = []
            for table in tables:
                try:
                    rows = table.extract() or []
                except Exception:
                    # A malformed table is skipped without dropping the rest of the page.
                    continue
                table_markdown = _table_to_markdown(rows)
                if not table_markdown:
                    continue
                table_blocks.append(table_markdown)
                table_boxes.append(tuple(float(value) for value in table.bbox))

            if table_boxes:
                text_page = page.filter(lambda obj: _keep_outside_table_boxes(obj, table_boxes))
                page_text = (text_page.extract_text() or "").strip()
            else:
                page_text = (page.extract_text() or "").strip()

            blocks = [page_text] if page_text else []
            blocks.extend(table_blocks)
            if not blocks:
                continue
            parts.append(f"## Page {index}\n\n" + "\n\n".join(blocks))
            if sum(len(part) for part in parts) >= max_chars:
                break

    return _truncate_markdown("\n\n".join(parts).strip(), max_chars)


# Extract bounded plain text per page with pypdfium2 as the fallback extractor.
def _extract_with_pdfium(path: Path, *, max_chars: int) -> str:
    import pypdfium2 as pdfium

    parts: list[str] = []
    document = pdfium.PdfDocument(str(path))
    try:
        for index in range(len(document)):
            page = document[index]
            try:
                textpage = page.get_textpage()
                try:
                    page_text = textpage.get_text_bounded() or ""
                    page_text = page_text.replace("\r\n", "\n").replace("\r", "\n").strip()
                finally:
                    textpage.close()
            finally:
                page.close()
            if not page_text:
                continue
            parts.append(f"## Page {index + 1}\n\n{page_text}")
            if sum(len(part) for part in parts) >= max_chars:
                break
    finally:
        document.close()
    return _truncate_markdown("\n\n".join(parts).strip(), max_chars)


# Extract a local PDF file into a bounded markdown document: a small header (site, URL, source
# type) followed by the body. Return "" when no text could be extracted.
def pdf_file_to_markdown(
    *,
    url: str,
    path: Path,
    title: str = "",
    max_chars: int = MAX_PDF_TEXT_CHARS,
) -> str:
    body = ""
    try:
        body = _extract_with_pdfplumber(path, max_chars=max_chars)
    except Exception:
        # pdfplumber is unavailable or the PDF is unreadable; try the pypdfium2 fallback.
        body = ""
    if not body:
        try:
            body = _extract_with_pdfium(path, max_chars=max_chars)
        except Exception:
            # Both extractors failed; return no text so the caller reports an extraction error.
            body = ""
    if not body:
        return ""

    # Assemble the document with a source header and collapse runs of blank lines.
    site = urlparse(url).netloc.removeprefix("www.")
    markdown = (
        f"**Site:** {site}\n"
        f"**URL:** {url}\n"
        "**Source type:** PDF\n\n"
        "---\n\n"
        f"{body}"
    )
    return _BLANK_LINES_RE.sub("\n\n", markdown).strip()
