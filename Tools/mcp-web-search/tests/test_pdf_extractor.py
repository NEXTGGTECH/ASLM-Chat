# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

from core.extract import pdf_extractor


# Build a minimal one-page PDF around the supplied ASCII content stream.
def _build_pdf(content: str) -> bytes:
    stream = content.encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{index} 0 obj\n".encode("ascii"))
        payload.extend(obj)
        payload.extend(b"\nendobj\n")
    xref_offset = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        payload.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    payload.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(payload)


# Return one PDF text-showing command drawing a line at the given position.
def _text_line(text: str, x: int = 72, y: int = 720) -> str:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 12 Tf {x} {y} Td ({escaped}) Tj ET"


# Verify that a local PDF becomes markdown with the site, URL, page header and body text.
def test_pdf_file_to_markdown_returns_header_and_page_text(tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(_build_pdf(_text_line("PDF extraction body")))

    markdown = pdf_extractor.pdf_file_to_markdown(
        url="https://example.com/report.pdf",
        path=path,
    )

    assert "**Site:** example.com" in markdown
    assert "**URL:** https://example.com/report.pdf" in markdown
    assert "**Source type:** PDF" in markdown
    assert "## Page 1" in markdown
    assert "PDF extraction body" in markdown


# Verify that long extracted text is cut at a line boundary and gets the truncation marker.
def test_pdf_file_to_markdown_truncates_long_text(tmp_path):
    content = "\n".join(
        [
            _text_line("First line of the PDF document", y=720),
            _text_line("Second line of the PDF document", y=700),
            _text_line("Third line of the PDF document", y=680),
        ]
    )
    path = tmp_path / "long.pdf"
    path.write_bytes(_build_pdf(content))

    markdown = pdf_extractor.pdf_file_to_markdown(
        url="https://example.com/long.pdf",
        path=path,
        max_chars=35,
    )

    assert "[...truncated]" in markdown
    assert "Third line of the PDF document" not in markdown


# Verify that pdfplumber is preferred and pypdfium2 provides the fallback text path.
def test_pdf_file_to_markdown_uses_pypdfium2_fallback(tmp_path, monkeypatch):
    path = tmp_path / "fallback.pdf"
    path.write_bytes(_build_pdf(_text_line("Fallback PDF body")))
    monkeypatch.setattr(pdf_extractor, "_extract_with_pdfplumber", lambda *args, **kwargs: "")

    markdown = pdf_extractor.pdf_file_to_markdown(
        url="https://example.com/fallback.pdf",
        path=path,
    )

    assert "## Page 1" in markdown
    assert "Fallback PDF body" in markdown


# Verify that non-PDF bytes and files above the size ceiling produce no markdown.
def test_pdf_bytes_to_markdown_rejects_invalid_input(monkeypatch):
    assert pdf_extractor.pdf_bytes_to_markdown(url="https://example.com/a", data=b"not a pdf") == ""

    monkeypatch.setattr(pdf_extractor, "MAX_PDF_BYTES", 8)
    assert pdf_extractor.pdf_bytes_to_markdown(
        url="https://example.com/a.pdf",
        data=b"%PDF-1.4 oversized",
    ) == ""


# Verify that table rows become a GFM table with escaped pipes and blank rows removed.
def test_table_to_markdown_formats_and_escapes_cells():
    markdown = pdf_extractor._table_to_markdown(
        [
            ["Name", "Value"],
            ["Alpha", "1 | 2"],
            ["", ""],
            ["Beta", None],
        ]
    )

    assert markdown == "| Name | Value |\n| --- | --- |\n| Alpha | 1 \\| 2 |\n| Beta |  |"


# Verify that pdfplumber tables become markdown without keeping the duplicate table text.
def test_pdf_file_to_markdown_extracts_tables_without_duplicate_text(tmp_path):
    content = "\n".join(
        [
            _text_line("Before table", y=700),
            "72 640 m 300 640 l S",
            "72 620 m 300 620 l S",
            "72 600 m 300 600 l S",
            "72 640 m 72 600 l S",
            "150 640 m 150 600 l S",
            "300 640 m 300 600 l S",
            _text_line("Name", x=80, y=626),
            _text_line("Value", x=160, y=626),
            _text_line("Alpha", x=80, y=606),
            _text_line("1", x=160, y=606),
            _text_line("After table", y=560),
        ]
    )
    path = tmp_path / "table.pdf"
    path.write_bytes(_build_pdf(content))

    markdown = pdf_extractor.pdf_file_to_markdown(
        url="https://example.com/table.pdf",
        path=path,
    )

    assert "Before table" in markdown
    assert "After table" in markdown
    assert "| Name | Value |" in markdown
    assert "| Alpha | 1 |" in markdown
    assert "Name Value" not in markdown


# Verify that an unreadable PDF file yields an empty result instead of raising.
def test_pdf_file_to_markdown_returns_empty_for_invalid_pdf(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 broken")

    assert pdf_extractor.pdf_file_to_markdown(url="https://example.com/broken.pdf", path=path) == ""
