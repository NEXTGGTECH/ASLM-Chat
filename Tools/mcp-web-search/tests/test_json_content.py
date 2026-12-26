# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from core.extract.json_content import json_document_to_markdown, json_to_readable_text
from core.read import service as read_service
from custom_domains import GenericRequest


# Fake page cache that never has an entry and ignores writes.
class _Cache:
    # Report that nothing is cached.
    def get_cached(self, _key):
        return None

    # Report that no entry is fresh.
    def is_fresh(self, _key):
        return False

    # Ignore the page that would be cached.
    def cache_page(self, *_args, **_kwargs):
        return None


# Fake profile store that ignores fetch attempts and reputation updates.
class _Profiles:
    # Ignore every recorded attempt.
    def record(self, *_args, **_kwargs):
        return None

    # Ignore every reputation update.
    def record_reputation(self, *_args, **_kwargs):
        return None


# Build a ReadPageService wired to offline fakes for the generic pipeline.
def _service() -> read_service.ReadPageService:
    service = read_service.ReadPageService.__new__(read_service.ReadPageService)
    service._cfg = SimpleNamespace(extraction=SimpleNamespace(min_content_length=40))
    service._opts = read_service.ReadPageOptions(timeout=5, max_chars=20_000, allow_browser=False)
    service._cache = _Cache()
    service._profiles = _Profiles()
    service._resolve_strategy = lambda _url, _req: (False, None, False)
    return service


# Verify that a generic JSON body is decoded into readable text without Unicode escape sequences.
def test_generic_json_body_is_decoded_to_readable_text():
    body = json.dumps({
        "batchcomplete": "",
        "query": {"pages": {"7": {"title": "Стержни РБМК", "images": [{"title": "Файл:A.png"}]}}},
    }, ensure_ascii=True)

    markdown = json_document_to_markdown("https://wiki.example/api.php?action=query", body, "application/json")

    assert "Стержни РБМК" in markdown
    assert "Файл:A.png" in markdown
    assert "\\u" not in markdown
    assert "# Untitled" in markdown


# Verify that a MediaWiki API JSON response decodes its escaped wikitext and converts it to markdown.
def test_mediawiki_json_response_is_decoded_and_converted():
    wikitext = (
        "{{Fuel\n| heat = 0.1\n| burn_func = <math>\\frac{(x + 10)^2}{10000}</math>\n}}\n"
        "'''Дигамма''' — топливо.\n"
        "{| class=\"wikitable\"\n! Имя !! Тепло\n|-\n| Дигамма || 0.1\n|}\n"
    )
    body = json.dumps(
        {"parse": {"title": "Дигамма", "wikitext": {"*": wikitext}}},
        ensure_ascii=True,
    )

    markdown = json_document_to_markdown(
        "https://wiki.example/w/api.php?action=parse&prop=wikitext&format=json",
        body,
        "application/json",
    )

    assert "# Дигамма" in markdown
    assert "**Дигамма** — топливо." in markdown
    assert "| Имя | Тепло |" in markdown
    assert "| Дигамма | 0.1 |" in markdown
    assert "burn_func: $\\frac{(x + 10)^2}{10000}$" in markdown
    assert "\\u" not in markdown


# Verify that a rendered HTML parse payload passes through the MediaWiki HTML converter.
def test_mediawiki_json_rendered_html_payload():
    body = json.dumps({
        "parse": {
            "title": "Fuel",
            "text": '<div class="mw-parser-output"><p>Body text.</p></div>',
        },
    })

    markdown = json_document_to_markdown(
        "https://wiki.example/w/api.php?action=parse&prop=text&format=json", body, "application/json",
    )

    assert "# Fuel" in markdown
    assert "Body text." in markdown


# Verify that JSON-looking text that is not valid JSON stays on the HTML path.
def test_invalid_json_falls_through_to_html_path():
    assert json_document_to_markdown("https://example.test/p", '{"broken": ', "application/json") == ""
    assert json_document_to_markdown("https://example.test/p", "<html><p>Page</p></html>", "text/html") == ""


# Verify that pretty JSON rendering keeps nested objects and lists readable.
def test_json_to_readable_text_renders_nested_values():
    text = json_to_readable_text({
        "name": "Стержни",
        "flags": ["a", "b"],
        "items": [{"id": 1, "title": "Первый"}],
    })
    assert "name: Стержни" in text
    assert "flags: a, b" in text
    assert "- id: 1; title: Первый" in text


# Verify that read_page decodes a JSON response before HTML extraction, so embedded tags in wikitext
# do not cut the start of the content and the Unicode text stays decoded.
def test_read_page_decodes_json_response_before_html_extraction(monkeypatch):
    service = _service()
    wikitext = (
        "<templatestyles src=\"X.css\" />\n<div class=\"box\">\n"
        "'''Дигамма''' — топливо.\n== Graph ==\nТекст.\n</div>\n"
    )
    body = json.dumps({"parse": {"title": "Дигамма", "wikitext": {"*": wikitext}}}, ensure_ascii=True)

    # Return the JSON body with its media type and fail if HTML extraction is reached.
    async def fetch_candidate(_url, **_kwargs):
        raw = read_service.RawFetch(
            body, read_service.METHOD_HTTPX, "ua", 200, 1.0, content_type="application/json"
        )
        return raw, None

    # The HTML normalizer must not run for a JSON response.
    def fail_normalize(*_args, **_kwargs):
        raise AssertionError("HTML extraction ran for a JSON response")

    service._fetch_candidate = fetch_candidate
    monkeypatch.setattr(read_service, "normalize_page", fail_normalize)

    result = asyncio.run(service._generic_read(GenericRequest(url="https://wiki.example/w/api.php")))

    assert result.ok is True
    assert "# Дигамма" in result.markdown
    assert "**Дигамма** — топливо." in result.markdown
    assert "## Graph" in result.markdown
    assert "\\u" not in result.markdown
