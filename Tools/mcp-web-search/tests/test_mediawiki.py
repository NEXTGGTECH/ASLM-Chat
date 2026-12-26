# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import custom_domains
import custom_domains.mediawiki as mediawiki_handler
import core.fetch.mediawiki as mediawiki_fetch
from core.extract.mediawiki import (
    mediawiki_api_content,
    mediawiki_html_to_markdown,
    wikitext_to_markdown,
)
from core.fetch.mediawiki import wiki_api_candidates, wiki_article_target


# Verify that wikitext tables become GitHub-flavoured markdown rows so row separators cannot shift
# values into the previous row's columns.
def test_wikitext_table_rows_stay_aligned():
    wikitext = (
        '{| class="wikitable"\n'
        "! Name !! Heat !! Diffusion\n"
        "|-\n"
        "| '''Balefire''' || 3.0 || 0.02\n"
        "|-\n"
        "| '''Digamma''' || 0.1 || 0.02\n"
        "|}\n"
    )

    out = wikitext_to_markdown(wikitext)

    assert "| Name | Heat | Diffusion |" in out
    assert "| --- | --- | --- |" in out
    assert "| **Balefire** | 3.0 | 0.02 |" in out
    assert "| **Digamma** | 0.1 | 0.02 |" in out
    assert "|-" not in out


# Verify that wikitext conversion keeps infobox parameters, math, image descriptions and headings,
# while removing HTML wrappers, references, comments and category links.
def test_wikitext_infobox_math_and_links_survive():
    wikitext = (
        '<templatestyles src="Template:Concept/styles.css" />\n'
        '<div class="box">\n'
        "{{Fuel\n"
        "| title = {{PAGENAME}}\n"
        "| image = Fuel.gif\n"
        "| heat = 0.1\n"
        "| burn_func = <math>\\frac{(x + 10)^2}{10000} \\cdot 1000</math>\n"
        "}}\n"
        "'''Fuel''' is a [[Fuel|fuel]].<ref name=\"a\">Source</ref>\n"
        '== <span style="color: Red">Graph</span> ==\n'
        "[[File:Plot.png|center|alt=Plot of flux|thumb|Caption]]\n"
        "{{Color|#ad0034|lingering digamma}}\n"
        "<!-- hidden -->\n"
        "[[Category:Fuel]]\n"
        "</div>\n"
    )

    out = wikitext_to_markdown(wikitext, title="Digamma Fuel")

    assert "heat: 0.1" in out
    assert "burn_func: $\\frac{(x + 10)^2}{10000} \\cdot 1000$" in out
    assert "image" not in out
    assert "title: Digamma Fuel" in out
    assert "**Fuel** is a fuel." in out
    assert "## Graph" in out
    assert "Plot of flux" in out
    assert "lingering digamma" in out
    assert "Source" not in out and "hidden" not in out and "Category" not in out
    assert "<div" not in out and "{{" not in out


# Verify that the MediaWiki API payload extractor supports both action=parse content shapes and
# query revisions or extracts in both format versions.
def test_mediawiki_api_payload_variants():
    parsed = mediawiki_api_content({"parse": {"title": "Page", "wikitext": {"*": "== A =="}}})
    assert parsed is not None
    assert (parsed.title, parsed.kind, parsed.text) == ("Page", "wikitext", "== A ==")

    rendered = mediawiki_api_content({"parse": {"title": "Page", "text": "<p>Rendered</p>"}})
    assert rendered is not None and rendered.kind == "html"

    v2 = mediawiki_api_content({
        "query": {"pages": [{
            "title": "Fuel",
            "revisions": [{"slots": {"main": {"content": "Fuel text"}}}],
        }]},
    })
    assert v2 is not None and (v2.title, v2.kind, v2.text) == ("Fuel", "wikitext", "Fuel text")

    v1 = mediawiki_api_content({
        "query": {"pages": {"1": {"title": "Fuel", "revisions": [{"*": "Old text"}]}}},
    })
    assert v1 is not None and v1.text == "Old text"

    extract = mediawiki_api_content({
        "query": {"pages": {"1": {"title": "Fuel", "extract": "Plain text"}}},
    })
    assert extract is not None and extract.kind == "text"

    assert mediawiki_api_content({"query": {"pages": [{"title": "Fuel"}]}}) is None
    assert mediawiki_api_content(["not", "a", "payload"]) is None


# Verify that the rendered HTML converter keeps infobox facts, content tables, math alt text, headings,
# figure captions and lists while dropping edit links and references.
def test_rendered_html_keeps_infobox_tables_and_math():
    html_text = (
        '<div class="mw-parser-output">'
        '<table class="infobox"><caption>Fuel</caption><tbody>'
        '<tr><td colspan="2"><img src="/a.png"></td></tr>'
        '<tr><th scope="row">Doom function</th><td>'
        '<span class="mwe-math-element">'
        '<span class="mwe-math-mathml-inline" style="display: none;">'
        '<math alttext="{\\displaystyle x^2}"></math></span>'
        '<img class="mwe-math-fallback-image-inline" alt="{\\displaystyle x^2}">'
        "</span></td></tr>"
        '<tr><th scope="row">Function specification</th><td>Quadratic</td></tr>'
        "</tbody></table>"
        '<p><b>Fuel</b> body text.<sup class="reference">[1]</sup></p>'
        '<h2><span style="color: Red">Graph</span><span class="mw-editsection">[edit]</span></h2>'
        '<table class="wikitable"><caption>Fuels</caption><tbody>'
        "<tr><th>Name</th><th>Heat</th></tr>"
        "<tr><td><b>Digamma</b></td><td>0.1</td></tr>"
        "<tr><td>Balefire</td><td>3.0</td></tr>"
        "</tbody></table>"
        "<figure><img alt=\"A plot\"><figcaption>A plot of flux</figcaption></figure>"
        "<ul><li>one</li><li>two</li></ul>"
        "</div>"
    )

    out = mediawiki_html_to_markdown(
        html_text, title="Fuel", base_url="https://wiki.example/wiki/Fuel",
    )

    assert "| Doom function | $x^2$ |" in out
    assert "| Function specification | Quadratic |" in out
    assert "**Fuel** body text." in out
    assert "[edit]" not in out and "[1]" not in out
    assert "## Graph" in out
    assert "*Fuels*" in out
    assert "| Name | Heat |" in out
    assert "| **Digamma** | 0.1 |" in out
    assert "| Balefire | 3.0 |" in out
    assert "*A plot of flux*" in out
    assert "- one\n- two" in out


# Verify that a wiki URL maps to its base and title, that api.php candidates cover both MediaWiki
# layouts, and that Wikipedia URLs stay outside the generic MediaWiki handler.
def test_wiki_targets_and_api_candidates():
    assert wiki_article_target("https://wiki.example/ru/wiki/Fuel") == ("https://wiki.example/ru", "Fuel")
    assert wiki_article_target("https://self.example/w/Fuel_Rod") == ("https://self.example", "Fuel Rod")
    assert wiki_article_target("https://self.example/w/index.php?title=Fuel") == (
        "https://self.example/w", "Fuel",
    )
    assert wiki_article_target("https://en.wikipedia.org/wiki/Python") is None
    assert wiki_article_target("https://wiki.example.evil.test/wiki/Fuel") == (
        "https://wiki.example.evil.test", "Fuel",
    )
    assert wiki_api_candidates("https://wiki.example/ru") == [
        "https://wiki.example/ru/api.php",
        "https://wiki.example/w/api.php",
    ]
    assert custom_domains.is_read_page_only("https://wiki.example/ru/wiki/Fuel") is True


# Verify that the MediaWiki handler reads a page through the parse API and returns markdown with the
# page title, infobox facts and body text.
def test_mediawiki_handler_reads_api_html(monkeypatch):
    seen = []

    # Return a rendered article for the requested base URL and title.
    async def fake_fetch(base, title, *, timeout, section=""):
        seen.append((base, title, timeout, section))
        return {
            "parse": {
                "title": "Fuel",
                "text": (
                    '<div class="mw-parser-output">'
                    '<table class="infobox"><tr><th>Heat</th><td>0.1</td></tr></table>'
                    "<h2>Graph</h2><p>Body text.</p></div>"
                ),
            }
        }

    monkeypatch.setattr(mediawiki_handler, "fetch_mediawiki_parse", fake_fetch)
    result = asyncio.run(mediawiki_handler.HANDLER.read(
        "https://wiki.example/ru/wiki/Fuel", SimpleNamespace(timeout=5),
    ))

    assert seen == [("https://wiki.example/ru", "Fuel", 5.0, "")]
    assert result.ok is True
    assert result.method == "mediawiki_api"
    assert result.apply_budget is True
    assert "# Fuel" in result.markdown
    assert "| Heat | 0.1 |" in result.markdown
    assert "## Graph" in result.markdown
    assert "Body text." in result.markdown


# Verify that the handler defers to the generic pipeline when no MediaWiki API answers.
def test_mediawiki_handler_defers_without_api(monkeypatch):
    # Return an empty payload when the API probe fails.
    async def fake_fetch(base, title, *, timeout, section=""):
        return {}

    monkeypatch.setattr(mediawiki_handler, "fetch_mediawiki_parse", fake_fetch)
    result = asyncio.run(mediawiki_handler.HANDLER.read(
        "https://wiki.example/wiki/Fuel", SimpleNamespace(timeout=5),
    ))
    assert result.ok is False
    assert mediawiki_handler.HANDLER.fallback_to_generic is True


# Verify that fetch_mediawiki_parse probes both API layouts in parallel, caches the working endpoint,
# and reuses it on the next read without probing again.
def test_mediawiki_parse_probes_and_caches_endpoint(monkeypatch):
    mediawiki_fetch.wiki_api_cache.clear()
    calls = []

    # Answer only the /w/api.php candidate with a MediaWiki parse payload.
    async def fake_probe(_client, api_url, _params):
        calls.append(api_url)
        if api_url.endswith("/w/api.php"):
            return api_url, {"parse": {"title": "Fuel", "text": "<p>Ok</p>"}}, True
        return api_url, {}, True

    monkeypatch.setattr(mediawiki_fetch, "_probe_mediawiki_api", fake_probe)
    try:
        payload = asyncio.run(mediawiki_fetch.fetch_mediawiki_parse("https://self.example", "Fuel", timeout=5))
        assert payload["parse"]["title"] == "Fuel"
        assert mediawiki_fetch.wiki_api_cache["https://self.example"] == "https://self.example/w/api.php"
        assert sorted(calls) == ["https://self.example/api.php", "https://self.example/w/api.php"]

        calls.clear()
        again = asyncio.run(mediawiki_fetch.fetch_mediawiki_parse("https://self.example", "Fuel", timeout=5))
        assert again["parse"]["title"] == "Fuel"
        assert calls == ["https://self.example/w/api.php"]
    finally:
        mediawiki_fetch.wiki_api_cache.clear()


# Verify that a host answering without a MediaWiki API is cached as negative and skipped afterwards.
def test_mediawiki_parse_caches_negative_host(monkeypatch):
    mediawiki_fetch.wiki_api_cache.clear()
    calls = []

    # Answer every probe with a non-MediaWiki JSON object.
    async def fake_probe(_client, api_url, _params):
        calls.append(api_url)
        return api_url, {"status": "ok"}, True

    monkeypatch.setattr(mediawiki_fetch, "_probe_mediawiki_api", fake_probe)
    try:
        assert asyncio.run(mediawiki_fetch.fetch_mediawiki_parse("https://plain.example", "Page", timeout=5)) == {}
        assert mediawiki_fetch.wiki_api_cache["https://plain.example"] == ""
        calls.clear()
        assert asyncio.run(mediawiki_fetch.fetch_mediawiki_parse("https://plain.example", "Page", timeout=5)) == {}
        assert calls == []
    finally:
        mediawiki_fetch.wiki_api_cache.clear()
