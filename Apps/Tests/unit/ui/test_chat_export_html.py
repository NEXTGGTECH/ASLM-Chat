# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import re

import pytest

from Apps.UI import chat_export_html


pytestmark = [pytest.mark.unit]

# Matches one embedded JSON script payload by its element id.
_JSON_SCRIPT_RE = r'<script type="application/json" id="{element_id}">(.*?)</script>'


# Decode the JSON payload of one embedded script element.
def _json_script(document: str, element_id: str) -> object:
    match = re.search(_JSON_SCRIPT_RE.format(element_id=re.escape(element_id)), document, re.S)
    assert match is not None
    return json.loads(match.group(1))


# Decode the module bundle assigned by the bundled app script.
def _script_bundle(script: str) -> dict:
    marker = "window.__aslmExportModules = "
    start = script.index(marker) + len(marker)
    bundle, _end = json.JSONDecoder().raw_decode(script[start:])
    return bundle


# Verify that the generated document embeds the viewer data and references the bundled assets.
def test_build_chat_html_embeds_self_contained_viewer():
    messages = [
        {"id": 1, "role": "user", "content": "Hello", "created_at": "2026-01-01T10:00:00+00:00"},
        {
            "id": 2,
            "role": "assistant",
            "content": "Answer",
            "created_at": "2026-01-01T10:01:00+00:00",
            "activity_segments": [{"type": "text", "content": "Answer"}],
        },
    ]

    document = chat_export_html.build_chat_html("Title <demo>", messages)

    assert "<title>Title &lt;demo&gt;</title>" in document
    assert '<div class="messages-inner" id="messagesInner"></div>' in document
    assert '<link rel="stylesheet" href="assets/app.css">' in document
    assert '<script src="assets/app.js"></script>' in document
    assert "data:font/woff2;base64," not in document
    assert 'id="aslmExportModules"' not in document
    assert "aslmExportData" in document

    payload = _json_script(document, "aslmExportData")
    assert payload["title"] == "Title <demo>"
    assert payload["messages"] == messages
    assert _json_script(document, "aslmExportFavicons") == {}

    icon_paths = _json_script(document, "uiIconPathsData")
    icon_markup = _json_script(document, "aslmExportIconData")
    icon_sources = _json_script(document, "aslmExportIconSources")
    token = "icon/img/ui/copy.svg"
    assert icon_paths["copy"] == token
    assert icon_markup[token]
    assert icon_sources[token].startswith("data:image/svg+xml;base64,")

    assets = dict(chat_export_html.export_assets())
    assert set(assets) == {"assets/app.css", "assets/app.js"}
    stylesheet = assets["assets/app.css"].decode("utf-8")
    assert "data:font/woff2;base64," in stylesheet
    assert "data:image/svg+xml;base64," in stylesheet
    assert ".export-page .messages-inner" in stylesheet

    script = assets["assets/app.js"].decode("utf-8")
    assert "window.__aslmExportModules = " in script
    bundle = _script_bundle(script)
    assert bundle["entry"] == "js/export/viewer.js"
    assert {
        "js/export/viewer.js",
        "js/ui/messages-ui.js",
        "js/main/icons.js",
        "js/generative_ui/generative-ui.js",
    } <= set(bundle["modules"])
    for source in bundle["modules"].values():
        assert not re.search(r"from\s+['\"]\.\.?/", source)
    assert "from '../ui/messages-ui.js'" not in bundle["modules"]["js/export/viewer.js"]
    assert "from 'aslm-export-module:js/ui/messages-ui.js'" in bundle["modules"]["js/export/viewer.js"]
    citation_preview = bundle["modules"]["js/ui/citation-preview-ui.js"]
    assert "/static/img/ui/open-source.svg" not in citation_preview
    assert "data:image/svg+xml;base64," in citation_preview
    assert "js/engines/" not in bundle["modules"]
    assert "js/main/chat-controller.js" not in bundle["modules"]
    assert "js/main/engine-manager.js" not in bundle["modules"]


# Verify that the page embeds the supplied favicon mapping.
def test_build_chat_html_embeds_favicon_map():
    favicons = {"arxiv.org": "assets/favicons/arxiv.org.png"}

    document = chat_export_html.build_chat_html("Title", [], favicons)

    assert _json_script(document, "aslmExportFavicons") == favicons


# Verify that source domains from tool segments are normalized and exported as favicon assets.
def test_collect_export_favicons_maps_normalized_domains(monkeypatch):
    import Apps.UI.views as ui_views

    requested = []
    monkeypatch.setattr(
        ui_views,
        "_get_favicon_payload",
        lambda domain: requested.append(domain) or ("image/png", b"png-bytes"),
    )
    messages = [{
        "role": "assistant",
        "activity_segments": [{
            "type": "tool",
            "structuredContent": {"sources": [{
                "url": "https://www.Arxiv.org/pdf/1234",
                "domain": "www.arxiv.org",
            }]},
        }],
    }]

    entries, mapping = chat_export_html.collect_export_favicons(messages)

    assert requested == ["arxiv.org"]
    assert mapping == {"arxiv.org": "assets/favicons/arxiv.org.png"}
    assert entries == [("assets/favicons/arxiv.org.png", b"png-bytes")]


# Verify that a failing favicon lookup is skipped instead of failing the whole export.
def test_collect_export_favicons_skips_failed_lookups(monkeypatch):
    import Apps.UI.views as ui_views

    def fail_lookup(_domain):
        raise RuntimeError("network unavailable")

    monkeypatch.setattr(ui_views, "_get_favicon_payload", fail_lookup)
    messages = [{
        "role": "assistant",
        "activity_segments": [{
            "type": "tool",
            "structuredContent": {"sources": [{"url": "https://example.com/a"}]},
        }],
    }]

    entries, mapping = chat_export_html.collect_export_favicons(messages)

    assert entries == []
    assert mapping == {}
