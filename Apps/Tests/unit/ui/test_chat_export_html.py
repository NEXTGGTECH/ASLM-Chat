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


# Extract the single inline viewer script from the exported HTML document.
def _inline_script(document: str) -> str:
    marker = "<script>"
    start = document.index(marker, document.index('class="export-hidden-controls"')) + len(marker)
    end = document.rindex("</script>")
    return document[start:end]


# Decode the module bundle assigned by the bundled app script.
def _script_bundle(script: str) -> dict:
    marker = "window.__aslmExportModules = "
    start = script.index(marker) + len(marker)
    bundle, _end = json.JSONDecoder().raw_decode(script[start:])
    return bundle


# Verify that the generated document embeds the viewer data and inlines the bundled assets.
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
    assert "<style>" in document
    assert "<script>" in document
    assert 'rel="stylesheet"' not in document
    assert "<script src=" not in document
    assert "assets/app.css" not in document
    assert "assets/app.js" not in document
    assert "aslmExportFavicons" not in document
    assert "data:font/woff2;base64," in document
    assert ".export-page .messages-inner" in document
    assert 'id="aslmExportModules"' not in document
    assert "aslmExportData" in document

    payload = _json_script(document, "aslmExportData")
    assert payload["title"] == "Title <demo>"
    assert payload["messages"] == messages

    icon_paths = _json_script(document, "uiIconPathsData")
    icon_markup = _json_script(document, "aslmExportIconData")
    icon_sources = _json_script(document, "aslmExportIconSources")
    token = "icon/img/ui/copy.svg"
    assert icon_paths["copy"] == token
    assert icon_markup[token]
    assert icon_sources[token].startswith("data:image/svg+xml;base64,")

    script = _inline_script(document)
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
    assert "https://${cleanDomain}/favicon.ico" in bundle["modules"]["js/export/viewer.js"]
    assert "js/engines/" not in bundle["modules"]
    assert "js/main/chat-controller.js" not in bundle["modules"]
    assert "js/main/engine-manager.js" not in bundle["modules"]
