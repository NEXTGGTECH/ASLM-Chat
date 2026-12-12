# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import io
import json
import sys

import pytest
import requests

from Services import downloads_bridge, huggingface_catalog, ollama_inventory


pytestmark = [pytest.mark.unit]


# Ollama library search page fixture: one valid model card, a tag deep link and a non-library link
# (the last two must be skipped by the parser).
SEARCH_PAGE_HTML = """
<html><body>
<ul role="list">
  <li>
    <a href="/library/llama3.2">
      <div title="Llama 3.2 card">
        <h2>Llama 3.2</h2>
        <p>Llama 3.2 is a small instruction-tuned model.</p>
      </div>
    </a>
    <div class="flex flex-wrap">
      <span>3B</span><span>1B</span><span>tools</span><span>vision</span>
    </div>
    <span class="flex items-center">263.3K Pulls</span>
    <span class="flex items-center">14 Tags</span>
    <span class="flex items-center">Updated 5 weeks ago</span>
  </li>
  <li>
    <a href="/library/llama3.2:1b"><h2>Tag deep link</h2></a>
  </li>
  <li>
    <a href="/blog/notes"><h2>Non-library link</h2></a>
  </li>
</ul>
</body></html>
"""


# Ollama model page fixture: summary, meta counters, a desktop variant grid with a mobile-only row
# whose metadata backfills the empty desktop columns, and the readme editor with no "latest" tag.
DETAIL_PAGE_HTML = """
<html><head><title>Llama 3.2 - Ollama</title></head><body>
<textarea id="summary-textarea">Llama 3.2 summary text</textarea>
<span class="flex items-center">18.7M Downloads</span>
<span class="flex items-center">Updated 2 weeks ago</span>
<a class="sm:hidden" href="/library/llama3.2:1b">
  <p>1B</p><p class="text-neutral-500">1.3GB | 64K context window | 1B params</p>
</a>
<div class="group sm:grid">
  <a href="/library/llama3.2:3b">3b</a>
  <p class="col-span-2">2.0GB</p>
  <p class="col-span-2">128K</p>
  <p class="col-span-2">3B params</p>
</div>
<div class="group sm:grid">
  <a href="/library/llama3.2:1b">1b</a>
  <p class="col-span-2"></p>
  <p class="col-span-2"></p>
</div>
<textarea id="editor"># Model card

Llama 3.2 README body.</textarea>
</body></html>
"""


# Parse markup with the bridge's own soup helper.
def _parse(html: str):
    return downloads_bridge._make_soup(html)


# Build one minimal variant record.
def _variant(key: str, title: str) -> dict:
    return {"resourceKey": key, "title": title}


# Query normalization

# Verify that capabilities are normalized, deduplicated and sorted, and that stale sort keys are ignored.
def test_normalize_search_query_keeps_supported_capabilities():
    query = downloads_bridge._normalize_search_query(
        "  code models  ",
        ["Capability:Vision", "sort:popular", "capability:tools", "capability:vision", "capability:decision"],
    )

    assert query.query_text == "code models"
    assert query.capabilities == ("tools", "vision")


# Verify that an empty query without filters has neither search text nor capabilities.
def test_normalize_search_query_defaults_to_empty_query():
    query = downloads_bridge._normalize_search_query("", [])

    assert query.query_text == ""
    assert query.capabilities == ()


# Verify that search parameters encode the query text and each capability without a sort parameter.
def test_build_search_params_encodes_query_and_capabilities():
    params = downloads_bridge._build_search_params(
        downloads_bridge._normalize_search_query(
            "code", ["sort:newest", "capability:tools", "capability:vision"]
        )
    )

    assert params == [
        ("q", "code"),
        ("c", "tools"),
        ("c", "vision"),
    ]


# Resource keys

# Verify that variant resource keys are built with and without a tag and split back into the model
# slug.
def test_variant_resource_key_roundtrip():
    assert downloads_bridge._variant_resource_key("llama3.2", "3b") == "ollama:llama3.2:3b"
    assert downloads_bridge._variant_resource_key("llama3.2", "") == "ollama:llama3.2"
    assert downloads_bridge._resource_key_to_slug("ollama:llama3.2:3b") == "llama3.2:3b"
    assert downloads_bridge._resource_key_to_slug("plain") == "plain"


# Size parsing

# Verify that size text parses to bytes across decimal and binary units and that junk or empty text
# yields None.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2.0GB", 2_000_000_000),
        ("500MB", 500_000_000),
        ("1.5GiB", 1_610_612_736),
        ("800B", 800),
        ("junk", None),
        ("", None),
    ],
)
def test_parse_size_bytes(raw, expected):
    assert downloads_bridge._parse_size_bytes(raw) == expected


# Platform variant filtering

# Verify that MLX detection recognizes common tag shapes in model references and variant records
# (including None).
def test_mlx_detection_covers_common_tag_shapes():
    assert downloads_bridge._is_mlx_model_ref("ollama:gemma4:12b-mlx") is True
    assert downloads_bridge._is_mlx_model_ref("mlx") is True
    assert downloads_bridge._is_mlx_model_ref("foo-mlx-bar") is True
    assert downloads_bridge._is_mlx_model_ref("12b") is False
    assert downloads_bridge._is_mlx_model_ref("") is False
    assert downloads_bridge._variant_is_mlx(_variant("ollama:m:12b-mlx", "12b-mlx")) is True
    assert downloads_bridge._variant_is_mlx(_variant("ollama:m:12b", "12b")) is False
    assert downloads_bridge._variant_is_mlx(None) is False


# Verify that host filtering keeps only the classic variants (and renumbers their sort order) on
# hosts that do not want MLX, and only the MLX variants on hosts that do.
def test_filter_variants_for_host_keeps_matching_platform(monkeypatch):
    variants = [
        _variant("ollama:m:12b", "12b"),
        _variant("ollama:m:12b-mlx", "12b-mlx"),
        _variant("ollama:m:latest", "latest"),
    ]

    monkeypatch.setattr(downloads_bridge, "_host_wants_mlx_variants", lambda: False)
    classic = downloads_bridge._filter_variants_for_host(variants)
    assert [item["title"] for item in classic] == ["12b", "latest"]
    assert [item["sortOrder"] for item in classic] == [0, 1]

    monkeypatch.setattr(downloads_bridge, "_host_wants_mlx_variants", lambda: True)
    mlx = downloads_bridge._filter_variants_for_host(variants)
    assert [item["title"] for item in mlx] == ["12b-mlx"]
    assert mlx[0]["sortOrder"] == 0


# Verify that the default variant is the "latest" tag when present, otherwise the only variant, and
# an empty key for no variants.
def test_select_default_variant_prefers_latest():
    variants = [_variant("ollama:m:12b", "12b"), _variant("ollama:m:latest", "latest")]
    assert downloads_bridge._select_default_variant_key(variants) == "ollama:m:latest"

    assert downloads_bridge._select_default_variant_key([_variant("ollama:m:12b", "12b")]) == "ollama:m:12b"
    assert downloads_bridge._select_default_variant_key([]) == ""


# Search page parsing

# Verify that the current card markup parses into one item with its meta counters and capability
# chips while tag deep links and non-library links are skipped.
def test_parse_search_items_reads_current_markup():
    items = downloads_bridge._parse_search_items(_parse(SEARCH_PAGE_HTML))

    # Tag deep-links and non-library links are skipped.
    assert len(items) == 1
    item = items[0]
    assert item["resourceKey"] == "ollama:llama3.2"
    assert item["title"] == "Llama 3.2"
    assert item["summary"] == "Llama 3.2 is a small instruction-tuned model."
    assert item["homepageUrl"] == "https://ollama.com/library/llama3.2"
    assert [tag["text"] for tag in item["tags"]] == ["3B", "1B", "tools", "vision"]
    assert item["variantCount"] == 14
    assert item["defaultVariantResourceKey"] == "ollama:llama3.2:latest"

    details_text = json.dumps(item["details"])
    assert "263.3K" in details_text
    assert "5 weeks ago" in details_text


# Verify that markup without model cards yields no items instead of raising.
def test_parse_search_items_returns_empty_for_foreign_markup():
    assert downloads_bridge._parse_search_items(_parse("<html><body><p>nothing</p></body></html>")) == []


# Model page parsing

# Verify that the card includes metadata, the context range from desktop and mobile rows, and its readme.
def test_parse_item_detail_extracts_meta_variants_and_readme(monkeypatch):
    monkeypatch.setattr(downloads_bridge, "_host_wants_mlx_variants", lambda: False)
    detail = downloads_bridge._sanitize_detail_payload(
        downloads_bridge._parse_item_detail("llama3.2", DETAIL_PAGE_HTML)
    )

    # Item meta.
    assert detail["resourceKey"] == "ollama:llama3.2"
    assert detail["title"] == "Llama 3.2 - Ollama"
    assert detail["summary"] == "Llama 3.2 summary text"
    assert detail["homepageUrl"] == "https://ollama.com/library/llama3.2"

    # Variants.
    variants = detail["variants"]
    assert [variant["title"] for variant in variants] == ["3b", "1b"]
    by_title = {variant["title"]: variant for variant in variants}
    assert by_title["3b"]["size"] == 2_000_000_000
    assert by_title["3b"]["summary"] == "3B params"

    # Missing desktop columns are backfilled from the mobile row metadata.
    assert by_title["1b"]["size"] == 1_300_000_000
    assert by_title["1b"]["summary"] == "1B params"

    # No "latest" tag exists on the fixture page, so the first variant wins.
    assert detail["defaultVariantResourceKey"] == "ollama:llama3.2:3b"

    # Meta counters and the readme block.
    details_text = json.dumps(detail["details"])
    assert "18.7M" in details_text
    assert "2 weeks ago" in details_text
    assert {"text": "64K - 128K", "labelKey": "parameters.num_ctx.label"} in detail["details"]

    readme_block = next(block for block in detail["blocks"] if block["id"] == "readme")
    assert readme_block["format"] == "markdown"
    assert "Llama 3.2 README body." in readme_block["content"]


# Verify that the legacy quick-start block is dropped from cached detail payloads and other blocks
# stay.
def test_sanitize_detail_payload_drops_legacy_quick_start_block():
    detail = {
        "blocks": [
            {"id": "readme", "title": "Readme"},
            {"id": "quick-start", "title": "Quick start"},
        ]
    }

    sanitized = downloads_bridge._sanitize_detail_payload(detail)

    assert [block["id"] for block in sanitized["blocks"]] == ["readme"]


# Install manifests

# Verify that an install manifest carries the resource key and one ollama_pull action for the model
# tag.
def test_install_manifest_targets_ollama_pull():
    manifest = downloads_bridge._build_install_manifest("ollama:llama3.2:3b")

    assert manifest["resourceKey"] == "ollama:llama3.2:3b"
    action = manifest["actions"][0]
    assert action["type"] == "ollama_pull"
    assert action["model"] == "llama3.2:3b"


# Verify that an uninstall manifest holds one ollama_remove action for the model.
def test_uninstall_manifest_targets_ollama_remove():
    manifest = downloads_bridge._build_uninstall_manifest("ollama:llama3.2")

    assert manifest["actions"][0]["type"] == "ollama_remove"
    assert manifest["actions"][0]["model"] == "llama3.2"


# Verify that installing an MLX build is rejected on a host that does not want MLX variants, while a
# family-level key stays installable.
def test_install_rejects_mlx_build_on_classic_host(monkeypatch):
    monkeypatch.setattr(downloads_bridge, "_host_wants_mlx_variants", lambda: False)

    with pytest.raises(ValueError, match="MLX"):
        downloads_bridge._build_install_manifest("ollama:gemma4:12b-mlx")

    # Family-level keys are always installable; the UI picks a variant later.
    assert downloads_bridge._build_install_manifest("ollama:gemma4")["title"] == "gemma4"


# Verify that building a manifest from an empty resource key raises a ValueError naming resourceKey.
def test_build_manifest_requires_resource_key():
    with pytest.raises(ValueError, match="resourceKey"):
        downloads_bridge._build_install_manifest("")


# Dispatch contract

# Verify that the bridge exposes the official Ollama library before Hugging Face.
def test_dispatch_lists_categories():
    response = downloads_bridge.dispatch({"operation": "list_categories"})

    assert response["success"] is True
    categories = response["categories"]
    assert categories == [
        {
            "id": "ollama-ollama",
            "title": "ASLM Chat - Ollama",
            "description": "Models published in the official Ollama library",
            "groupKey": "ollama-ollama",
            "targetRef": "ollama_models",
            "sortOrder": 10,
        },
        {
            "id": "ollama-huggingface",
            "title": "ASLM Chat - Ollama (HF)",
            "groupKey": "ollama-huggingface",
            "targetRef": "ollama_models",
            "sortOrder": 20,
        },
    ]


# Verify that a filtered Hub search follows the listing cursor and requires both selected capabilities.
def test_huggingface_search_matches_capabilities_across_pages(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_catalog, "CACHE_DIR", tmp_path)
    params_used = []

    # Simulate a first page with no match and a second page with the full capability set.
    def request(path, params, response_type, timeout):
        values = dict(params)
        params_used.append(values)
        if "cursor" not in values:
            return [{"id": "owner/vision-only", "tags": ["vision"]}], "https://huggingface.co/api/models?cursor=more"
        return [{
            "id": "owner/multimodal",
            "pipeline_tag": "image-text-to-text",
            "gguf": {"chat_template": "{% if tools %}", "architecture": "llama", "context_length": 8192},
            "tags": ["license:apache-2.0"],
            "downloads": 1200,
            "createdAt": "2026-03-01T10:00:00.000Z",
            "lastModified": "2026-04-01T10:00:00.000Z",
        }], ""

    monkeypatch.setattr(huggingface_catalog, "_request_json", request)
    filter_keys = ["sort:recentlyUpdated", "capability:vision", "capability:tools"]
    response = huggingface_catalog.list_items("multi", filter_keys, prefer_cached=True)
    assert huggingface_catalog.list_items("multi", filter_keys, prefer_cached=True) == response

    assert [params["sort"] for params in params_used] == ["trendingScore", "trendingScore"]
    assert params_used[-1]["cursor"] == "more"
    assert [entry["key"] for entry in response["filters"] if entry["selected"]] == [
        "sort:trending", "capability:vision", "capability:tools",
    ]
    assert [item["resourceKey"] for item in response["items"]] == ["hf:owner/multimodal"]
    assert [entry["key"] for entry in response["filters"] if entry["kind"] == "sort"] == [
        "sort:trending", "sort:mostLikes", "sort:mostDownloads",
    ]
    assert [entry["title"] for entry in response["filters"] if entry["kind"] == "capability"] == [
        "Vision", "Tools", "Thinking",
    ]
    item = response["items"][0]
    assert item["provider"] == "owner"
    assert item["details"] == [
        {"text": "1.2K downloads", "icon": "downloads"},
        {"text": "2026-04-01T10:00:00.000Z", "icon": "update"},
        {"text": "8192", "labelKey": "parameters.num_ctx.label"},
        {"text": "apache-2.0"},
    ]


# Verify that a badge inside a raw HTML block becomes a link and that Markdown examples stay literal.
def test_huggingface_readme_renders_badges_inside_html():
    markdown = (
        '<div align="center">\n\n[![Badge](image.svg)](about.md)\n\n</div>\n\n'
        '```markdown\n[![Example](literal.svg)](example.md)\n```\n'
    )
    output = huggingface_catalog._render_markdown(
        markdown, "https://huggingface.co/owner/model/blob/main/", "https://huggingface.co/owner/model/resolve/main/",
    )

    assert 'href="https://huggingface.co/owner/model/blob/main/about.md"' in output
    assert 'src="https://huggingface.co/owner/model/resolve/main/image.svg"' in output
    assert "[![Example](literal.svg)](example.md)" in output


# Verify that split weights form one installable variant and keep the same key in the local inventory.
def test_huggingface_split_gguf_round_trips_through_the_bridge(monkeypatch, tmp_path):
    repo = "owner/Model"
    revision = "f" * 40
    files = [
        ("quant/Model-Q4_K_M-00002-of-00002.gguf", 110, "a"),
        ("quant/Model-Q4_K_M-00001-of-00002.gguf", 240, "b"),
        ("quant/Model-Q6_K-00001-of-00002.gguf", 480, "c"),
        ("Model-Q8_0.gguf", 550, "d"),
        ("Model-LoRA.gguf", 15, "e"),
        ("mmproj-F16.gguf", 13, "1"),
        ("MTP/Model-Q8_0.gguf", 20, "2"),
    ]
    record = {
        "id": repo,
        "sha": revision,
        "tags": ["vision"],
        "siblings": [{"rfilename": name, "size": size, "lfs": {"sha256": digest * 64}} for name, size, digest in files],
    }
    monkeypatch.setattr(huggingface_catalog, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(huggingface_catalog, "_request_json", lambda *args: (record, ""))
    request = {"protocolVersion": 1, "categoryId": huggingface_catalog.CATEGORY_ID}
    detail = downloads_bridge.dispatch({**request, "operation": "describe_item", "resourceKey": f"hf:{repo}"})
    assert detail["itemDetail"]["allowImplicitVariant"] is False
    assert [variant["title"] for variant in detail["itemDetail"]["variants"]] == ["Model-Q8_0", "Model-Q4_K_M"]
    variant = detail["itemDetail"]["variants"][1]
    key = variant["resourceKey"]
    assert detail["itemDetail"]["defaultVariantResourceKey"] == key
    assert variant["size"] == 363
    assert "_importFiles" not in variant
    install = downloads_bridge.dispatch({**request, "operation": "resolve_install", "resourceKey": key})
    action = install["installManifest"]["actions"][0]
    assert action["type"] == "ollama_import"
    assert [file["name"] for file in action["files"]] == [
        "Model-Q4_K_M-00001-of-00002.gguf", "Model-Q4_K_M-00002-of-00002.gguf", "mmproj-F16.gguf",
    ]
    assert action["files"][0]["url"].endswith(f"/resolve/{revision}/quant/Model-Q4_K_M-00001-of-00002.gguf")
    assert action["files"][0]["sha256"] == "b" * 64
    reference = action["model"]
    local = ollama_inventory._parse_model({"model": reference, "size": 363})
    assert local is not None
    assert downloads_bridge.inventory_resources((local,))[huggingface_catalog.CATEGORY_ID] == [key]
    uninstall = downloads_bridge.dispatch({**request, "operation": "resolve_uninstall", "resourceKey": key})
    assert uninstall["uninstallManifest"]["actions"][0]["model"] == reference
    direct = huggingface_catalog.build_manifest(f"hf:{repo}:Model-Q8_0.gguf", uninstall=False)
    assert direct["actions"][0]["type"] == "ollama_pull"


# Verify that tree pagination can complete a shard set and supply the correct LFS digests.
def test_huggingface_tree_fallback_combines_shards_across_pages(monkeypatch):
    repo = "owner/Model"
    revision = "f" * 40
    calls = []

    # Return one part per tree page, with the Hub's continuation URL on the first page.
    def request(path, params, response_type, timeout=None):
        calls.append((path, params))
        if response_type is dict:
            return {"id": repo, "sha": revision}, ""
        index = 2 if ("cursor", "next-page") in params else 1
        path = f"sub/Model-0000{index}-of-00002.gguf"
        link = "https://huggingface.co/api/models/repo/tree/main?cursor=next-page" if index == 1 else ""
        return [{"type": "file", "path": path, "size": 100, "lfs": {"oid": str(index) * 64}}], link

    monkeypatch.setattr(huggingface_catalog, "_request_json", request)
    variant, = huggingface_catalog._describe(repo)["variants"]
    assert variant["size"] == 200
    assert [file["sha256"] for file in variant["_importFiles"]] == ["1" * 64, "2" * 64]
    assert calls[-1] == (f"/{repo}/tree/{revision}", [("recursive", "true"), ("cursor", "next-page")])


# Verify that an unknown operation and an unknown category id each fail with an explicit error.
def test_dispatch_rejects_unknown_operations_and_categories():
    response = downloads_bridge.dispatch({"operation": "teleport"})
    assert response["success"] is False
    assert "Unsupported downloads bridge operation" in response["error"]

    response = downloads_bridge.dispatch({"operation": "list_items", "categoryId": "npm"})
    assert response["success"] is False
    assert "Unsupported categoryId" in response["error"]


# Verify that the list_items operation delegates to the search loader and returns its items.
def test_dispatch_list_items_delegates_to_search_loader(monkeypatch):
    monkeypatch.setattr(ollama_inventory, "list_models", lambda: ())
    monkeypatch.setattr(
        downloads_bridge,
        "_load_search_payload",
        lambda query_text, filters, prefer_cached, force_refresh: (
            [{"resourceKey": "ollama:llama3.2"}],
            [],
            [],
        ),
    )

    response = downloads_bridge.dispatch(
        {
            "operation": "list_items",
            "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID,
            "queryText": "llama",
            "preferCached": True,
        }
    )

    assert response["success"] is True
    assert response["items"][0]["resourceKey"] == "ollama:llama3.2"
    assert response["filters"] == []


# Verify that the describe_item operation fails without a resource key and otherwise delegates to the
# detail loader.
def test_dispatch_describe_item_requires_resource_key(monkeypatch):
    response = downloads_bridge.dispatch(
        {"operation": "describe_item", "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID}
    )
    assert response["success"] is False
    assert "Missing resourceKey" in response["error"]

    monkeypatch.setattr(
        downloads_bridge,
        "_load_item_detail",
        lambda slug, prefer_cached, force_refresh: ({"resourceKey": f"ollama:{slug}"}, []),
    )
    response = downloads_bridge.dispatch(
        {
            "operation": "describe_item",
            "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID,
            "resourceKey": "ollama:llama3.2:3b",
        }
    )
    assert response["success"] is True
    assert response["itemDetail"]["resourceKey"] == "ollama:llama3.2"


# Verify that resolve_install and resolve_uninstall answer with the pull and remove manifests.
def test_dispatch_resolve_operations_produce_manifests():
    install = downloads_bridge.dispatch(
        {
            "operation": "resolve_install",
            "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID,
            "resourceKey": "ollama:llama3.2:3b",
        }
    )
    assert install["installManifest"]["actions"][0]["type"] == "ollama_pull"

    uninstall = downloads_bridge.dispatch(
        {
            "operation": "resolve_uninstall",
            "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID,
            "resourceKey": "ollama:llama3.2",
        }
    )
    assert uninstall["uninstallManifest"]["actions"][0]["type"] == "ollama_remove"


# Local catalog

# Verify that the downloaded toggle stays available offline only for the catalog with local models.
@pytest.mark.parametrize(("category_id", "has_models"), [
    (downloads_bridge.OLLAMA_CATEGORY_ID, False),
    (huggingface_catalog.CATEGORY_ID, True),
])
def test_downloaded_filter_requires_models_in_its_catalog(monkeypatch, category_id, has_models):
    # Fail both provider requests before a remote result is built.
    def offline(*args):
        raise requests.ConnectionError("Offline")

    monkeypatch.setattr(downloads_bridge, "_load_search_payload", offline)
    monkeypatch.setattr(huggingface_catalog, "list_items", offline)
    monkeypatch.setattr(ollama_inventory, "list_models", lambda: (
        ollama_inventory.LocalModel("hf.co/Author/Model:latest", "hf", "Author/Model", "latest", 123, ()),
    ))
    monkeypatch.setattr(downloads_bridge, "resolve_effective_locale_from_snapshot", lambda: "en")
    response = downloads_bridge.dispatch({"operation": "list_items", "categoryId": category_id})

    assert response["success"]
    assert response["filters"] == ([downloads_bridge._downloaded_filter(False)] if has_models else [])
    assert response["items"] == []


# Verify that the filter sees tags reported by the active runtime after a manual replacement.
def test_downloaded_filter_reads_the_active_runtime(monkeypatch):
    models = [
        {"name": "registry.ollama.ai/library/gemma3:4b", "capabilities": ["completion", "vision"]},
        {"name": "gemma3:12b"},
        {"model": "hf.co/Author/Model:Q4_K_M"},
        {"name": "hf.co/Author/Model:Q6_K"},
        {"name": "not-local:cloud", "remote_model": "cloud-model"},
    ]
    monkeypatch.setattr(ollama_inventory, "_runtime_port", lambda: 20003)
    monkeypatch.setattr(ollama_inventory, "_request", lambda port, endpoint: {"models": models})
    monkeypatch.setattr(huggingface_catalog, "_load_cached", lambda *args: (
        {"items": [{"resourceKey": "hf:Publisher/Online"}]}, [],
    ))
    query = {
        "operation": "list_items",
        "filters": [downloads_bridge.DOWNLOADED_FILTER_KEY],
        "preferCached": True,
    }

    ollama = downloads_bridge.dispatch({**query, "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID})
    hf = downloads_bridge.dispatch({
        **query, "categoryId": huggingface_catalog.CATEGORY_ID, "queryText": "author/model:q6_k",
    })
    assert [(item["title"], item["variantCount"]) for item in ollama["items"]] == [("gemma3", 2)]
    assert [tag["text"] for tag in ollama["items"][0]["tags"]] == ["vision"]
    assert [(item["provider"], item["variantCount"]) for item in hf["items"]] == [("Author", 2)]

    no_match = downloads_bridge.dispatch({
        **query, "categoryId": huggingface_catalog.CATEGORY_ID, "queryText": "missing",
    })
    assert no_match["items"] == []
    assert [entry["key"] for entry in no_match["filters"]] == [downloads_bridge.DOWNLOADED_FILTER_KEY]

    models[:] = [{"name": "qwen3:4b"}]
    refreshed = downloads_bridge.dispatch({**query, "categoryId": downloads_bridge.OLLAMA_CATEGORY_ID})
    assert [item["title"] for item in refreshed["items"]] == ["qwen3"]
    all_models = downloads_bridge.dispatch({
        **query, "categoryId": huggingface_catalog.CATEGORY_ID, "filters": [
            downloads_bridge.DOWNLOADED_FILTER_KEY, "sort:mostLikes", "capability:vision",
        ],
    })
    assert [item["resourceKey"] for item in all_models["items"]] == ["hf:Publisher/Online"]
    assert {entry["key"] for entry in all_models["filters"] if entry["selected"]} == {"sort:trending"}
    assert all(entry["key"] != downloads_bridge.DOWNLOADED_FILTER_KEY for entry in all_models["filters"])


# Verify that an HF alias maps to the original file and leaves the other variants and documents available.
def test_downloaded_hf_detail_keeps_original_variants_and_documents(monkeypatch):
    monkeypatch.setattr(ollama_inventory, "_runtime_port", lambda: 20003)
    monkeypatch.setattr(downloads_bridge, "resolve_effective_locale_from_snapshot", lambda: "en")
    reference = "huggingface.co/Author/Model:latest"

    # Return the weight digest stored behind the installed tag.
    def request(port, endpoint, *, model=None):
        if endpoint == "tags":
            return {"models": [{"name": reference}]}
        assert endpoint == "show" and model == reference
        return {"modelfile": f'FROM "C:\\Ollama Models\\blobs\\sha256-{"a" * 64}"\n'}

    monkeypatch.setattr(ollama_inventory, "_request", request)
    resource_key = "downloaded:hf:Author/Model"
    current_variant = "hf:Author/Model:Model-Q4_K_M.gguf"
    other_variant = "hf:Author/Model:Model-Q8_0.gguf"
    monkeypatch.setattr(
        huggingface_catalog,
        "_request_json",
        lambda *args: ({
            "id": "Author/Model",
            "siblings": [
                    {"rfilename": "Model-Q4_K_M.gguf", "size": 20, "lfs": {"sha256": "a" * 64}},
                    {"rfilename": "Model-Q8_0.gguf", "size": 40, "lfs": {"sha256": "b" * 64}},
                {"rfilename": "README.md"},
            ],
        }, None),
    )
    blocks = [{"id": "readme", "title": "README.md", "format": "markdown", "content": "Model documentation"}]
    monkeypatch.setattr(huggingface_catalog, "_document_blocks", lambda repo, revision, names: blocks)
    # Keep the upstream detail cache isolated from the installed module.
    monkeypatch.setattr(huggingface_catalog.downloads_cache, "read_json", lambda path: None)
    monkeypatch.setattr(huggingface_catalog.downloads_cache, "write_text", lambda path, value: None)
    response = downloads_bridge.dispatch({
        "operation": "describe_item",
        "categoryId": huggingface_catalog.CATEGORY_ID,
        "resourceKey": resource_key,
    })

    assert response["success"]
    detail = response["itemDetail"]
    alias = f"local:{reference}"
    assert detail["defaultVariantResourceKey"] == alias
    assert detail["blocks"] == blocks
    assert [variant["resourceKey"] for variant in detail["variants"]] == [current_variant, other_variant, alias]
    assert all(not variant["summary"] for variant in detail["variants"])
    assert "_blobDigest" not in detail["variants"][0]
    inventory = downloads_bridge.inventory_resources(ollama_inventory.list_models())
    assert inventory == {downloads_bridge.OLLAMA_CATEGORY_ID: [], huggingface_catalog.CATEGORY_ID: [alias]}
    removal = downloads_bridge.dispatch({
        "operation": "resolve_uninstall", "categoryId": huggingface_catalog.CATEGORY_ID, "resourceKey": alias,
    })
    assert removal["uninstallManifest"]["actions"][0]["model"] == reference


# Verify that the exact local variant stays visible and removable during an upstream outage.
def test_downloaded_detail_falls_back_to_the_actual_local_tag(monkeypatch):
    # Simulate the missing model page while Ollama still reports the tag.
    def offline(*args):
        raise requests.ConnectionError("Offline")

    monkeypatch.setattr(downloads_bridge, "_load_item_detail", offline)
    monkeypatch.setattr(ollama_inventory, "list_models", lambda: (
        ollama_inventory.LocalModel("my-model:custom", "ollama", "my-model", "custom", 123, ()),
    ))
    category_id = downloads_bridge.OLLAMA_CATEGORY_ID
    response = downloads_bridge.dispatch({
        "operation": "describe_item", "categoryId": category_id, "resourceKey": "downloaded:ollama:my-model",
    })
    variant = response["itemDetail"]["variants"][0]
    assert (variant["title"], variant["size"]) == ("custom", 123)
    assert variant["resourceKey"] == "ollama:my-model:custom"
    removal = downloads_bridge.dispatch({
        "operation": "resolve_uninstall", "categoryId": category_id, "resourceKey": variant["resourceKey"],
    })
    assert removal["uninstallManifest"]["actions"][0]["model"] == "my-model:custom"


# CLI contract

# Verify that run_cli answers one stdin request with one JSON response line and exit code 0.
def test_run_cli_answers_single_request(monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(json.dumps({"operation": "list_categories"}) + "\n")
    )

    exit_code = downloads_bridge.run_cli()

    assert exit_code == 0
    response = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert response["success"] is True
    assert [category["id"] for category in response["categories"]] == [
        downloads_bridge.OLLAMA_CATEGORY_ID, huggingface_catalog.CATEGORY_ID,
    ]


# Verify that run_cli reports an unsupported operation as a failed response with exit code 0 instead
# of crashing.
def test_run_cli_reports_errors_as_failed_response(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"operation": "nope"}) + "\n"))

    exit_code = downloads_bridge.run_cli()

    assert exit_code == 0
    response = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert response["success"] is False
    assert "Unsupported downloads bridge operation" in response["error"]


# Verify that empty and broken stdin read as an empty request and valid JSON stdin as the parsed
# document.
def test_read_request_tolerates_empty_and_broken_input(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert downloads_bridge._read_request() == {}

    monkeypatch.setattr(sys, "stdin", io.StringIO("{broken"))
    assert downloads_bridge._read_request() == {}

    monkeypatch.setattr(sys, "stdin", io.StringIO('{"operation": "list_categories"}'))
    assert downloads_bridge._read_request()["operation"] == "list_categories"
