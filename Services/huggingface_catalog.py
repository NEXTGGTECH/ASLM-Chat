# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Any
from urllib.parse import parse_qs, quote, urljoin, urlsplit

import requests

# Catalog identity and the cache shared by the read-only bridge subprocesses.
HUB_URL = "https://huggingface.co"
CATEGORY_ID = "ollama-huggingface"
CATEGORY = {
    "id": CATEGORY_ID,
    "title": "ASLM Chat - Ollama (HF)",
    "groupKey": CATEGORY_ID,
    "targetRef": "ollama_models",
    "sortOrder": 20,
}
CACHE_DIR = Path(__file__).resolve().parent.parent / "Data" / "downloads_bridge_cache" / "huggingface"
CACHE_SCHEMA_VERSION = 5
SEARCH_LIMIT = 50
REQUEST_TIMEOUT = (3, 10)

# Overfetch when matching capabilities locally, within the host's bridge timeout.
FILTERED_PAGE_SIZE = 100
FILTERED_MAX_PAGES = 5
FILTERED_SEARCH_SECONDS = 12
SORT_OPTIONS = {
    "trending": ("Trending", "trendingScore"),
    "mostLikes": ("Most likes", "likes"),
    "mostDownloads": ("Most downloads", "downloads"),
}

# Ollama accepts up to 80 ASCII characters per namespace, model name and tag. The tag is the GGUF filename.
REPO_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,79}/[A-Za-z0-9_][A-Za-z0-9._-]{0,79}")
GGUF_FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,74}\.gguf", re.IGNORECASE | re.ASCII)
SIDECAR_OR_SHARD = re.compile(
    r"(?:^|[._-])(?:mmproj|imatrix)(?:[._-]|$)|^(?:adapter_model|lora_adapter)(?:[._-]|$)|-\d+-of-\d+$"
)
DEFAULT_QUANTIZATION = re.compile(r"(?:^|[._-])q4_k_m$")

# Mirror the document names and extensions accepted by the ASLM module information page.
DOCUMENT_NAMES = (
    "README", "LICENSE", "LICENCE", "NOTICE", "COPYING", "COPYRIGHT", "AUTHORS", "CONTRIBUTORS",
    "CHANGELOG", "HISTORY", "CONTRIBUTING", "CODE_OF_CONDUCT", "SECURITY", "SUPPORT",
)
MARKDOWN_EXTENSIONS = {".md", ".markdown"}
DOCUMENT_EXTENSIONS = MARKDOWN_EXTENSIONS | {".txt", ""}
MAX_DOCUMENT_BYTES = 1024 * 1024
MAX_DOCUMENT_PAYLOAD_CHARS = 1_500_000
DOCUMENT_LOAD_SECONDS = 8

# Map advertised tasks and tags onto the capabilities already used by the downloads page.
CAPABILITY_TAGS = {
    "vision": {"vision", "image-text-to-text", "image-to-text"},
    "tools": {"tools", "tool-use", "tool-calling", "function-calling"},
    "thinking": {"thinking", "reasoning", "text-reasoning"},
    "embedding": {"embedding", "embeddings", "feature-extraction", "sentence-similarity"},
}
FILTERABLE_CAPABILITIES = ("vision", "tools", "thinking")
TOOLS_TEMPLATE = re.compile(r"{%-?\s*(?:if|elif|for)\s+[^%]*\b(?:tools|tool_calls)\b|<tool_call>")
THINKING_TEMPLATE = re.compile(r"<think>|\b(?:enable_thinking|reasoning_content)\b|<\|channel\|>analysis")


# Hub requests and cache

# Fetch a listing or model record and return the Hub's continuation link when it is present.
def _request_json(
    path: str,
    params: list[tuple[str, str]],
    response_type: type,
    timeout: tuple[float, float] = REQUEST_TIMEOUT,
) -> tuple[Any, str]:
    response = requests.get(
        f"{HUB_URL}/api/models{path}",
        params=params,
        timeout=timeout,
        headers={"User-Agent": "ASLM-Chat Downloads Bridge", "Accept": "application/json"},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, response_type):
        raise requests.RequestException("Unexpected response from Hugging Face")
    return payload, response.links.get("next", {}).get("url", "")


# Publish a complete cache file even if two bridge requests refresh the same key concurrently.
def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


# Serve cached data on request and fall back to it after transient network or service errors.
def _load_cached(
    key: str,
    fetch: Callable[[], dict[str, Any]],
    prefer_cached: bool,
) -> tuple[dict[str, Any], list[str]]:
    # Keep search results and model details in distinct files regardless of the query text.
    digest = hashlib.sha256(f"{CACHE_SCHEMA_VERSION}:{key}".encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"{digest}.json"
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict):
            cached = None
    except (OSError, ValueError):
        # A missing or unreadable cache can be replaced by a successful refresh.
        cached = None

    if prefer_cached and cached is not None:
        return cached, []

    # Treat a valid empty result as fresh data. Authorization and not-found errors are definitive.
    try:
        payload = fetch()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        if cached is None or (status is not None and 400 <= status < 500 and status not in {408, 429}):
            raise
        return cached, [f"Using cached Hugging Face data: {exc}"]

    try:
        _write_cache(path, payload)
    except OSError as exc:
        # The live response is usable even if it cannot be saved for another request.
        return payload, [f"Could not cache Hugging Face data: {exc}"]
    return payload, []


# Catalog mapping

# Return the canonical repository ID of a model exposed to anonymous users.
def _public_repo_id(record: dict[str, Any]) -> str:
    repo = record.get("id")
    if record.get("private") or record.get("gated") or record.get("disabled"):
        return ""
    return repo if isinstance(repo, str) and REPO_ID.fullmatch(repo) else ""


# Format decimal counts using a compact suffix and optional whole-unit rounding.
def compact_count(count: int, *, whole: bool = False) -> str:
    if count < 1000:
        return str(count)
    amount = count / 1000
    precision = 0 if whole else 1
    limit = 999.5 if whole else 999.95
    for suffix in "KMB":
        if amount < limit:
            break
        amount /= 1000
    else:
        suffix = "T"
    return f"{amount:.{precision}f}".removesuffix(".0") + suffix


# Return supported feature labels from the Hub's metadata and the GGUF chat template.
def _model_features(record: dict[str, Any], card: dict[str, Any], gguf: dict[str, Any]) -> list[dict[str, Any]]:
    signals = {
        tag.lower().replace("_", "-")
        for values in (record.get("tags"), card.get("tags"))
        if isinstance(values, list)
        for tag in values if isinstance(tag, str)
    }
    task = record.get("pipeline_tag") or card.get("pipeline_tag")
    if isinstance(task, str):
        signals.add(task.lower())

    # Several popular GGUF publishers expose tool use and reasoning only through the template.
    template = gguf.get("chat_template")
    if isinstance(template, str):
        if TOOLS_TEMPLATE.search(template):
            signals.add("tools")
        if THINKING_TEMPLATE.search(template):
            signals.add("thinking")

    return [
        {"text": feature, "showInCatalog": True, **({"icon": feature} if feature != "embedding" else {})}
        for feature, aliases in CAPABILITY_TAGS.items() if not signals.isdisjoint(aliases)
    ]


# Build the display fields shared by a search result and its detail view.
def _model_card(repo: str, record: dict[str, Any]) -> dict[str, Any]:
    owner, name = repo.split("/")
    author = record.get("author")
    card = record.get("cardData")
    card = card if isinstance(card, dict) else {}
    gguf = record.get("gguf")
    gguf = gguf if isinstance(gguf, dict) else {}

    # The catalog subtitle uses the repository author as the model provider.
    provider = author.strip() if isinstance(author, str) and author.strip() else owner
    details = []
    downloads = record.get("downloads")
    if type(downloads) is int and downloads >= 0:
        details.append({"text": f"{compact_count(downloads)} downloads", "icon": "downloads"})
    updated = record.get("lastModified")
    if isinstance(updated, str) and re.match(r"\d{4}-\d{2}-\d{2}T", updated):
        details.append({"text": updated, "icon": "update"})

    # Display the model context length and license from the Hub metadata.
    context = gguf.get("context_length")
    if type(context) is int and context > 0:
        details.append({"text": str(context), "labelKey": "parameters.num_ctx.label"})
    license_id = card.get("license_name") or card.get("license")
    if not license_id and isinstance(record.get("tags"), list):
        license_id = next(
            (tag.removeprefix("license:") for tag in record["tags"] if isinstance(tag, str) and tag.startswith("license:")),
            "",
        )
    if isinstance(license_id, str) and license_id:
        details.append({"text": license_id})
    tags = _model_features(record, card, gguf)
    parameters = gguf.get("total")
    if type(parameters) is int and parameters > 0:
        tags.append({"text": compact_count(parameters)})

    return {
        "resourceKey": f"hf:{repo}",
        "categoryId": CATEGORY_ID,
        "groupKey": CATEGORY_ID,
        "title": name,
        "provider": provider,
        "homepageUrl": f"{HUB_URL}/{repo}",
        "details": details,
        "tags": tags,
    }


# Return whether a filename can be installed as one complete GGUF model.
def _is_model_file(filename: str) -> bool:
    return bool(GGUF_FILE.fullmatch(filename)) and not SIDECAR_OR_SHARD.search(filename[:-5].lower())


# Resolve the family and optional file from a key produced by the Hugging Face catalog.
def _parse_resource_key(resource_key: str) -> tuple[str, str]:
    kind, _, suffix = resource_key.partition(":")
    repo, separator, filename = suffix.partition(":")
    if kind != "hf" or not REPO_ID.fullmatch(repo) or (separator and not _is_model_file(filename)):
        raise ValueError("Invalid Hugging Face resourceKey")
    return repo, filename


# Search GGUF repositories and keep the Hub's ranking when matching selected capabilities.
def _search(query: str, sort_field: str, capabilities: tuple[str, ...]) -> dict[str, Any]:
    page_size = FILTERED_PAGE_SIZE if capabilities else SEARCH_LIMIT
    max_pages = FILTERED_MAX_PAGES if capabilities else 1
    params = [
        ("apps", "ollama"),
        ("filter", "gguf"),
        ("gated", "false"),
        ("sort", sort_field),
        ("direction", "-1"),
        ("limit", str(page_size)),
        *(("expand[]", field) for field in (
            "author", "lastModified", "downloads", "tags", "pipeline_tag", "gguf", "private", "gated", "disabled",
        )),
    ]
    if query:
        params.append(("search", query))

    # Cap pagination and keep the network requests on the known Hub endpoint.
    deadline = monotonic() + FILTERED_SEARCH_SECONDS
    cursor = ""
    items: dict[str, dict[str, Any]] = {}
    required = set(capabilities)
    for _ in range(max_pages):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        page_params = [*params, ("cursor", cursor)] if cursor else params
        timeout = (min(REQUEST_TIMEOUT[0], remaining), min(REQUEST_TIMEOUT[1], remaining))
        records, next_link = _request_json("", page_params, list, timeout)
        for record in records:
            repo = _public_repo_id(record) if isinstance(record, dict) else ""
            if not repo or repo in items:
                continue
            item = _model_card(repo, record)
            if required and not required.issubset(tag["text"] for tag in item["tags"]):
                continue
            items[repo] = {**item, "sortOrder": len(items)}
            if len(items) == SEARCH_LIMIT:
                return {"items": list(items.values())}

        # Continue from the Hub's cursor without requesting individual model records.
        next_cursor = parse_qs(urlsplit(next_link).query).get("cursor", [""])[0]
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return {"items": list(items.values())}


# Fetch the repository metadata and present each standalone GGUF as a selectable variant.
def _describe(repo: str) -> dict[str, Any]:
    record, _ = _request_json(f"/{repo}", [("blobs", "true")], dict)
    if _public_repo_id(record).casefold() != repo.casefold():
        raise ValueError("Hugging Face model is unavailable for public download")

    # The file metadata is included with the model record, including the byte count for LFS files.
    files = record.get("siblings")
    if not isinstance(files, list):
        raise requests.RequestException("Missing Hugging Face model files")
    revision = record.get("sha")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        revision = "main"
    variants = []
    for entry in files:
        filename = entry.get("rfilename") if isinstance(entry, dict) else None
        if not isinstance(filename, str) or not _is_model_file(filename):
            continue
        size = entry.get("size")
        has_size = type(size) is int and 0 <= size <= (1 << 63) - 1
        variants.append({
            "resourceKey": f"hf:{repo}:{filename}",
            "title": filename[:-5],
            "size": size if has_size else 0,
            "hasSize": has_size,
            "homepageUrl": f"{HUB_URL}/{repo}/blob/{revision}/{filename}",
            "sortOrder": len(variants),
        })

    # Prefer the same quantization as the Hub's Ollama integration when it is offered.
    default = next(
        (variant for variant in variants if DEFAULT_QUANTIZATION.search(variant["title"].lower())),
        variants[0] if variants else None,
    )
    return {
        **_model_card(repo, record),
        "variants": variants,
        "defaultVariantResourceKey": default["resourceKey"] if default else "",
        "_revision": revision,
        "_documents": _document_names(files),
    }


# Repository documents

# List conventional root files in the same order as the module information view.
def _document_names(files: list[Any]) -> list[str]:
    names: dict[str, int] = {}
    for entry in files:
        if not isinstance(entry, dict):
            continue
        name, size = entry.get("rfilename"), entry.get("size")
        if not isinstance(name, str) or any(sep in name for sep in ("/", "\\", ":")):
            continue
        if type(size) is not int or not 0 < size <= MAX_DOCUMENT_BYTES:
            continue
        path = PurePosixPath(name)
        stem = path.stem.upper()
        if path.suffix.casefold() in DOCUMENT_EXTENSIONS and stem in DOCUMENT_NAMES:
            names[name] = DOCUMENT_NAMES.index(stem)
    return sorted(names, key=lambda name: (names[name], name.casefold(), name))


# Read one document with a byte limit and a shared deadline for this model's document requests.
def _read_document(repo: str, revision: str, name: str, deadline: float) -> dict[str, str]:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise requests.Timeout("Hugging Face document request timed out")
    with requests.get(
        f"{HUB_URL}/{repo}/resolve/{revision}/{quote(name, safe='')}",
        stream=True,
        timeout=(min(2, remaining), min(2, remaining)),
    ) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(chunk_size=8192):
            if monotonic() >= deadline:
                raise requests.Timeout("Hugging Face document request timed out")
            if len(data) + len(chunk) > MAX_DOCUMENT_BYTES:
                raise ValueError("Hugging Face document exceeds the preview limit")
            data.extend(chunk)
    text = data.decode("utf-8-sig", errors="replace")
    if "\x00" in text:
        raise ValueError("Hugging Face document is not a text file")
    return {"text": text}


# Render Markdown and resolve repository-relative links before handing the document to ASLM's preview.
def _render_markdown(text: str, root_url: str, asset_url: str) -> str:
    from bs4 import BeautifulSoup, NavigableString
    from markdown import markdown

    fragment = BeautifulSoup(markdown(text, extensions=["fenced_code", "tables", "sane_lists", "md_in_html"]),
                             "html.parser")

    # Model cards can put Markdown badges inside raw HTML without opting in to Markdown parsing.
    for node in fragment.find_all(string=re.compile(r"\[!\[")):
        if type(node) is not NavigableString or node.parent.name not in {
            "div", "p", "span", "center", "section", "td", "th",
        }:
            continue
        if node.find_parent(["a", "pre", "code", "script", "style", "textarea"]):
            continue
        inline = BeautifulSoup(markdown(node.output_ready().strip()), "html.parser")
        if inline.p is not None and inline.p.select_one("a > img"):
            inline.p.unwrap()
            node.replace_with(*list(inline.contents))

    for element in fragment.select("script, iframe, object, embed, link, meta, base, form"):
        element.decompose()

    # HTML in model cards often references media alongside the README or elsewhere on the Hub.
    for element in fragment.select("[href], [src], [srcset]"):
        element.attrs.pop("srcset", None)
        for attribute, base in (("href", root_url), ("src", asset_url)):
            value = element.get(attribute)
            if not isinstance(value, str):
                continue
            if attribute == "href" and value.startswith("#"):
                continue
            try:
                url = urljoin(base, value)
                if urlsplit(url).scheme in {"http", "https"}:
                    element[attribute] = url
                    continue
            except ValueError:
                # Drop an invalid target while leaving the rest of the model card usable.
                pass
            del element[attribute]
    return fragment.decode_contents()


# Build a bridge block for a repository document, reusing cached text for immutable revisions.
def _document_block(repo: str, revision: str, deadline: float, name: str) -> dict[str, Any] | None:
    try:
        payload, _ = _load_cached(
            f"document:{repo}:{revision}:{name}", lambda: _read_document(repo, revision, name, deadline),
            prefer_cached=revision != "main",
        )
    except (requests.RequestException, ValueError):
        # A document can be unavailable independently of the model's metadata and other files.
        return None

    text = payload.get("text", "").strip()
    path = PurePosixPath(name)
    if path.stem.casefold() == "readme" and path.suffix.casefold() in MARKDOWN_EXTENSIONS:
        # The model card's YAML is already represented by the Hub metadata.
        text = re.sub(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|$)", "", text, count=1, flags=re.DOTALL).strip()
    if not text:
        return None
    root_url = f"{HUB_URL}/{repo}/blob/{revision}/"
    is_markdown = path.suffix.casefold() in MARKDOWN_EXTENSIONS
    return {
        "id": name,
        "title": name,
        "format": "html" if is_markdown else "text",
        "content": _render_markdown(text, root_url, f"{HUB_URL}/{repo}/resolve/{revision}/") if is_markdown else text,
        "sourceUrl": root_url + quote(name, safe=""),
    }


# Fetch optional documents together and keep the JSON response within ASLM's bridge output limit.
def _document_blocks(repo: str, revision: str, names: list[str]) -> list[dict[str, Any]]:
    if not names:
        return []
    load = partial(_document_block, repo, revision, monotonic() + DOCUMENT_LOAD_SECONDS)
    blocks = []
    remaining = MAX_DOCUMENT_PAYLOAD_CHARS
    with ThreadPoolExecutor(max_workers=min(4, len(names))) as executor:
        for index, block in enumerate(executor.map(load, names)):
            if block is None:
                continue
            block["sortOrder"] = index
            size = len(json.dumps(block))
            if size <= remaining:
                blocks.append(block)
                remaining -= size
    return blocks


# Bridge operations

# Return a bounded search result with the selected sort and capabilities reflected in the filters.
def list_items(query: str, filter_keys: list[str], prefer_cached: bool) -> dict[str, Any]:
    sort_key = next((key for key in SORT_OPTIONS if f"sort:{key}" in filter_keys), "trending")
    capabilities = tuple(key for key in FILTERABLE_CAPABILITIES if f"capability:{key}" in filter_keys)
    payload, warnings = _load_cached(
        f"search:{sort_key}:{','.join(capabilities)}:{query}",
        lambda: _search(query, SORT_OPTIONS[sort_key][1], capabilities),
        prefer_cached,
    )

    # Keep one selected sort and let the host toggle each selected capability independently.
    filters = [
        {
            "key": f"sort:{key}",
            "title": title,
            "kind": "sort",
            "selected": key == sort_key,
            "sortOrder": index,
        }
        for index, (key, (title, _)) in enumerate(SORT_OPTIONS.items())
    ]
    filters.extend(
        {
            "key": f"capability:{key}",
            "title": key.title(),
            "kind": "capability",
            "selected": key in capabilities,
            "sortOrder": len(SORT_OPTIONS) + index,
        }
        for index, key in enumerate(FILTERABLE_CAPABILITIES)
    )
    return {"items": payload.get("items", []), "filters": filters, "warnings": warnings}


# Return details for the family even when the selection refers to a particular file.
def describe_item(resource_key: str, prefer_cached: bool) -> dict[str, Any]:
    repo, _ = _parse_resource_key(resource_key)
    detail, warnings = _load_cached(f"detail:{repo}", lambda: _describe(repo), prefer_cached)
    names = detail.pop("_documents", [])
    revision = detail.pop("_revision", "main")
    detail["blocks"] = _document_blocks(repo, revision, names)
    return {"item_detail": detail, "warnings": warnings}


# Use the exact same Ollama reference for pulling and removing a selected GGUF variant.
def build_manifest(resource_key: str, *, uninstall: bool) -> dict[str, Any]:
    repo, filename = _parse_resource_key(resource_key)
    if not filename:
        raise ValueError("Select a Hugging Face GGUF variant")
    model = f"hf.co/{repo}:{filename}"
    return {
        "resourceKey": resource_key,
        "categoryId": CATEGORY_ID,
        "title": filename[:-5],
        "targetRef": CATEGORY["targetRef"],
        "actions": [{
            "type": "ollama_remove" if uninstall else "ollama_pull",
            "title": f"Remove {model}" if uninstall else f"Pull {model} from Hugging Face",
            "engineId": "ollama-service",
            "targetRef": CATEGORY["targetRef"],
            "model": model,
        }],
    }
