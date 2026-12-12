# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Any
from urllib.parse import parse_qs, quote, urljoin, urlsplit

import requests

from Services import downloads_cache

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

# Direct pulls use the GGUF filename as the Ollama tag. Imported weights have a separate, stable tag.
REPO_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,79}/[A-Za-z0-9_][A-Za-z0-9._-]{0,79}")
GGUF_FILE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,74}\.gguf", re.IGNORECASE | re.ASCII)
GGUF_PATH = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9._-]*/)*[A-Za-z0-9_][A-Za-z0-9._-]*\.gguf", re.IGNORECASE)
SIDECAR = re.compile(
    r"(?:^|[./_-])(?:mmproj|imatrix|lora|adapter|mtp|draft|dflash\d*)(?:[./_-]|$)|"
    r"(?:^|/)adapter_model[._-]",
    re.IGNORECASE | re.ASCII,
)
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE | re.ASCII)
SHARD_SUFFIX = re.compile(r"-\d+-of-\d+\.gguf$", re.IGNORECASE | re.ASCII)
LEGACY_SIDECAR = re.compile(r"(?:^|[._-])(?:mmproj|imatrix)(?:[._-]|$)|^(?:adapter_model|lora_adapter)(?:[._-]|$)")
IMPORT_TAG_PREFIX = "aslm-gguf-"
IMPORT_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,31}-[a-f0-9]{24}")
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


# Serve fresh cached data on request and fall back to it after transient network or service errors.
def _load_cached(
    key: str,
    fetch: Callable[[], dict[str, Any]],
    prefer_cached: bool,
) -> tuple[dict[str, Any], list[str]]:
    # Keep search results and model details in distinct files regardless of the query text.
    digest = hashlib.sha256(f"{CACHE_SCHEMA_VERSION}:{key}".encode("utf-8")).hexdigest()
    path = CACHE_DIR / f"{digest}.json"
    cached = downloads_cache.read_json(path)

    if prefer_cached and cached is not None:
        return cached, []

    # Treat a valid empty result as fresh data. Authorization and not-found errors are definitive.
    try:
        payload = fetch()
    except requests.RequestException as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status is not None and 400 <= status < 500 and status not in {408, 429}:
            raise
        cached = downloads_cache.read_json(path)
        if cached is None:
            raise
        return cached, [f"Using cached Hugging Face data: {exc}"]

    try:
        downloads_cache.write_text(path, json.dumps(payload, ensure_ascii=False))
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


# Recognize the original filename-based keys, including tags recorded by earlier versions.
def is_model_file(filename: str) -> bool:
    return bool(GGUF_FILE.fullmatch(filename)) and not (
        LEGACY_SIDECAR.search(filename[:-5].lower()) or SHARD_SUFFIX.search(filename)
    )


# Resolve the family and optional file from a key produced by the Hugging Face catalog.
def _parse_resource_key(resource_key: str) -> tuple[str, str]:
    kind, _, suffix = resource_key.partition(":")
    repo, separator, filename = suffix.partition(":")
    imported = filename.removeprefix("import:")
    if kind != "hf" or not REPO_ID.fullmatch(repo) or (
        separator and not is_model_file(filename) and not (filename != imported and IMPORT_ID.fullmatch(imported))
    ):
        raise ValueError("Invalid Hugging Face resourceKey")
    return repo, filename


# Recover the stable resource key from a model name written to Ollama by an import.
def imported_resource_key(repo: str, tag: str) -> str:
    identifier = tag.removeprefix(IMPORT_TAG_PREFIX)
    if identifier == tag or not IMPORT_ID.fullmatch(identifier):
        return ""
    return f"hf:{repo}:import:{identifier}"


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


# Read paginated file metadata only when the model record lacks a complete file listing.
def _repository_files(repo: str, revision: str, siblings: Any) -> list[Any]:
    if isinstance(siblings, list) and len(siblings) < 1000:
        weights = [
            _file_metadata(entry) for entry in siblings
            if isinstance(entry, dict) and str(entry.get("rfilename", "")).lower().endswith(".gguf")
        ]
        if weights and all(file["sha256"] and file["size"] for file in weights):
            return siblings
    files = []
    cursor = ""
    seen_cursors = set()
    deadline = monotonic() + 10
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise requests.Timeout("Hugging Face repository file listing timed out")
        params = [("recursive", "true")]
        if cursor:
            params.append(("cursor", cursor))
        page, next_link = _request_json(
            f"/{repo}/tree/{revision}", params, list, (min(3, remaining), remaining)
        )
        files.extend(
            {**entry, "rfilename": entry.get("path")} for entry in page
            if isinstance(entry, dict) and entry.get("type") == "file"
        )
        if not next_link:
            return files
        cursor = parse_qs(urlsplit(next_link).query).get("cursor", [""])[0]
        if not cursor or cursor in seen_cursors:
            raise requests.RequestException("Invalid Hugging Face repository continuation")
        seen_cursors.add(cursor)


# Return the metadata needed to download and verify one component during import.
def _file_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    lfs = entry.get("lfs")
    lfs = lfs if isinstance(lfs, dict) else {}
    size = entry.get("size") or lfs.get("size")
    digest = lfs.get("sha256") or lfs.get("oid")
    return {
        "path": entry["rfilename"],
        "size": size if type(size) is int and 0 < size <= (1 << 63) - 1 else 0,
        "sha256": digest.lower() if isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{64}", digest) else "",
    }


# Pick a single conventional vision projector from the nearest directory that supplies one.
def _projector_for(path: str, projectors: list[dict[str, Any]]) -> dict[str, Any] | None:
    folder = PurePosixPath(path).parent
    for location in (folder, *folder.parents):
        nearby = [file for file in projectors if PurePosixPath(file["path"]).parent == location]
        if len(nearby) <= 1:
            if nearby:
                return nearby[0]
            continue
        for precision in ("f16", "bf16", "f32"):
            matches = [
                file for file in nearby
                if re.search(rf"(?:^|[._-]){precision}$", PurePosixPath(file["path"]).stem, re.IGNORECASE)
            ]
            if len(matches) == 1:
                return matches[0]
        return None
    return None


# Use one variant for each complete GGUF and one for each complete set of GGUF shards.
def _model_variants(repo: str, revision: str, files: list[Any], vision: bool) -> list[dict[str, Any]]:
    models: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
    projectors = []
    standalone = []
    for entry in files:
        path = entry.get("rfilename") if isinstance(entry, dict) else None
        if not isinstance(path, str) or not GGUF_PATH.fullmatch(path):
            continue
        file = _file_metadata(entry)
        if SIDECAR.search(path):
            if vision and file["sha256"] and file["size"] and re.search(
                r"(?:^|[._-])mmproj(?:[._-]|$)", PurePosixPath(path).name, re.IGNORECASE
            ):
                projectors.append(file)
            continue
        match = SHARD.fullmatch(path)
        if match:
            stem, number, count = match.groups()
            models.setdefault(stem, []).append((int(number), int(count), file))
        elif not SHARD_SUFFIX.search(path):
            standalone.append((path[:-5], [file]))

    # Validate that all shard indexes use one declared count and are present exactly once.
    complete = standalone
    for stem, parts in models.items():
        count = parts[0][1]
        if len(parts) != count or count < 2:
            continue
        parts.sort(key=lambda part: part[0])
        if all(number == index and declared == count for index, (number, declared, _) in enumerate(parts, 1)):
            complete.append((stem, [file for _, _, file in parts]))

    # Preserve the existing resource keys for files that can be pulled by their root filename.
    variants = []
    for stem, components in sorted(complete, key=lambda variant: variant[0].casefold()):
        first = components[0]
        direct_pull = len(components) == 1 and is_model_file(first["path"])
        identifier = first["path"]
        import_files = []
        if not direct_pull:
            if any(not file["sha256"] or not file["size"] for file in components):
                continue
            label = PurePosixPath(stem).name.lower()
            digest = hashlib.sha256(f"{len(components) > 1}:{stem}".encode("utf-8")).hexdigest()
            slug = label[-32:].lstrip("._-") or "model"
            identifier = f"import:{slug}-{digest[:24]}"
            import_files = [*components]
            if projector := _projector_for(first["path"], projectors):
                import_files.append(projector)
        size = sum(file["size"] for file in (import_files or components))
        if size > (1 << 63) - 1:
            continue
        variants.append({
            "resourceKey": f"hf:{repo}:{identifier}",
            "title": PurePosixPath(stem).name,
            "size": size,
            "hasSize": size > 0,
            "homepageUrl": f'{HUB_URL}/{repo}/blob/{revision}/{quote(first["path"])}',
            "sortOrder": len(variants),
            "_blobDigest": first["sha256"] if direct_pull else "",
            "_importFiles": import_files,
        })
    return variants


# Fetch the model card and group repository files into selectable variants at the same revision.
def _describe(repo: str) -> dict[str, Any]:
    record, _ = _request_json(f"/{repo}", [("blobs", "true")], dict)
    if _public_repo_id(record).casefold() != repo.casefold():
        raise ValueError("Hugging Face model is unavailable for public download")
    revision = record.get("sha")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        revision = "main"
    files = _repository_files(repo, revision, record.get("siblings"))
    card = _model_card(repo, record)
    variants = _model_variants(repo, revision, files, any(tag["text"] == "vision" for tag in card["tags"]))

    # Prefer the same quantization as the Hub's Ollama integration when it is offered.
    default = next(
        (variant for variant in variants if DEFAULT_QUANTIZATION.search(variant["title"].lower())),
        variants[0] if variants else None,
    )
    return {
        **card,
        "variants": variants,
        "allowImplicitVariant": False,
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


# Build a bridge block for a repository document, reusing fresh cached text for immutable revisions.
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
    detail, warnings = _load_cached(f"detail:gguf:{repo}", lambda: _describe(repo), prefer_cached)
    names = detail.pop("_documents", [])
    revision = detail.pop("_revision", "main")
    detail["blocks"] = _document_blocks(repo, revision, names)
    return {"item_detail": detail, "warnings": warnings}


# Build a pull or import for a real variant and use the exact same Ollama name for removal.
def build_manifest(resource_key: str, *, uninstall: bool, prefer_cached: bool = True) -> dict[str, Any]:
    repo, filename = _parse_resource_key(resource_key)
    if not filename:
        raise ValueError("Select a Hugging Face GGUF variant")
    imported = filename.startswith("import:")
    if not imported and not uninstall and SIDECAR.search(filename):
        raise ValueError("The selected GGUF is not a standalone model")
    tag = IMPORT_TAG_PREFIX + filename.removeprefix("import:") if imported else filename
    model = f"hf.co/{repo}:{tag}"
    title = filename[:-5] if not imported else tag
    action_type = "ollama_remove" if uninstall else "ollama_import" if imported else "ollama_pull"
    action = {
        "type": action_type,
        "title": f"Remove {model}" if uninstall else f"Pull {model} from Hugging Face",
        "engineId": "ollama-service",
        "targetRef": CATEGORY["targetRef"],
        "model": model,
    }
    if imported and not uninstall:
        detail, _ = _load_cached(f"detail:gguf:{repo}", lambda: _describe(repo), prefer_cached)
        variant = next((entry for entry in detail["variants"] if entry["resourceKey"] == resource_key), None)
        if variant is None or not variant.get("_importFiles"):
            raise ValueError("The selected GGUF files are no longer available")
        title = variant["title"]
        revision = detail["_revision"]
        action["title"] = f"Import {title} into Ollama"
        action["files"] = [
            {
                "name": PurePosixPath(file["path"]).name,
                "url": f'{HUB_URL}/{repo}/resolve/{revision}/{quote(file["path"])}',
                "sha256": file["sha256"],
                "size": file["size"],
            }
            for file in variant["_importFiles"]
        ]
    return {
        "resourceKey": resource_key,
        "categoryId": CATEGORY_ID,
        "title": title,
        "targetRef": CATEGORY["targetRef"],
        "actions": [action],
    }
