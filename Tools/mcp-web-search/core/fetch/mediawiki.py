# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import asyncio
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

# Article URLs in every standard MediaWiki $wgArticlePath layout. Nothing here is site-specific:
# Fandom, wiki.gg, Miraheze, Wikimedia sister projects and self-hosted wikis all match one of them.
# The layouts, in order: /wiki/T and /ru/wiki/T, /w/T, /title/T (ArchWiki style), /index.php/T.
_WIKI_ARTICLE_PATHS = (
    re.compile(r"^(?P<prefix>/[a-z]{2,3}(?:-[a-z]{2,4})?)?/wiki/(?P<title>.+)$"),
    re.compile(r"^/w/(?!(?:index|api|load)\.php)(?P<title>[^/].*)$"),
    re.compile(r"^/title/(?P<title>.+)$"),
    re.compile(r"^(?P<prefix>(?:/[^/]+)*?)/index\.php/(?P<title>.+)$"),
)

# Base wiki URL -> working api.php; "" marks a host that turned out not to be MediaWiki, so a
# site that merely shares a URL shape costs one probe per process.
wiki_api_cache: dict[str, str] = {}


# Return (wiki base URL, page title) for a URL that looks like a MediaWiki article, or None.
# Wikipedia is excluded because it has its own dedicated API handler.
def wiki_article_target(url: str) -> tuple[str, str] | None:
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return None

    # Wikipedia gets its own reader and is not part of the generic MediaWiki path.
    if not host or host == "wikipedia.org" or host.endswith(".wikipedia.org"):
        return None
    root = f"{parsed.scheme or 'https'}://{host}"

    # Extract the title (and any language/path prefix) from the index.php query or a known layout.
    if parsed.path.endswith("/index.php"):
        raw_title = (parse_qs(parsed.query).get("title") or [""])[0]
        prefix = parsed.path.removesuffix("/index.php")
    else:
        for pattern in _WIKI_ARTICLE_PATHS:
            match = pattern.match(parsed.path)
            if match:
                raw_title = match.group("title")
                prefix = match.groupdict().get("prefix") or ""
                break
        else:
            return None
    title = unquote(raw_title).replace("_", " ").strip()
    if not title:
        return None
    return root + prefix, title


# Return the api.php URLs to probe for a wiki base URL, in order and without duplicates.
def wiki_api_candidates(base: str) -> list[str]:
    parts = urlsplit(base)
    root = f"{parts.scheme}://{parts.hostname}"

    # The two layouts MediaWiki installs use: api.php beside the article prefix
    # (Fandom, wiki.gg, /ru/ language wikis) or under /w/ (Wikimedia, Miraheze).
    return list(dict.fromkeys([f"{base}/api.php", f"{root}/w/api.php"]))


# Return whether a decoded JSON payload proves the endpoint is a MediaWiki Action API.
def is_mediawiki_api_payload(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    return isinstance(payload.get("parse"), dict) or isinstance(payload.get("error"), dict)


# Request one candidate api.php URL; return (url, payload, answered) where answered means any response.
async def _probe_mediawiki_api(
    client: Any, api_url: str, params: dict[str, str]
) -> tuple[str, dict[str, Any], bool]:
    try:
        response = await client.get(api_url, params=params)
    except Exception:  # noqa: BLE001 — a failed probe just means this candidate cannot serve the page
        return api_url, {}, False
    payload: Any = None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    return api_url, payload if isinstance(payload, dict) else {}, True


# Query the MediaWiki parse API for one page and return the decoded payload, or {} when none answers.
# The working api.php is discovered once per wiki base URL and cached in wiki_api_cache.
async def fetch_mediawiki_parse(
    base: str,
    title: str,
    *,
    timeout: float,
    section: str = "",
) -> dict[str, Any]:
    import httpx

    known = wiki_api_cache.get(base)
    if known == "":
        return {}

    # Parse the page into rendered HTML; utf8 keeps the title and links in readable form.
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "redirects": "1",
        "disablelimitreport": "1",
        "format": "json",
        "formatversion": "2",
        "utf8": "1",
    }
    if section:
        params["section"] = str(section)

    candidates = [known] if known else wiki_api_candidates(base)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            results = await asyncio.gather(
                *[_probe_mediawiki_api(client, api_url, params) for api_url in candidates]
            )
    except Exception:  # noqa: BLE001 — API discovery is optional and falls back to the generic reader
        return {}

    answered = False
    for api_url, payload, responded in results:
        answered = answered or responded
        if is_mediawiki_api_payload(payload):
            wiki_api_cache[base] = api_url
            return payload

    # Cache a negative verdict only when the host answered; a network outage must not hide the
    # wiki from later reads for the rest of the process lifetime.
    if answered:
        wiki_api_cache[base] = ""
    return {}
