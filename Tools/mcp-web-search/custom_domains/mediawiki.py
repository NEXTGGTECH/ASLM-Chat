# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

from typing import Any

from core.extract.json_content import wrap_extracted_document
from core.extract.mediawiki import mediawiki_html_to_markdown
from core.fetch.mediawiki import fetch_mediawiki_parse, wiki_article_target
from custom_domains.base import SCOPE_READ_PAGE, FetchContext, PageResult


# Return the rendered article HTML of a MediaWiki parse payload; formatversion 1 wraps it in {"*": ...}.
def _parse_html(parse_data: dict[str, Any]) -> str:
    value = parse_data.get("text")
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("*"), str):
        return value["*"]
    return ""


# Handler for MediaWiki article URLs on any wiki host; the API probe confirms the site before use.
class MediaWikiHandler:
    name = "mediawiki"
    fallback_to_generic = True
    scope = SCOPE_READ_PAGE

    # Return True when the URL identifies a MediaWiki article outside Wikipedia.
    def matches(self, url: str) -> bool:
        return wiki_article_target(url) is not None

    # Read the page through the site's MediaWiki parse API; failures defer to the generic pipeline.
    async def read(self, url: str, ctx: FetchContext) -> PageResult:
        target = wiki_article_target(url)
        if target is None:
            return PageResult(ok=False)
        base, title = target
        payload = await fetch_mediawiki_parse(base, title, timeout=min(float(ctx.timeout), 20.0))
        parse_data = payload.get("parse") if isinstance(payload.get("parse"), dict) else None
        if parse_data is None:
            return PageResult(ok=False)

        html_text = _parse_html(parse_data)
        if not html_text.strip():
            return PageResult(ok=False)
        page_title = " ".join(str(parse_data.get("title") or title).split())
        content = mediawiki_html_to_markdown(html_text, title=page_title, base_url=url)
        if not content.strip():
            return PageResult(ok=False)
        markdown = wrap_extracted_document(url, page_title, content)
        return PageResult(markdown=markdown, ok=True, method="mediawiki_api", apply_budget=True)


# Handler instance registered in custom_domains/__init__.py.
HANDLER = MediaWikiHandler()

__all__ = ["HANDLER", "MediaWikiHandler"]
