# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import json
import re
from typing import Any

from core.query.search_plan import (
    PlanValidationError,
    VERTICAL_QUERY_LIMITS,
    prepare_advanced_search,
)

# Whitespace runs, the accepted effort levels with the aliases that map to "medium", and the
# maximum number of queries per call: advanced and instant batches, and the largest legacy
# per-vertical limit.
_SPACE_RE = re.compile(r"\s+")
_EFFORT_VALUES = ("low", "medium", "high")
_EFFORT_ALIASES = {"": "medium", "normal": "medium", "default": "medium", "standard": "medium"}
SEARCH_BATCH_LIMIT = VERTICAL_QUERY_LIMITS["web"]
INSTANT_SEARCH_BATCH_LIMIT = 3
LEGACY_BATCH_LIMIT = max(
    VERTICAL_QUERY_LIMITS[vertical] for vertical in ("web", "shopping", "academic")
)

# Description of the MCP server shown to the model.
MCP_SERVER_DESCRIPTION = "Search and page-reading tools."


# Model-facing description of the web_search tool in the legacy schema mode (vertical flags such as
# shopping and academic are separate arguments).
LEGACY_WEB_SEARCH_TOOL_DESCRIPTION = """Search the web for facts, sources, and documentation.
Pass query as one focused string or up to three independent queries. For several queries pass
a JSON array of strings, never a JSON-encoded string as one query. Use shopping=true for
prices/offers or academic=true for papers. Effort defaults to medium. Optional search
operators (site:, quoted phrases, after:) belong in query. Cite returned source handles
and use read_page for full text when needed.
Fact-check unfamiliar or uncertain entities, terms and numbers before answering, never from
memory. An unfamiliar product, term, handle or identifier in the task is a search topic, not
a user mistake: build the query from the wording given. When a query returns nothing, retry
a variant: simpler wording, different transliteration or spelling, or translation into English."""


# Model-facing description of the web_search tool in the advanced schema mode (a vertical argument
# selects web, academic, shopping or onion).
ADVANCED_WEB_SEARCH_TOOL_DESCRIPTION = """Search the web for facts, sources, documentation, and research.
Pass query as a focused string or up to three independent query strings. For several queries pass
a JSON array of strings, never a JSON-encoded string as one query. Optional vertical
selects web (default), academic (papers), shopping (prices/offers), or onion when available.
Optional description is a short UI label; effort defaults to medium. Search operators such
as site:, quoted phrases, and after: can be included in query when needed.
Inspect the returned evidence, cite its exact source handles, and use read_page for full text.
Fact-check unfamiliar or uncertain entities, terms and numbers before answering, never from
memory. An unfamiliar product, term, handle or identifier in the task is a search topic, not
a user mistake: build the query from the wording given. When a query returns nothing, retry
a variant: simpler wording, different transliteration or spelling, or translation into English.
Example: {"query":"M2 high speed steel thermal conductivity","vertical":"academic"}."""


# Vertical value aliases models use instead of the enum names, keyed by the lower-cased value.
_VERTICAL_VALUE_ALIASES = {
    "": "web",
    "general": "web", "search": "web", "internet": "web", "websearch": "web", "normal": "web",
    "shop": "shopping", "buy": "shopping", "price": "shopping", "prices": "shopping",
    "product": "shopping", "products": "shopping", "store": "shopping", "market": "shopping",
    "paper": "academic", "papers": "academic", "scholar": "academic", "science": "academic",
    "research": "academic", "journal": "academic", "articles": "academic", "literature": "academic",
    "tor": "onion", "darknet": "onion",
}


# Map a model-supplied vertical value onto the enum name; an unrecognized value stays unchanged.
def normalize_vertical_value(value: Any) -> str:
    text = re.sub(r"[\s\-/]+", "_", str(value or "").strip().casefold())
    return _VERTICAL_VALUE_ALIASES.get(text, text)


# Compatibility export for callers that do not use the config-aware builder.
WEB_SEARCH_TOOL_DESCRIPTION = ADVANCED_WEB_SEARCH_TOOL_DESCRIPTION


# Model-facing description of image references and the plain-text gallery token.
IMAGE_SEARCH_TOOL_DESCRIPTION = (
    "Search the web for images matching a query. Returns normalized image results: "
    "full image URL, thumbnail, source page, dimensions. Write the query in the "
    "user's language. Offered only "
    "to multimodal (vision-capable) models: you can pass any returned image_url to "
    "your image input to actually look at it.\n\n"
    "To show a standalone gallery, include the display token "
    "[[images: search terms]] in your final answer, replacing search terms with "
    "the search query (2-140 characters). Put the token on its own line in plain "
    "text, outside code blocks, inline code, quotes, links, and lists. The chat UI "
    "replaces this service token with a native image gallery, just as citation "
    "handles render search citations. URLs or img IDs alone do not display the "
    "gallery. A widget can embed a result with its search_query and result_id, or its image_url. "
    "Omit the gallery token for images already displayed in a widget.\n\n"
    "Example after searching for red pandas:\n[[images: red pandas]]\n\n"
    "You can also use this token without calling the tool: the chat UI runs the "
    "image search automatically."
)


# Model-facing description of the read_page tool.
READ_PAGE_TOOL_DESCRIPTION = """\
Open one or more exact URLs and extract their readable text as markdown.

The `url` input must contain an exact, non-empty URL. Never call this with an empty value or
a search topic. If no exact URL is available yet, call web_search first.

Use it when you need:
- the full content of an article, documentation page, post, or thread;
- cleaner text after search surfaced promising URLs;
- a small batch read of several shortlisted pages.

It works best as the second step after search, once discovery is done and you want to
read the sources. PDFs, YouTube transcripts, Reddit threads, GitHub pages, StackExchange
questions, X/Twitter posts, and MediaWiki wikis (Wikipedia, Fandom, wiki.gg and other
MediaWiki sites) are handled automatically from their URL. Pass the normal article URL for a
wiki page; JSON API responses are also decoded into readable text.

Very long pages are compressed in proportion to their size: weaker prose is shortened or
omitted (gaps marked "[… omitted …]") while code, tables, formulas and headings stay
verbatim. To pull specific passages from anywhere in the full page — a code example, a
number, a definition — pass `find` with the words to look for (any inflection matches);
it searches the complete page and returns whole passages around each hit with their
section path. Without `find` you get the page text."""


# Input schema of the web_search tool in the legacy schema mode: query plus effort and the shopping
# and academic routing flags.
SEARCH_QUERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "query": {
            "oneOf": [
                {"type": "string", "minLength": 1, "maxLength": 220},
                {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": LEGACY_BATCH_LIMIT,
                    "items": {"type": "string", "minLength": 1, "maxLength": 220},
                },
            ],
            "description": "One focused search query or up to three independent queries.",
        },
        "effort": {
            "type": "string",
            "enum": list(_EFFORT_VALUES),
            "default": "medium",
            "description": (
                "Search depth: low for quick discovery, medium by default, high for a "
                "remaining difficult gap. High is the right tier for rare or hard-to-find "
                "content that default depths do not surface: old archives, scans, "
                "textbooks, documents, downloads, and lost media."
            ),
        },
        "shopping": {
            "type": "boolean",
            "default": False,
            "description": (
                "Required routing for product discovery, budgets, prices, sellers, stock, "
                "availability, and purchase options. Set true whenever the evidence gap "
                "contains any of those needs; keep the query to the product, model, spec, "
                "SKU, or product phrase. Use a separate ordinary web search for reviews."
            ),
        },
        "academic": {
            "type": "boolean",
            "default": False,
            "description": (
                "Required routing for papers, authors, citations, DOI records, preprints, "
                "peer-reviewed support, scholarly consensus, and primary scientific "
                "literature. Set true whenever the evidence gap contains any of those "
                "needs; query by topic, title, author, or DOI."
            ),
        },
    },
    "required": ["query"],
}


# The onion opt-in property — added to the schema ONLY when the tor path is enabled in
# config, so the model never sees an argument it cannot use.
_ONION_PROPERTY: dict[str, Any] = {
    "type": "boolean",
    "default": False,
    "description": (
        "Enable censorship-resistant onion sources over Tor (vetted allowlist: news "
        "SecureDrop/onion mirrors, rights orgs, privacy services). Set true only when the "
        "user explicitly needs Tor/onion access or is working around blocking; it is slow "
        "(Tor latency) and off-topic for ordinary searches. Leave false otherwise."
    ),
}


# Tool schemas

# Return the configured schema mode, "legacy" or "advanced" (the default, also used when the
# config cannot be loaded).
def search_schema_mode() -> str:
    try:
        from core.config import load_search_config

        mode = str(load_search_config().query.schema_mode or "advanced").strip().lower()
    except Exception:  # noqa: BLE001
        mode = "advanced"
    return mode if mode in {"legacy", "advanced"} else "advanced"


# Return the web_search tool description that matches the configured schema mode.
def build_search_description() -> str:
    return (
        LEGACY_WEB_SEARCH_TOOL_DESCRIPTION
        if search_schema_mode() == "legacy"
        else ADVANCED_WEB_SEARCH_TOOL_DESCRIPTION
    )


# Build the search tool's input schema for the current config. The onion opt-in is exposed
# only while tor.enabled, so the advertised arguments track the actual capability.
def build_search_schema() -> dict[str, Any]:
    import copy

    try:
        from core.config import load_search_config

        tor_enabled = bool(load_search_config().tor.enabled)
    except Exception:  # noqa: BLE001
        tor_enabled = False

    # Advanced mode: a compact query/vertical/effort/description object.
    if search_schema_mode() == "advanced":
        verticals = ["web", "academic", "shopping", *(["onion"] if tor_enabled else [])]
        query_string = {"type": "string", "minLength": 1, "maxLength": 512}
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "query": {
                    "oneOf": [query_string, {
                        "type": "array", "minItems": 1, "maxItems": SEARCH_BATCH_LIMIT,
                        "items": dict(query_string),
                    }],
                    "description": "One focused query or up to three independent queries.",
                },
                "vertical": {"type": "string", "enum": verticals, "default": "web",
                             "description": "web: general; academic: papers; shopping: prices/offers."},
                "effort": {"type": "string", "enum": list(_EFFORT_VALUES), "default": "medium",
                           "description": "Search depth: low quick, medium default, high for rare or hard-to-find content."},
                "description": {"type": "string", "minLength": 1, "maxLength": 80,
                                "description": "Optional short UI action label in the user's language."},
            },
            "required": ["query"],
        }

    # Legacy mode: the fixed schema, plus the onion flag when Tor is enabled.
    schema = copy.deepcopy(SEARCH_QUERY_SCHEMA)
    if tor_enabled:
        schema["properties"]["onion"] = dict(_ONION_PROPERTY)
    return schema


# Argument coercion

# Best-effort JSON parse for string tool arguments that look like objects.
def _try_parse_json(value: str) -> Any:
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return None
    try:
        return json.loads(stripped)
    except Exception:  # noqa: BLE001
        return None


# Decode a JSON-encoded query array passed as a string; other shapes stay unchanged.
def decode_query_list_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if len(stripped) < 2 or stripped[0] != "[" or not stripped.endswith("]"):
        return value
    parsed = _try_parse_json(stripped)
    if isinstance(parsed, list) and parsed and all(isinstance(item, str) and item.strip() for item in parsed):
        return list(parsed)
    return value


# Collapse whitespace and cap a free-text query at 220 characters.
def sanitize_query(query: str) -> str:
    text = str(query or "").strip().replace("\r", " ").replace("\n", " ")
    return _SPACE_RE.sub(" ", text).strip()[:220].strip()


# Convert the public query argument into provider-ready search strings up to the supplied limit.
def coerce_search_queries(value: Any, *, limit: int = SEARCH_BATCH_LIMIT) -> list[str]:
    limit = max(1, int(limit or SEARCH_BATCH_LIMIT))

    # An object wraps the queries under "query" (or a legacy raw_query / q / text key): unwrap it.
    if isinstance(value, dict):
        plan = value.get("query", value)
        if isinstance(plan, dict):
            for key in ("raw_query", "q", "text"):
                if key in plan:
                    return coerce_search_queries(plan[key], limit=limit)
            return []
        return coerce_search_queries(plan, limit=limit)

    # A list: sanitize each item, drop empty ones and stop at the limit.
    if isinstance(value, (list, tuple)):
        queries: list[str] = []
        for item in value:
            query = sanitize_query(item)
            if query:
                queries.append(query)
            if len(queries) >= limit:
                break
        return queries

    # A string: JSON-encoded objects and arrays are decoded first, otherwise it is one query.
    if isinstance(value, str):
        parsed = _try_parse_json(value)
        if isinstance(parsed, (dict, list)):
            nested = coerce_search_queries(parsed, limit=limit)
            if nested:
                return nested
        query = sanitize_query(value)
        return [query] if query else []

    # Any other value is converted to text.
    query = sanitize_query(str(value or ""))
    return [query] if query else []


# Count the queries a raw query argument holds, without sanitizing or truncating them. It mirrors
# the unwrapping rules of coerce_search_queries, so the legacy per-vertical limit can be checked.
def _search_query_item_count(value: Any) -> int:
    if isinstance(value, dict):
        plan = value.get("query", value)
        if isinstance(plan, dict):
            for key in ("raw_query", "q", "text"):
                if key in plan:
                    return _search_query_item_count(plan[key])
            return 0
        return _search_query_item_count(plan)
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, str):
        parsed = _try_parse_json(value)
        if isinstance(parsed, (dict, list)):
            return _search_query_item_count(parsed)
        return 1 if value.strip() else 0
    return 1 if value is not None and str(value).strip() else 0


# Backwards-compatible single-query helper for older callers.
def coerce_search_query(value: Any) -> str:
    queries = coerce_search_queries(value, limit=1)
    return queries[0] if queries else ""


# Normalize the public effort argument to one of low/medium/high (default medium).
def coerce_search_effort(value: Any = None) -> str:
    if isinstance(value, dict):
        value = value.get("effort")
    elif isinstance(value, str):
        parsed = _try_parse_json(value)
        if isinstance(parsed, dict):
            value = parsed.get("effort")
    effort = _EFFORT_ALIASES.get(str(value or "").strip().lower(), str(value or "").strip().lower())
    return effort if effort in _EFFORT_VALUES else "medium"


# Normalize an explicit boolean opt-in argument (shopping / academic) to a bool.
def _coerce_bool_opt(value: Any, key: str) -> bool:
    if isinstance(value, dict):
        value = value.get(key, False)
    elif isinstance(value, str):
        parsed = _try_parse_json(value)
        if isinstance(parsed, dict):
            value = parsed.get(key, False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value) if isinstance(value, (int, float)) else False


# Normalize the explicit shopping opt-in argument to a bool.
def coerce_search_shopping(value: Any = None) -> bool:
    return _coerce_bool_opt(value, "shopping")


# Normalize the explicit academic opt-in argument to a bool.
def coerce_search_academic(value: Any = None) -> bool:
    return _coerce_bool_opt(value, "academic")


# Normalize the onion opt-in, AND-gated on the tor capability: even if a caller passes
# onion=true, it is honored only when tor.enabled — so the intent flag can never activate
# the path while the capability is off (double-guards a stale/cached schema).
def coerce_search_onion(value: Any = None) -> bool:
    if not _coerce_bool_opt(value, "onion"):
        return False
    try:
        from core.config import load_search_config

        return bool(load_search_config().tor.enabled)
    except Exception:  # noqa: BLE001
        return False


# Search plan preparation

# Return the search request as shown to the UI, without the internal per-query time limit.
def _public_search_request(request: dict[str, Any]) -> dict[str, Any]:
    public = {key: value for key, value in request.items() if key != "queries"}
    public["queries"] = [
        {key: value for key, value in query.items() if key != "timelimit"}
        for query in request.get("queries", [])
        if isinstance(query, dict)
    ]
    return public


# Recover the common model hallucination {"item": ...} (or "items") in a vertical field by
# unwrapping it to the string or list inside, without losing a batch.
def _recover_public_query_wrappers(arguments: Any) -> Any:
    if not isinstance(arguments, dict):
        return arguments
    normalized = dict(arguments)
    for vertical in ("web", "academic", "shopping", "onion"):
        value = normalized.get(vertical)
        if not isinstance(value, dict):
            continue
        for wrapper_key in ("item", "items"):
            if set(value) == {wrapper_key} and isinstance(value.get(wrapper_key), (str, list)):
                normalized[vertical] = value[wrapper_key]
                break
    return normalized


# Build the tool result for a rejected search call: an INVALID_SEARCH_PLAN error, an empty source
# list, a model_context message that lists the failures and the required shape, and a "rejected"
# UI entry.
def invalid_search_plan_result(
    issues: list[dict[str, str]],
    *,
    description: str = "",
    received_arguments: Any = None,
) -> dict[str, Any]:
    # Summarize the failures and echo (a capped copy of) the received arguments.
    details = "; ".join(
        f"{issue.get('path', '$')}: {issue.get('message', 'invalid value')}"
        for issue in issues
    )
    try:
        received = json.dumps(
            received_arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )[:1600]
    except Exception:  # noqa: BLE001
        received = str(received_arguments)[:1600]

    # The message the model sees: the failures, the required shape and valid examples.
    message = (
        "INVALID_SEARCH_PLAN: web_search rejected this call before running any search.\n"
        f"Failures: {details}\n"
        "Required shape: query as one non-empty string or up to three strings; optional "
        "vertical (web/academic/shopping), effort (low/medium/high), description (UI label).\n"
        'Valid examples: {"query":"project release notes"} or '
        '{"query":"steel thermal conductivity","vertical":"academic"}\n'
        f"Received arguments: {received}\n"
        "Correct the exact failures above before the next call. Never repeat the rejected shape."
    )
    return {
        "error": {"code": "INVALID_SEARCH_PLAN", "issues": issues},
        "sources": [],
        "model_context": message,
        "ui": {
            "kind": "web_search",
            "status": "rejected",
            "description": sanitize_query(description)[:80],
            "result_count": 0,
            "query_count": 0,
            "error": {"code": "INVALID_SEARCH_PLAN", "issues": issues},
        },
    }


# Validate the compact instant shape (query, description and optional operators) and compile it
# into a low-effort web plan. Return {ok: False, error_result, ...} for an invalid call, otherwise
# {ok: True, arguments, search_request, warnings, tool_ui} before any network work.
def prepare_instant_search_arguments(arguments: Any) -> dict[str, Any]:
    args = dict(arguments) if isinstance(arguments, dict) else {}
    args.pop("_instant_mode", None)

    # Reject unknown keys and a missing description.
    issues: list[dict[str, str]] = []
    for key in sorted(set(args) - {"query", "description", "operators"}):
        issues.append({"path": f"$.{key}", "message": "is not allowed in instant mode"})

    raw_description = args.get("description", "")
    description = sanitize_query(raw_description)[:80] if isinstance(raw_description, str) else ""
    if not description:
        issues.append({"path": "$.description", "message": "must be a non-empty string"})

    # Check that there is at least one query and no more than the instant batch limit.
    raw_query = decode_query_list_string(args.get("query"))
    raw_queries = list(raw_query) if isinstance(raw_query, list) else [raw_query]
    if not raw_queries or raw_queries == [None]:
        issues.append({"path": "$.query", "message": "must contain at least one query"})
    if len(raw_queries) > INSTANT_SEARCH_BATCH_LIMIT:
        issues.append({
            "path": "$.query",
            "message": f"instant mode permits at most {INSTANT_SEARCH_BATCH_LIMIT} queries",
        })

    # The shared operators object must be an object (empty when omitted).
    operators = args.get("operators", {})
    if operators in (None, ""):
        operators = {}
    if not isinstance(operators, dict):
        issues.append({"path": "$.operators", "message": "must be an object"})
        operators = {}

    # Reject the call with an instant-mode specific message when the shape is invalid.
    if issues:
        error_result = invalid_search_plan_result(
            issues,
            description=description,
            received_arguments=args,
        )
        details = "; ".join(
            f"{issue.get('path', '$')}: {issue.get('message', 'invalid value')}"
            for issue in issues
        )
        error_result["model_context"] = (
            "INVALID_SEARCH_PLAN: instant web_search rejected this call before running. "
            f"Failures: {details}. Required shape: query (one string or up to three strings), "
            "description (short UI label), and optional operators. Do not send effort or verticals."
        )
        error_result["ui"]["instant_mode"] = True
        return {
            "ok": False,
            "arguments": {},
            "tool_ui": error_result["ui"],
            "error_result": error_result,
        }

    # Keep plain instant queries plain when no shared operator object was supplied.
    # Models commonly put a quoted phrase directly in a query string; the advanced
    # validator accepts that public string form, while its structured form correctly
    # reserves operators for the separate ``operators`` object.
    structured_queries = [
        {"text": query, "operators": dict(operators)} if operators else query
        for query in raw_queries
    ]

    # Compile through the advanced preparer as a low-effort web plan; its own rejections get the
    # same instant-mode message.
    advanced_arguments = {
        "call_description": description,
        "web": structured_queries[0] if len(structured_queries) == 1 else structured_queries,
        "effort": "low",
    }
    try:
        from core.config import load_search_config

        prepared = prepare_advanced_search(
            advanced_arguments,
            query_config=load_search_config().query,
            tor_enabled=False,
            allow_structured_queries=True,
            enforce_word_limits=False,
            allow_multiple_queries=True,
            max_queries=INSTANT_SEARCH_BATCH_LIMIT,
        )
    except PlanValidationError as exc:
        error_result = invalid_search_plan_result(
            exc.issues,
            description=description,
            received_arguments=args,
        )
        details = "; ".join(
            f"{issue.get('path', '$')}: {issue.get('message', 'invalid value')}"
            for issue in exc.issues
        )
        error_result["model_context"] = (
            "INVALID_SEARCH_PLAN: instant web_search rejected this call before running. "
            f"Failures: {details}. Correct query, description, or operators without adding "
            "effort or vertical fields."
        )
        error_result["ui"]["instant_mode"] = True
        return {
            "ok": False,
            "arguments": {},
            "tool_ui": error_result["ui"],
            "error_result": error_result,
        }

    # Mark the request as instant and return the canonical arguments with the UI data.
    search_request = prepared["search_request"]
    search_request["schema_mode"] = "instant"
    public_request = _public_search_request(search_request)
    canonical_query: str | list[str] = (
        str(raw_queries[0]) if len(raw_queries) == 1 else [str(query) for query in raw_queries]
    )
    canonical_arguments: dict[str, Any] = {
        "query": canonical_query,
        "description": description,
    }
    if operators:
        canonical_arguments["operators"] = dict(operators)
    return {
        "ok": True,
        "arguments": canonical_arguments,
        "search_request": search_request,
        "warnings": list(prepared.get("warnings") or []),
        "tool_ui": {
            "kind": "web_search",
            "status": "pending",
            "instant_mode": True,
            "description": description,
            "query_count": len(raw_queries),
            "search_request": public_request,
        },
    }


# Validate the web_search arguments and return the canonical arguments, the search request and the
# normalized UI data before any network work ({ok: False, error_result, ...} when rejected).
# Instant mode, the advanced schema (compact query/vertical shape or the full plan shape) and the
# legacy schema are each handled by their own branch below.
def prepare_search_arguments(arguments: Any, *, instant_mode: bool = False) -> dict[str, Any]:
    # Instant calls are validated by their own preparer.
    if instant_mode or (isinstance(arguments, dict) and arguments.get("_instant_mode") is True):
        return prepare_instant_search_arguments(arguments)

    # Advanced schema.
    if search_schema_mode() == "advanced":
        normalized_arguments = _recover_public_query_wrappers(arguments)

        # Decode a JSON-encoded query array string in the compact shape or any vertical field.
        if isinstance(normalized_arguments, dict):
            if "query" in normalized_arguments:
                normalized_arguments = {
                    **normalized_arguments,
                    "query": decode_query_list_string(normalized_arguments.get("query")),
                }
            else:
                normalized_arguments = {
                    key: (
                        decode_query_list_string(value)
                        if key in {"web", "academic", "shopping", "onion"}
                        else value
                    )
                    for key, value in normalized_arguments.items()
                }
        simple_shape = isinstance(normalized_arguments, dict) and "query" in normalized_arguments

        # The compact shape (query, vertical, effort, description) is validated here and rewritten
        # into the plan shape below.
        if simple_shape:
            # Keep the existing plan/execution pipeline behind a compact public interface.
            args = normalized_arguments
            vertical = normalize_vertical_value(args.get("vertical", "web"))
            allowed_verticals = {"web", "academic", "shopping", "onion"}
            issues = []
            for key in sorted(set(args) - {"query", "vertical", "effort", "description"}):
                issues.append({"path": f"$.{key}", "message": "is not allowed"})
            if not isinstance(vertical, str) or vertical not in allowed_verticals:
                issues.append({"path": "$.vertical", "message": "must be web, academic, shopping, or enabled onion"})
            if issues:
                error = invalid_search_plan_result(issues, received_arguments=arguments)
                return {"ok": False, "arguments": {}, "tool_ui": error["ui"], "error_result": error}
            normalized_arguments = {
                "call_description": args.get("description", "Search sources"),
                vertical: args.get("query"),
                "effort": args.get("effort", "medium"),
            }

        # Validate and normalize the plan.
        try:
            from core.config import load_search_config

            cfg = load_search_config()
            prepared = prepare_advanced_search(
                normalized_arguments,
                query_config=cfg.query,
                tor_enabled=bool(cfg.tor.enabled),
                allow_structured_queries=False,
                enforce_word_limits=False,
                allow_multiple_queries=True,
            )
        except PlanValidationError as exc:
            # Report the issues; for the compact shape, translate plan paths back to its names.
            issues = exc.issues
            if simple_shape:
                issues = [dict(issue) for issue in issues]
                for issue in issues:
                    path = issue["path"]
                    if path == "$.call_description":
                        issue["path"] = "$.description"
                    elif path == f"$.{vertical}" or path.startswith(f"$.{vertical}["):
                        issue["path"] = "$.query" + path[len(vertical) + 2:]
            raw_description = (
                arguments.get("description", arguments.get("call_description", ""))
                if isinstance(arguments, dict) else ""
            )
            error_result = invalid_search_plan_result(
                issues,
                description=raw_description if isinstance(raw_description, str) else "",
                received_arguments=arguments,
            )
            return {
                "ok": False,
                "arguments": {},
                "tool_ui": error_result["ui"],
                "error_result": error_result,
            }

        # Return the canonical arguments in the shape the caller used, with the UI data.
        request = _public_search_request(prepared["search_request"])
        warnings = list(prepared.get("warnings") or [])
        return {
            "ok": True,
            "arguments": (
                {"query": prepared["canonical_arguments"][vertical], "vertical": vertical,
                 "description": request["description"], "effort": request["effort"]}
                if simple_shape else prepared["canonical_arguments"]
            ),
            "search_request": prepared["search_request"],
            "warnings": warnings,
            "tool_ui": {
                "kind": "web_search",
                "status": "pending",
                "description": request["description"],
                "query_count": len(request["queries"]),
                "search_request": request,
                **({"warnings": warnings} if warnings else {}),
            },
        }

    # Legacy schema: the vertical comes from the shopping, academic and onion flags (in that
    # priority), and the number of queries is capped per vertical.
    args = arguments if isinstance(arguments, dict) else {}
    raw_query = args.get("query", "")
    shopping = coerce_search_shopping(args)
    academic = coerce_search_academic(args)
    onion = coerce_search_onion(args)
    vertical = "shopping" if shopping else ("academic" if academic else ("onion" if onion else "web"))
    query_limit = VERTICAL_QUERY_LIMITS[vertical]
    query_count = _search_query_item_count(raw_query)
    if query_count > query_limit:
        error_result = invalid_search_plan_result(
            [
                {
                    "path": "$.query",
                    "message": f"{vertical} permits at most {query_limit} queries per call",
                }
            ]
        )
        return {
            "ok": False,
            "arguments": {},
            "tool_ui": error_result["ui"],
            "error_result": error_result,
        }

    # Build the canonical arguments and the search request.
    queries = coerce_search_queries(raw_query, limit=query_limit)
    canonical_query: str | list[str] = queries[0] if len(queries) == 1 else queries
    effort = coerce_search_effort(args)
    canonical: dict[str, Any] = {
        "query": canonical_query,
        "effort": effort,
        "shopping": shopping,
        "academic": academic,
    }
    if onion:
        canonical["onion"] = True
    request = {
        "schema_mode": "legacy",
        "effort": effort,
        "queries": [
            {
                "vertical": vertical,
                "compiled_query": query,
                "operators": {},
            }
            for query in queries
        ],
    }
    return {
        "ok": True,
        "arguments": canonical,
        "search_request": request,
        "tool_ui": {
            "kind": "web_search",
            "status": "pending",
            "query_count": len(queries),
            "search_request": request,
        },
    }
