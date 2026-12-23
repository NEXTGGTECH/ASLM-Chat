# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from typing import Any

from Settings import settings

logger = logging.getLogger(__name__)

# Neutral last-resort estimate used only when an engine exposes no native token counter and no
# usage telemetry is available yet. It is not model-specific and is marked as estimated in results.
FALLBACK_TOKEN_BYTES = 3

# Maximum number of cached token counts kept in memory before the cache is cleared.
TOKEN_COUNT_CACHE_LIMIT = 1024

# Process-wide cache of token counts keyed by engine, model and serialized message digest.
_token_count_cache_lock = threading.Lock()
_token_count_cache: dict[tuple[str, str, str, str], "TokenCount"] = {}


# Result of counting one prompt, with the source that produced the number and whether it is exact.
@dataclass(frozen=True)
class TokenCount:
    tokens: int
    source: str
    exact: bool


# Serialize one structured message field into stable JSON text for token estimation.
def _serialize_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


# Serialize messages into a stable digest for token-count caching.
def _messages_digest(messages: list[dict[str, Any]]) -> str:
    serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# Return the current engine endpoint scope for cache isolation, or an empty string on failure.
def _engine_endpoint_scope(engine: str) -> str:
    try:
        return str(settings.get_engine_url(engine) or "").strip().rstrip("/")
    except Exception:
        # Settings may be unavailable during early startup; an empty scope keeps the cache local.
        return ""


# Flatten one message content value into text for the neutral fallback estimate.
def _message_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, dict)):
        return json.dumps(content, ensure_ascii=False, default=str)
    return str(content)


# Return one neutral token estimate for plain text using UTF-8 byte length only.
def estimate_text_tokens(text: Any) -> int:
    value = str(text or "")
    if not value:
        return 0
    return max(1, (len(value.encode("utf-8")) + FALLBACK_TOKEN_BYTES - 1) // FALLBACK_TOKEN_BYTES)


# Return one neutral token estimate for a list of normalized messages.
def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        total += estimate_text_tokens(_message_content_text(message.get("content")))
        total += estimate_text_tokens(message.get("thinking"))
        if isinstance(message.get("tool_calls"), list):
            total += estimate_text_tokens(_serialize_value(message["tool_calls"]))
        if isinstance(message.get("google_parts"), list):
            total += estimate_text_tokens(_serialize_value(message["google_parts"]))
    return total


# Clear the token-count cache; intended for tests and engine connection changes.
def clear_token_count_cache() -> None:
    with _token_count_cache_lock:
        _token_count_cache.clear()


# Count the prompt tokens of normalized messages, preferring the engine's native counter and
# falling back to the neutral estimate when no native counter is available. With allow_native false,
# return the neutral estimate without contacting the engine.
def count_prompt_tokens(
    engine: str,
    model_name: str,
    messages: list[dict[str, Any]],
    *,
    allow_native: bool = True,
) -> TokenCount:
    normalized_messages = [message for message in (messages or []) if isinstance(message, dict)]
    if not normalized_messages:
        return TokenCount(0, "empty", True)
    if not allow_native:
        return TokenCount(estimate_messages_tokens(normalized_messages), "estimated", False)

    digest = _messages_digest(normalized_messages)
    cache_key = (
        str(engine or ""),
        str(model_name or ""),
        _engine_endpoint_scope(engine),
        digest,
    )
    with _token_count_cache_lock:
        cached = _token_count_cache.get(cache_key)
        if cached is not None:
            return cached

    native_tokens: int | None = None
    try:
        engine_enabled = bool(settings.is_engine_enabled(engine))
    except Exception:
        # A missing settings lookup must not prevent token estimation; skip native counting.
        engine_enabled = False
    if engine_enabled:
        try:
            from API import llm_api

            native_tokens = llm_api.count_tokens(engine, model_name, normalized_messages)
        except Exception as exc:
            logger.debug("Native token counting failed for %s/%s: %s", engine, model_name, exc)

    if isinstance(native_tokens, int) and native_tokens > 0:
        result = TokenCount(native_tokens, "native", True)
    else:
        result = TokenCount(estimate_messages_tokens(normalized_messages), "estimated", False)

    with _token_count_cache_lock:
        if len(_token_count_cache) >= TOKEN_COUNT_CACHE_LIMIT:
            _token_count_cache.clear()
        _token_count_cache[cache_key] = result
    return result
