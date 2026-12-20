# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


# One supported language: its ISO code and its display name in that language.
@dataclass(frozen=True, slots=True)
class LanguageProfile:
    language: str
    label: str


# The supported languages, ordered by language code.
LANGUAGE_PROFILES: tuple[LanguageProfile, ...] = (
    LanguageProfile("ar", "العربية"),
    LanguageProfile("de", "Deutsch"),
    LanguageProfile("en", "English"),
    LanguageProfile("es", "Español"),
    LanguageProfile("fr", "Français"),
    LanguageProfile("hi", "हिन्दी"),
    LanguageProfile("id", "Bahasa Indonesia"),
    LanguageProfile("it", "Italiano"),
    LanguageProfile("ja", "日本語"),
    LanguageProfile("ko", "한국어"),
    LanguageProfile("nl", "Nederlands"),
    LanguageProfile("pl", "Polski"),
    LanguageProfile("pt", "Português"),
    LanguageProfile("ru", "Русский"),
    LanguageProfile("tr", "Türkçe"),
    LanguageProfile("uk", "Українська"),
    LanguageProfile("vi", "Tiếng Việt"),
    LanguageProfile("zh", "简体中文"),
)

# Common stop and shopping words per Latin-script language; a token found here scores for that language.
_LATIN_HINTS: dict[str, frozenset[str]] = {
    "de": frozenset({"der", "die", "das", "ein", "eine", "und", "wie", "was", "für", "mit", "ohne", "kaufen"}),
    "es": frozenset({"el", "la", "los", "las", "una", "como", "cómo", "para", "con", "sin", "comprar", "mejor", "dónde", "qué", "más", "cuánto"}),
    "fr": frozenset({"le", "la", "les", "une", "des", "comment", "pour", "avec", "sans", "acheter", "meilleur"}),
    "id": frozenset({"yang", "dan", "untuk", "dengan", "tanpa", "cara", "beli", "terbaik", "harga"}),
    "it": frozenset({"il", "lo", "gli", "una", "come", "per", "con", "senza", "comprare", "migliore"}),
    "nl": frozenset({"de", "het", "een", "hoe", "voor", "met", "zonder", "kopen", "beste", "prijs"}),
    "pl": frozenset({"jak", "dla", "oraz", "bez", "kupić", "najlepszy", "cena", "jest", "nie"}),
    "pt": frozenset({"uma", "como", "para", "com", "sem", "comprar", "melhor", "onde", "não", "você", "preço", "quanto"}),
    "tr": frozenset({"bir", "ve", "için", "ile", "nasıl", "satın", "almak", "iyi", "fiyat"}),
    "vi": frozenset({"và", "của", "cho", "với", "không", "cách", "mua", "tốt", "nhất", "giá"}),
    "en": frozenset({"the", "a", "an", "how", "what", "for", "with", "without", "buy", "best", "price"}),
}

# Characters (mostly diacritics) that point to one Latin-script language.
_DISTINCTIVE_LATIN: dict[str, frozenset[str]] = {
    "de": frozenset("äöüß"),
    "es": frozenset("ñ¿¡áíóú"),
    "fr": frozenset("æëîïœùûÿ"),
    "pl": frozenset("ąćęłńśźż"),
    "pt": frozenset("ãõáâê"),
    "tr": frozenset("ğış"),
    "vi": frozenset("ăđơưắằẳẵặớờởỡợứừửữự"),
}

# Cyrillic disambiguation: letters and words that separate Ukrainian from Russian, and Russian
# words that separate Russian from Ukrainian.
_UKRAINIAN_CHARS = frozenset("іїєґ")
_UKRAINIAN_WORDS = frozenset({"як", "що", "для", "та", "або", "купити", "кращий", "ціна"})
_RUSSIAN_WORDS = frozenset({"как", "что", "для", "и", "или", "купить", "лучший", "цена"})


# Result of analyzing a text: the detected language and the script the decision was based on
# ("latin", "cyrillic", "kana", ..., or "unknown" when the text has no letters).
@dataclass(frozen=True, slots=True)
class QueryAnalysis:
    language: str
    script: str


# Return the alphabetic characters of the text.
def _letters(text: str) -> list[str]:
    return [character for character in text if character.isalpha()]


# Split the text into casefolded runs of letters, dropping digits and underscores.
def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE)


# Guess the language of a Latin-script text from distinctive characters and stop-word hints.
# Fall back to English when nothing matches.
def _latin_language(text: str, tokens: list[str]) -> str:
    # Score each language: distinctive characters weigh more than a matching hint word.
    scores = {language: 0.0 for language in _LATIN_HINTS}
    lowered = text.casefold()
    for language, characters in _DISTINCTIVE_LATIN.items():
        scores[language] += sum(character in characters for character in lowered) * 2.5
    for language, hints in _LATIN_HINTS.items():
        for token in tokens:
            # Plural tolerance: "mejores"/"precios" style suffixes must not hide
            # the base hint word from its language.
            if token in hints or (len(token) > 3 and token.rstrip("s") in hints):
                scores[language] += 1

    # Pick the winner; ties break toward English, since short texts legitimately hit one hint in
    # several languages ("a" family collisions).
    score = max(scores.values())
    if score <= 0:
        return "en"
    return "en" if scores.get("en", 0.0) >= score else max(
        (key for key, value in scores.items() if value == score),
        # dict order is arbitrary; sort for determinism
        key=lambda key: (-scores[key], key),
    )


# Detect the language and script of a text, deterministically (stdlib only, no model calls,
# sub-millisecond per text), using script ranges, distinctive diacritics and stop-word hints.
# Used for text processing (stemming and sentence splitting), not for search routing: a text
# without letters falls back to English with the "unknown" script.
def analyze_query(text: str) -> QueryAnalysis:
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    letters = _letters(normalized)
    if not letters:
        return QueryAnalysis("en", "unknown")
    tokens = _tokens(normalized)

    # Count the letters that fall into each non-Latin script block.
    counts = {"arabic": 0, "cyrillic": 0, "devanagari": 0, "hangul": 0, "kana": 0, "cjk": 0}
    for character in letters:
        codepoint = ord(character)
        if 0x0600 <= codepoint <= 0x06FF or 0x0750 <= codepoint <= 0x077F or 0x08A0 <= codepoint <= 0x08FF:
            counts["arabic"] += 1
        elif 0x0400 <= codepoint <= 0x052F:
            counts["cyrillic"] += 1
        elif 0x0900 <= codepoint <= 0x097F:
            counts["devanagari"] += 1
        elif 0xAC00 <= codepoint <= 0xD7AF:
            counts["hangul"] += 1
        elif 0x3040 <= codepoint <= 0x30FF:
            counts["kana"] += 1
        elif 0x3400 <= codepoint <= 0x9FFF:
            counts["cjk"] += 1

    # Find the dominant script. Japanese is checked first: any kana together with kana and CJK
    # ideographs making up at least 15% of the letters means Japanese, since Chinese has no kana.
    dominant_script, dominant_count = max(counts.items(), key=lambda item: item[1])
    ratio = dominant_count / max(1, len(letters))
    if counts["kana"] > 0 and (counts["kana"] + counts["cjk"]) / max(1, len(letters)) >= 0.15:
        return QueryAnalysis("ja", "kana")

    # A non-Latin script covering at least 15% of the letters decides the language; Cyrillic needs
    # the Ukrainian/Russian check.
    if ratio >= 0.15:
        language = "en"
        if dominant_script == "arabic":
            language = "ar"
        elif dominant_script == "devanagari":
            language = "hi"
        elif dominant_script == "hangul":
            language = "ko"
        elif dominant_script == "kana":
            language = "ja"
        elif dominant_script == "cjk":
            language = "zh"
        elif dominant_script == "cyrillic":
            lowered = normalized.casefold()
            uk_score = sum(character in _UKRAINIAN_CHARS for character in lowered) * 2 + sum(token in _UKRAINIAN_WORDS for token in tokens)
            ru_score = sum(token in _RUSSIAN_WORDS for token in tokens)
            language = "uk" if uk_score > ru_score else "ru"
        return QueryAnalysis(language, dominant_script)

    # Otherwise treat the text as Latin script and decide by diacritics and hint words.
    return QueryAnalysis(_latin_language(normalized, tokens), "latin")