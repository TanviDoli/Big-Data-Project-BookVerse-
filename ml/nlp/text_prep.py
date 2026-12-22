"""Text cleaning and multi-attribute document builder for BookVerse NLP pipelines."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9'\-]{1,}")

STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "all", "can", "her",
        "his", "she", "him", "its", "our", "out", "one", "two", "more", "about",
        "into", "than", "then", "them", "they", "their", "there", "been", "being",
        "will", "would", "could", "should", "when", "what", "which", "who", "whom",
        "while", "where", "how", "also", "only", "over", "after", "before", "most",
        "some", "such", "many", "much", "very", "just", "like", "even", "now", "new",
        "book", "novel", "story", "author", "series", "edition", "read", "reads",
    }
)


def clean_text(text: Any, max_chars: int = 2000) -> str:
    """Normalize unicode, strip HTML entities/tags and URLs, collapse whitespace."""
    if text is None:
        return ""
    s = str(text)
    if not s or s.lower() == "nan" or s.lower() == "none":
        return ""
    s = html.unescape(s)
    s = TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = WS_RE.sub(" ", s).strip()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    if max_chars > 0 and len(s) > max_chars:
        # Deterministic word-boundary truncation
        cut = s[:max_chars]
        last_space = cut.rfind(" ")
        s = cut[:last_space].strip() if last_space > max_chars // 2 else cut.strip()
    return s


def build_book_document(
    title: str,
    authors: list[str] | str | None = None,
    genres: list[str] | str | None = None,
    description: str | None = None,
    series: list[str] | str | None = None,
    language_code: str | None = None,
    publisher: str | None = None,
    max_chars: int = 2000,
) -> str:
    """Build natural-sentence multi-attribute text suitable for Sentence-BERT and traditional NLP."""
    t = clean_text(title, max_chars=240)
    parts: list[str] = []
    if t:
        parts.append(f"Title: {t}.")

    if isinstance(authors, (list, tuple)):
        a_str = ", ".join(clean_text(a, 100) for a in authors if clean_text(a, 100))
    else:
        a_str = clean_text(authors, 200)
    if a_str:
        parts.append(f"Authors: {a_str}.")

    if isinstance(genres, (list, tuple)):
        g_str = ", ".join(clean_text(g, 80) for g in genres if clean_text(g, 80))
    else:
        g_str = clean_text(genres, 240)
    if g_str:
        parts.append(f"Genres: {g_str}.")

    if isinstance(series, (list, tuple)):
        ser_str = ", ".join(clean_text(x, 80) for x in series if clean_text(x, 80))
    else:
        ser_str = clean_text(series, 160)
    if ser_str:
        parts.append(f"Series: {ser_str}.")

    lang = clean_text(language_code, 20)
    if lang:
        parts.append(f"Language: {lang}.")

    pub = clean_text(publisher, 100)
    if pub:
        parts.append(f"Publisher: {pub}.")

    desc = clean_text(description, max_chars=max(300, max_chars - 300))
    if desc:
        parts.append(f"Description: {desc}")

    full = " ".join(parts)
    if len(full) > max_chars:
        cut = full[:max_chars]
        sp = cut.rfind(" ")
        full = cut[:sp].strip() if sp > max_chars // 2 else cut.strip()
    return full


def tokenize_for_traditional(text: str) -> list[str]:
    """Lowercase tokenization with stopword removal for TF-IDF / Word2Vec."""
    cleaned = clean_text(text, max_chars=2500).lower()
    tokens = []
    for tok in TOKEN_RE.findall(cleaned):
        tok = tok.strip("'-")
        if len(tok) < 2 or tok in STOPWORDS or tok.isdigit():
            continue
        tokens.append(tok)
    return tokens


def is_valid_cover_url(url: str | None) -> bool:
    """Reject empty or Goodreads placeholder nophoto cover URLs."""
    if not url:
        return False
    u = str(url).strip()
    if not u.startswith(("http://", "https://")):
        return False
    lower = u.lower()
    if "nophoto" in lower or "no_photo" in lower or "placeholder" in lower:
        return False
    return True
