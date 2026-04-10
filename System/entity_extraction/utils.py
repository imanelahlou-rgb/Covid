"""
Utility helpers for ontology-guided span extraction.

This module keeps deterministic text preparation in one place:
- normalization
- tokenization
- identifier splitting
- n-gram generation
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_CAMEL_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")


def normalize_text(text: str) -> str:
    """Normalize text with stable, retrieval-friendly rules."""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.lower().strip()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized


def tokenize(text: str) -> list[str]:
    """Tokenize into alphanumeric tokens with optional -/_ compounds."""
    return [m.group(0) for m in _TOKEN_RE.finditer(text or "")]


def split_identifier(identifier: str) -> str:
    """
    Convert URI local names / code-style names into readable tokens.

    Examples:
    - InfectedState -> infected state
    - has_covid_test -> has covid test
    - COVID19-Vaccine -> covid19 vaccine
    """
    raw = (identifier or "").strip()
    if not raw:
        return ""
    raw = raw.replace("-", " ").replace("_", " ")
    raw = _CAMEL_BOUNDARY_1.sub(r"\1 \2", raw)
    raw = _CAMEL_BOUNDARY_2.sub(r"\1 \2", raw)
    return normalize_text(raw)


def local_name_from_uri(uri: str) -> str:
    """Extract URI local name from fragment or path."""
    if not uri:
        return ""
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rstrip("/").rsplit("/", 1)[-1]


def generate_ngrams(tokens: list[str], min_n: int = 1, max_n: int = 4) -> list[str]:
    """Generate contiguous n-grams from token list."""
    if not tokens:
        return []
    min_n = max(1, min_n)
    max_n = max(min_n, max_n)
    out: list[str] = []
    for i in range(len(tokens)):
        for n in range(min_n, max_n + 1):
            j = i + n
            if j > len(tokens):
                break
            out.append(" ".join(tokens[i:j]))
    return out


def unique_keep_order(items: Iterable[str]) -> list[str]:
    """Deduplicate strings while preserving first occurrence order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out
