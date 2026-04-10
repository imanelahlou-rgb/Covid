"""
Shared deterministic text normalization for questions, spans, and dictionary rows.

Single implementation used by span extraction and embedding/indexing (NFKC + lowercase + spacing).
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """NFKC Unicode normalize, lowercase, collapse internal whitespace, strip ends."""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.lower().strip()
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized
