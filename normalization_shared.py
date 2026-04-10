"""
Shared canonical text normalization for dictionary build pipeline.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_COVID19_VARIANT_RE = re.compile(r"\bcovid[\s\-_]*19\b", flags=re.IGNORECASE)


def normalize_text(text: str) -> str:
    """
    Canonical normalization used across the Chroma dictionary pipeline.

    Rules:
    - Unicode normalize with NFKC
    - Lowercase
    - Trim and collapse whitespace
    - Canonicalize covid-19 spelling variants (covid19 / covid 19 / covid-19)
    - Keep meaningful symbols (e.g., hyphens in compounds and identifiers)
    """
    if not isinstance(text, str):
        return ""

    value = unicodedata.normalize("NFKC", text)
    value = value.lower().strip()
    value = _COVID19_VARIANT_RE.sub("covid-19", value)
    value = _WHITESPACE_RE.sub(" ", value)
    return value.strip()

