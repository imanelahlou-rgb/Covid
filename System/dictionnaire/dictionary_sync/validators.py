from __future__ import annotations

import re
from typing import Iterable, List, Set

GENERIC_TERMS: Set[str] = {
    "thing",
    "entity",
    "item",
    "object",
    "concept",
    "data",
    "info",
}


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def dedupe_text_list(values: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    result: List[str] = []
    for raw in values:
        cleaned = normalize_text(raw)
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        result.append(cleaned)
    return result


def clean_llm_aliases(
    items: Iterable[str],
    label: str,
    *,
    remove_label_identical: bool = True,
    min_length: int = 2,
    filter_generic: bool = True,
) -> List[str]:
    deduped = dedupe_text_list(items)
    label_norm = normalize_text(label).lower()
    cleaned: List[str] = []
    for item in deduped:
        low = item.lower()
        if remove_label_identical and low == label_norm:
            continue
        if len(item) < min_length:
            continue
        if filter_generic and low in GENERIC_TERMS:
            continue
        cleaned.append(item)
    return cleaned
