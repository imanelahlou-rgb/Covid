from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List

FINGERPRINT_FIELDS: List[str] = [
    "uri",
    "label",
    "description_from_kg",
    "uri_type",
    "rdf_types",
    "domain",
    "range",
    "parent_classes",
    "child_classes",
    "aliases_from_kg",
]


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_list(values: Iterable[Any]) -> List[str]:
    cleaned = [_normalize_text(v) for v in values if _normalize_text(v)]
    return sorted(set(cleaned))


def normalize_for_fingerprint(entry: Dict[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for key in FINGERPRINT_FIELDS:
        value = entry.get(key)
        if isinstance(value, list):
            normalized[key] = _normalize_list(value)
        else:
            normalized[key] = _normalize_text(value)
    return normalized


def compute_entry_fingerprint(entry: Dict[str, Any]) -> str:
    normalized = normalize_for_fingerprint(entry)
    payload = json.dumps(normalized, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
