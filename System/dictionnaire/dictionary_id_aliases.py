"""
Deterministic extra textual aliases for dictionary entities (especially label + ID patterns).

Only uses trusted fields (normalized label/synonyms, URI local name) plus safe structural rules.
No LLM, no guesses beyond explicit formatting conventions.
"""

from __future__ import annotations

import re
from itertools import product
from typing import Any

from dictionnaire.shared_normalize import normalize_text

_CAMEL_BOUNDARY_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([A-Z])([A-Z][a-z])")


def uri_local_name(uri: str) -> str:
    """Extract fragment or last path segment; empty if none."""
    u = (uri or "").strip()
    if not u:
        return ""
    if "#" in u:
        return u.rsplit("#", 1)[-1]
    u = u.rstrip("/")
    return u.rsplit("/", 1)[-1]


def split_camel_case_piece(s: str) -> str:
    s = _CAMEL_BOUNDARY_1.sub(r"\1 \2", s)
    s = _CAMEL_BOUNDARY_2.sub(r"\1 \2", s)
    return s


def variants_from_local_name(local: str) -> list[str]:
    """Turn URI local name into spaced, normalized phrases."""
    if not local:
        return []
    raw = local.strip().replace("%20", " ")
    candidates = {raw, raw.replace("_", " ")}
    out: list[str] = []
    for piece in candidates:
        spaced = split_camel_case_piece(piece).replace("_", " ")
        n = normalize_text(spaced)
        if n:
            out.append(n)
    return list(dict.fromkeys(out))


def id_display_variants(num_token: str, max_pad: int = 6) -> list[str]:
    """Generate zero-padded and unpadded forms for a digit-only token (deterministic)."""
    if not num_token or not num_token.isdigit():
        return [num_token]
    value = int(num_token)
    widths = {len(num_token), 2, 3, 4, 5, 6}
    widths = {w for w in widths if w <= max_pad}
    ordered = []
    for w in sorted(widths):
        s = str(value).zfill(w)
        if s not in ordered:
            ordered.append(s)
    return ordered


def all_numeric_expansions(text: str, cap: int = 32) -> list[str]:
    """All combinations of digit-run expansions for one phrase (capped)."""
    matches = list(re.finditer(r"\d+", text))
    if not matches:
        return [text]
    forms_per = [id_display_variants(m.group(0)) for m in matches]
    combos = list(product(*forms_per))[:cap]
    results: list[str] = []
    for combo in combos:
        buf = text
        for m, new_tok in sorted(zip(matches, combo), key=lambda x: x[0].start(), reverse=True):
            buf = buf[: m.start()] + new_tok + buf[m.end() :]
        if buf not in results:
            results.append(buf)
    return results


def household_family_mirror(norm: str) -> str | None:
    """
    Mirror household-prefixed phrases with family-prefixed phrases (grounded: household ~ family unit).
    """
    if norm == "household":
        return "family"
    if norm.startswith("household "):
        return "family " + norm[len("household ") :]
    return None


def collect_base_strings_for_entity(
    uri: str,
    label_normalized: str,
    synonyms_normalized: list[str],
) -> list[str]:
    bases: list[str] = []
    seen: set[str] = set()

    def add(s: str) -> None:
        if s and s not in seen:
            seen.add(s)
            bases.append(s)

    add(label_normalized)
    for syn in synonyms_normalized:
        if isinstance(syn, str):
            nt = normalize_text(syn)
            add(nt)
    local = uri_local_name(uri)
    for v in variants_from_local_name(local):
        add(v)
    return bases


def emit_deterministic_id_alias_rows(
    uri: str,
    label_normalized: str,
    synonyms_normalized: list[str],
) -> list[dict[str, Any]]:
    """
    Rows to append after standard label/alias flattening: {original_text, text, source}.

    Adds numeric padding variants and household<->family mirrors only on grounded base strings.
    """
    bases = collect_base_strings_for_entity(
        uri=uri,
        label_normalized=label_normalized,
        synonyms_normalized=synonyms_normalized,
    )
    expanded: set[str] = set()
    for b in bases:
        for ex in all_numeric_expansions(b, cap=40):
            expanded.add(ex)
        mir = household_family_mirror(b)
        if mir:
            expanded.add(mir)
            for ex in all_numeric_expansions(mir, cap=40):
                expanded.add(ex)

    rows: list[dict[str, Any]] = []
    for text in sorted(expanded):
        if not text:
            continue
        # Skip if identical to primary label line — still OK: dedupe in pipeline by (uri, text)
        rows.append(
            {
                "original_text": text,
                "text": text,
                "source": "id_variant",
            }
        )
    return rows
