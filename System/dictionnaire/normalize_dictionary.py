#!/usr/bin/env python3
"""
normalize_dictionary.py

Normalize a KG dictionary JSONL file into a compact, deterministic JSONL format for
entity linking / candidate retrieval.

Input (default):  kg_enriched.jsonl
Output (default): kg_normalized.jsonl

Example:
    python normalize_dictionary.py --input kg_enriched.jsonl --output kg_normalized.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PUNCT_RE = re.compile(r"[\.,;:\(\)\[\]\{\}/\\'\"\?!]")
MULTISPACE_RE = re.compile(r"\s+")

# Date patterns we can normalize confidently.
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
ISO_SLASH_DATE_RE = re.compile(r"\b(\d{4})/(\d{2})/(\d{2})\b")
MONTH_NAME_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+(\d{4})\b",
    flags=re.IGNORECASE,
)
MONTH_NAME_COMMA_DATE_RE = re.compile(
    r"\b"
    r"(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+(\d{1,2}),\s*(\d{4})\b",
    flags=re.IGNORECASE,
)

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def to_nfc(text: str) -> str:
    """Apply Unicode normalization to keep text stable and deterministic."""
    return unicodedata.normalize("NFC", text)


def split_camel_pascal(text: str) -> str:
    """Split camelCase / PascalCase words while preserving readability."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
    return text


def normalize_date_string(year: int, month: int, day: int) -> str | None:
    """
    Normalize a date triple into canonical UTC date-time form.

    Returns None when the date is invalid.
    """
    try:
        dt = datetime(year, month, day)
    except ValueError:
        return None
    return dt.strftime("%Y-%m-%dT00:00:00Z")


def normalize_dates_in_text(text: str) -> str:
    """
    Replace confidently detected date expressions in text with YYYY-MM-DDTHH:MM:SSZ.

    Ambiguous numeric formats like 01/06/2024 are intentionally left unchanged.
    """

    def repl_iso_dash(match: re.Match[str]) -> str:
        year = int(match.group(1))
        month = int(match.group(2))
        day = int(match.group(3))
        normalized = normalize_date_string(year, month, day)
        return normalized if normalized is not None else match.group(0)

    def repl_iso_slash(match: re.Match[str]) -> str:
        year = int(match.group(1))
        month = int(match.group(2))
        day = int(match.group(3))
        normalized = normalize_date_string(year, month, day)
        return normalized if normalized is not None else match.group(0)

    def repl_d_month_y(match: re.Match[str]) -> str:
        day = int(match.group(1))
        month_name = match.group(2).lower()
        year = int(match.group(3))
        month = MONTHS.get(month_name)
        if month is None:
            return match.group(0)
        normalized = normalize_date_string(year, month, day)
        return normalized if normalized is not None else match.group(0)

    def repl_month_d_y(match: re.Match[str]) -> str:
        month_name = match.group(1).lower()
        day = int(match.group(2))
        year = int(match.group(3))
        month = MONTHS.get(month_name)
        if month is None:
            return match.group(0)
        normalized = normalize_date_string(year, month, day)
        return normalized if normalized is not None else match.group(0)

    text = ISO_DATE_RE.sub(repl_iso_dash, text)
    text = ISO_SLASH_DATE_RE.sub(repl_iso_slash, text)
    text = MONTH_NAME_DATE_RE.sub(repl_d_month_y, text)
    text = MONTH_NAME_COMMA_DATE_RE.sub(repl_month_d_y, text)
    return text


def _person_order_synonyms(normalized_label: str) -> list[str]:
    """Emit 'last first' variant for two-token person-like normalized labels."""
    parts = (normalized_label or "").strip().split()
    if len(parts) != 2:
        return []
    a, b = parts
    if not re.fullmatch(r"[a-zà-ÿ]+(?:'[a-zà-ÿ]+)?", a) or not re.fullmatch(
        r"[a-zà-ÿ]+(?:'[a-zà-ÿ]+)?", b
    ):
        return []
    rev = f"{b} {a}"
    return [rev] if rev != normalized_label else []


def normalize_label_text(text: str) -> str:
    """Normalize label/synonym text using deterministic surface rules."""
    text = to_nfc(text)
    text = split_camel_pascal(text)
    text = text.replace("_", " ").replace("-", " ")
    text = normalize_dates_in_text(text)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text)
    return text.strip()


def normalize_description_text(text: str) -> str:
    """
    Apply lighter normalization for descriptions.

    Keeps semantics while still enforcing deterministic spacing/casing/date format.
    """
    text = to_nfc(text)
    text = text.replace("_", " ").replace("-", " ")
    text = normalize_dates_in_text(text)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text)
    return text.strip()


def _ensure_synonym_list(value: Any) -> list[str]:
    """Convert synonyms field to a list of strings safely."""
    if value is None:
        return []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, str):
                out.append(item)
            else:
                out.append(str(item))
        return out
    if isinstance(value, str):
        return [value]
    return [str(value)]


def _pick_synonyms(entry: dict[str, Any]) -> list[str]:
    """Support both 'synonyms' and 'aliases' style keys."""
    if "synonyms" in entry:
        return _ensure_synonym_list(entry.get("synonyms"))
    if "aliases" in entry:
        return _ensure_synonym_list(entry.get("aliases"))
    return []


def process_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """
    Transform one dictionary entry into compact normalized output.

    Returns None if mandatory fields are missing.
    """
    uri = entry.get("uri")
    label = entry.get("label")

    if not isinstance(uri, str) or not uri.strip():
        return None
    if not isinstance(label, str) or not label.strip():
        return None

    label_original = label
    label_normalized = normalize_label_text(label_original)

    synonyms_raw = _pick_synonyms(entry)
    synonyms_normalized: list[str] = []
    seen: set[str] = set()

    for syn in synonyms_raw:
        norm = normalize_label_text(syn)
        if not norm:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        synonyms_normalized.append(norm)

    for v in _person_order_synonyms(label_normalized):
        if v not in seen:
            seen.add(v)
            synonyms_normalized.append(v)
    extra_from_syns: list[str] = []
    for syn in list(synonyms_normalized):
        for v in _person_order_synonyms(syn):
            if v not in seen:
                seen.add(v)
                extra_from_syns.append(v)
    synonyms_normalized.extend(extra_from_syns)

    desc = entry.get("description")
    if isinstance(desc, str) and desc.strip():
        description_normalized = normalize_description_text(desc)
    else:
        description_normalized = ""

    return {
        "uri": uri,
        "label": label_original,
        "label_normalized": label_normalized,
        "synonyms_normalized": synonyms_normalized,
        "description_normalized": description_normalized,
    }


def iter_jsonl(input_path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    """Yield (line_number, parsed_object) from a JSONL file, skipping blanks safely."""
    with input_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                logging.warning("Skipping malformed JSON at line %d: %s", line_no, exc)
                continue
            if not isinstance(obj, dict):
                logging.warning("Skipping non-object JSON at line %d", line_no)
                continue
            yield line_no, obj


def write_jsonl_incrementally(
    input_path: Path,
    output_path: Path,
    progress_every: int = 1000,
) -> None:
    """Stream input JSONL -> normalized output JSONL incrementally."""
    processed = 0
    written = 0
    skipped_missing_required = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as out_f:
        for line_no, obj in iter_jsonl(input_path):
            processed += 1

            normalized = process_entry(obj)
            if normalized is None:
                skipped_missing_required += 1
                logging.warning(
                    "Skipping line %d due to missing required fields 'uri' or 'label'",
                    line_no,
                )
                continue

            out_f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            written += 1

            if processed % progress_every == 0:
                print(
                    f"Processed {processed} lines | wrote {written} entries | "
                    f"skipped_missing_required {skipped_missing_required}",
                    flush=True,
                )

    print(
        f"Done. Processed {processed} lines | wrote {written} entries | "
        f"skipped_missing_required {skipped_missing_required}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Normalize KG dictionary JSONL into compact normalized JSONL."
    )
    parser.add_argument(
        "--input",
        default="kg_enriched.jsonl",
        help="Input JSONL file (default: kg_enriched.jsonl)",
    )
    parser.add_argument(
        "--output",
        default="kg_normalized.jsonl",
        help="Output JSONL file (default: kg_normalized.jsonl)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N processed non-blank JSON lines (default: 1000)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point."""
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
    )

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.is_file():
        logging.error("Input file not found: %s", input_path)
        return 1

    if args.progress_every <= 0:
        logging.error("--progress-every must be > 0")
        return 1

    try:
        write_jsonl_incrementally(
            input_path=input_path,
            output_path=output_path,
            progress_every=args.progress_every,
        )
    except Exception:
        logging.exception("Normalization failed")
        return 1

    print(f"Output written to: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
