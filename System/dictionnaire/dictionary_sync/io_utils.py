from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, TypeVar

from .models import BaseDictionaryEntry, LLMEnrichmentEntry, MergedDictionaryEntry

T = TypeVar("T")


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str) -> List[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows: List[dict] = []
    with p.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    p = Path(path)
    with p.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, payload: dict) -> None:
    p = Path(path)
    with p.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _base_from_dict(payload: dict) -> BaseDictionaryEntry:
    return BaseDictionaryEntry(**payload)


def _llm_from_dict(payload: dict) -> LLMEnrichmentEntry:
    return LLMEnrichmentEntry(**payload)


def load_base_entries(path: str) -> Dict[str, BaseDictionaryEntry]:
    return {row["uri"]: _base_from_dict(row) for row in read_jsonl(path)}


def load_llm_entries(path: str) -> Dict[str, LLMEnrichmentEntry]:
    return {row["uri"]: _llm_from_dict(row) for row in read_jsonl(path)}


def dump_base_entries(path: str, rows: Dict[str, BaseDictionaryEntry]) -> None:
    write_jsonl(path, (entry.to_dict() for entry in rows.values()))


def dump_llm_entries(path: str, rows: Dict[str, LLMEnrichmentEntry]) -> None:
    write_jsonl(path, (entry.to_dict() for entry in rows.values()))


def dump_merged_entries(path: str, rows: Dict[str, MergedDictionaryEntry]) -> None:
    write_jsonl(path, (entry.to_dict() for entry in rows.values()))
