"""
Clean, reproducible builder for a final Chroma-ready dictionary JSONL.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from normalization_shared import normalize_text

DEFAULT_MODEL = "multi-qa-MiniLM-L6-cos-v1"
USELESS_VALUES = {"", "n/a", "na", "none", "null", "unknown", "-", "_"}


@dataclass
class UriAccumulator:
    uri: str
    labels: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _string_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
        return out
    return []


def _select_uri(row: dict[str, Any]) -> str:
    uri = row.get("uri")
    if isinstance(uri, str) and uri.strip():
        return uri.strip()
    return ""


def _is_useful_text(text: str) -> bool:
    n = normalize_text(text)
    return bool(n) and n not in USELESS_VALUES


def _dedupe_keep_order(values: list[str], *, by_normalized: bool) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        candidate = raw.strip()
        if not candidate:
            continue
        key = normalize_text(candidate) if by_normalized else candidate
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _best_label_from_row(row: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    candidates.extend(_string_values(row.get("label")))
    candidates.extend(_string_values(row.get("main_label")))
    candidates.extend(_string_values(row.get("preferred_label")))
    candidates.extend(_string_values(row.get("title")))
    return [v for v in candidates if _is_useful_text(v)]


def _aliases_from_row(row: dict[str, Any]) -> list[str]:
    aliases: list[str] = []
    for key in ("aliases", "alias", "synonyms", "synonyms_normalized", "alt_labels"):
        aliases.extend(_string_values(row.get(key)))
    return [v for v in aliases if _is_useful_text(v)]


def _descriptions_from_row(row: dict[str, Any]) -> list[str]:
    descriptions: list[str] = []
    for key in ("description", "description_normalized", "definition", "comment"):
        descriptions.extend(_string_values(row.get(key)))
    return [v for v in descriptions if _is_useful_text(v)]


def merge_sources_by_uri(*sources: list[dict[str, Any]]) -> dict[str, UriAccumulator]:
    merged: dict[str, UriAccumulator] = {}
    for rows in sources:
        for row in rows:
            uri = _select_uri(row)
            if not uri:
                continue
            acc = merged.setdefault(uri, UriAccumulator(uri=uri))
            acc.labels.extend(_best_label_from_row(row))
            acc.aliases.extend(_aliases_from_row(row))
            acc.descriptions.extend(_descriptions_from_row(row))
    return merged


def build_text(acc: UriAccumulator, description_max_chars: int) -> tuple[str, str, list[str], str]:
    labels = _dedupe_keep_order(acc.labels, by_normalized=True)
    aliases = _dedupe_keep_order(acc.aliases, by_normalized=True)
    descriptions = _dedupe_keep_order(acc.descriptions, by_normalized=False)

    main_label = labels[0] if labels else ""
    if not main_label:
        main_label = acc.uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        if not _is_useful_text(main_label):
            main_label = acc.uri

    norm_main = normalize_text(main_label)
    filtered_aliases = [a for a in aliases if normalize_text(a) != norm_main]

    description = descriptions[0] if descriptions else ""
    if description and len(description) > description_max_chars:
        description = description[: description_max_chars - 3].rstrip() + "..."

    parts = [main_label] + filtered_aliases
    if description:
        parts.append(description)
    parts = [p.strip() for p in parts if _is_useful_text(p)]
    final_text = " | ".join(parts)
    final_normalized = normalize_text(final_text)
    return final_text, final_normalized, filtered_aliases, description


def load_embedding_lookup(path: Path) -> dict[str, list[dict[str, Any]]]:
    rows = load_jsonl(path)
    by_uri: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        uri = _select_uri(row)
        if not uri:
            continue
        if "embedding" not in row:
            continue
        by_uri.setdefault(uri, []).append(row)
    return by_uri


def _is_vector(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(v, (int, float)) for v in value)


def _find_reusable_embedding(uri: str, text: str, lookup: dict[str, list[dict[str, Any]]]) -> list[float] | None:
    for row in lookup.get(uri, []):
        row_text = row.get("text")
        row_emb = row.get("embedding")
        if isinstance(row_text, str) and row_text == text and _is_vector(row_emb):
            return [float(x) for x in row_emb]
    return None


def encode_texts(model_name: str, texts: list[str], batch_size: int) -> list[list[float]]:
    if not texts:
        return []
    model = SentenceTransformer(model_name, device="cpu")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return [[float(x) for x in vec.tolist()] for vec in vectors]


def build_final_dictionary(
    base_dict_path: Path,
    normalized_dict_path: Path,
    embedding_dict_path: Path,
    output_path: Path,
    model_name: str,
    batch_size: int,
    description_max_chars: int,
) -> None:
    print(f"[INFO] Loading base dictionary: {base_dict_path}")
    base_rows = load_jsonl(base_dict_path)
    print(f"[INFO] Loading normalized dictionary: {normalized_dict_path}")
    normalized_rows = load_jsonl(normalized_dict_path)
    print(f"[INFO] Loading embedding dictionary: {embedding_dict_path}")
    embedding_lookup = load_embedding_lookup(embedding_dict_path)

    merged = merge_sources_by_uri(base_rows, normalized_rows)
    print(f"[INFO] Unique URIs after merge: {len(merged)}")

    draft_rows: list[dict[str, Any]] = []
    missing_embedding_texts: list[str] = []
    missing_embedding_indices: list[int] = []
    reused_count = 0

    for uri in sorted(merged.keys()):
        acc = merged[uri]
        text, normalized_text, aliases, description = build_text(acc, description_max_chars)
        reusable = _find_reusable_embedding(uri, text, embedding_lookup)

        row = {
            "uri": uri,
            "text": text,
            "normalized": normalized_text,
            "embedding": reusable,
            "metadata": {
                "main_label": text.split(" | ", 1)[0] if text else "",
                "aliases": aliases,
                "description": description,
                "embedding_source": "reused" if reusable is not None else "recomputed",
            },
        }
        draft_rows.append(row)
        if reusable is None:
            missing_embedding_indices.append(len(draft_rows) - 1)
            missing_embedding_texts.append(text)
        else:
            reused_count += 1

    print(f"[INFO] Embeddings reused: {reused_count}")
    print(f"[INFO] Embeddings to recompute: {len(missing_embedding_texts)}")

    if missing_embedding_texts:
        print(f"[INFO] Encoding with model: {model_name} (CPU, batch_size={batch_size})")
        recomputed = encode_texts(model_name, missing_embedding_texts, batch_size)
        for idx, vec in zip(missing_embedding_indices, recomputed):
            draft_rows[idx]["embedding"] = vec

    final_rows: list[dict[str, Any]] = []
    for row in draft_rows:
        final_rows.append(
            {
                "uri": row["uri"],
                "text": row["text"],
                "normalized": row["normalized"],
                "embedding": row["embedding"],
                "metadata": row["metadata"],
            }
        )

    write_jsonl(output_path, final_rows)
    print(f"[INFO] Wrote final Chroma dictionary: {output_path}")
    print(f"[INFO] Final rows: {len(final_rows)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build clean Chroma-ready dictionary JSONL.")
    parser.add_argument("--base-dict", required=True, help="Path to base dictionary JSONL.")
    parser.add_argument("--normalized-dict", required=True, help="Path to normalized dictionary JSONL.")
    parser.add_argument("--embedding-dict", required=True, help="Path to embedding dictionary JSONL.")
    parser.add_argument("--output", required=True, help="Output path for final Chroma dictionary JSONL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"SentenceTransformer model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--batch-size", type=int, default=128, help="Embedding encode batch size.")
    parser.add_argument(
        "--description-max-chars",
        type=int,
        default=300,
        help="Max characters kept for description in text field.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_final_dictionary(
        base_dict_path=Path(args.base_dict),
        normalized_dict_path=Path(args.normalized_dict),
        embedding_dict_path=Path(args.embedding_dict),
        output_path=Path(args.output),
        model_name=args.model,
        batch_size=args.batch_size,
        description_max_chars=args.description_max_chars,
    )


if __name__ == "__main__":
    main()

