"""
Optional ingestion script for final Chroma-ready dictionary JSONL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb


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


def ingest(
    dictionary_path: Path,
    persist_dir: Path,
    collection_name: str,
    batch_size: int,
) -> None:
    rows = load_jsonl(dictionary_path)
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(name=collection_name)

    ids: list[str] = []
    docs: list[str] = []
    embs: list[list[float]] = []
    metas: list[dict[str, Any]] = []

    inserted = 0
    for row in rows:
        uri = row.get("uri")
        text = row.get("text")
        normalized = row.get("normalized")
        embedding = row.get("embedding")
        if not isinstance(uri, str) or not uri:
            continue
        if not isinstance(text, str):
            continue
        if not isinstance(normalized, str):
            normalized = ""
        if not isinstance(embedding, list) or not embedding:
            continue

        ids.append(uri)
        docs.append(text)
        embs.append([float(x) for x in embedding])
        metas.append({"uri": uri, "normalized": normalized})

        if len(ids) >= batch_size:
            collection.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
            inserted += len(ids)
            print(f"[INFO] Upserted {inserted} rows...")
            ids, docs, embs, metas = [], [], [], []

    if ids:
        collection.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
        inserted += len(ids)

    print(f"[INFO] Done. Inserted {inserted} rows into collection '{collection_name}'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest final dictionary JSONL into ChromaDB.")
    parser.add_argument("--dictionary", required=True, help="Path to final Chroma dictionary JSONL.")
    parser.add_argument("--persist-dir", required=True, help="Chroma persistent directory.")
    parser.add_argument("--collection", default="kg_dictionary", help="Chroma collection name.")
    parser.add_argument("--batch-size", type=int, default=256, help="Upsert batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ingest(
        dictionary_path=Path(args.dictionary),
        persist_dir=Path(args.persist_dir),
        collection_name=args.collection,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

