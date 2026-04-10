"""
Minimal environment verification for Chroma on Windows.

Run:
    python test_chromadb_setup.py
"""

from __future__ import annotations

import gc
import shutil
import tempfile
import time
from pathlib import Path

import chromadb


def main() -> int:
    print(f"chromadb version: {chromadb.__version__}")
    tmpdir = tempfile.mkdtemp(prefix="chroma_setup_check_")
    collection = None
    client = None
    try:
        db_path = Path(tmpdir) / "chroma_test_db"
        client = chromadb.PersistentClient(path=str(db_path))
        collection = client.get_or_create_collection(name="setup_check_collection")

        collection.add(
            ids=["1"],
            embeddings=[[0.1, 0.2, 0.3, 0.4]],
            metadatas=[{"uri": "http://example.org/e/1", "label": "demo entity"}],
        )

        out = collection.query(
            query_embeddings=[[0.1, 0.2, 0.3, 0.4]],
            n_results=1,
            include=["metadatas", "distances"],
        )
        print("query ok:", out.get("metadatas", [[]])[0][0])
        print("Chroma setup verification passed.")
    finally:
        # Release references before removing files on Windows.
        collection = None
        client = None
        gc.collect()
        time.sleep(0.2)
        try:
            shutil.rmtree(tmpdir)
        except Exception as exc:
            print(f"Warning: could not fully clean temp directory: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
