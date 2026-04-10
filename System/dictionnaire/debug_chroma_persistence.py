#!/usr/bin/env python3
"""
Verify Chroma on-disk persistence and detect a corrupt / unreadable store.

Uses ``chromadb.PersistentClient(path=...)`` (Chroma 0.5.x in this project).

If you see HNSW errors such as "Cannot open header file", the persist directory is often
inconsistent; rebuild with a full persist reset::

    python -m dictionnaire.index_chroma_from_embeddings ^
      --reset-persist-directory --confirm-delete-all-chroma-files

Example::

    python -m dictionnaire.debug_chroma_persistence
    python -m dictionnaire.debug_chroma_persistence --persist-directory .\\chroma_kgqa_persistent_fresh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chromadb

from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_COLLECTION_HELP,
    CHROMA_ARGPARSE_PERSIST_HELP,
    describe_persist_state,
    list_collection_names,
    open_persistent_client,
    print_final_resolved_chroma_settings,
    resolve_collection_name,
    resolve_persist_directory,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Chroma persist directory, collections, and basic health."
    )
    parser.add_argument(
        "--persist-directory",
        type=Path,
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--collection-name",
        default=None,
        help=CHROMA_ARGPARSE_COLLECTION_HELP,
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON only.")
    args = parser.parse_args()

    persist = resolve_persist_directory(args.persist_directory)
    name = resolve_collection_name(args.collection_name)
    print_final_resolved_chroma_settings(
        script_tag="debug_chroma_persistence",
        persist_path=persist,
        collection_name=name,
        stream=sys.stderr if args.json else sys.stdout,
    )
    state = describe_persist_state(persist, name)

    if args.json:
        print(json.dumps(state, indent=2))
        if state.get("likely_corrupt") or state.get("chromadb_client_error"):
            return 2
        return 0 if state.get("target_collection_exists") else 1

    print(f"chromadb version: {chromadb.__version__}")
    print(f"API: PersistentClient(path=...) for local persistence (Chroma 0.5.x)")
    print(f"Resolved persist directory: {state['persist_path_resolved']}")
    print(f"Directory exists: {state['persist_path_exists']}")
    print(f"Target collection name: {name!r}")

    if state.get("chromadb_client_error"):
        print(f"\nERROR opening Chroma client: {state['chromadb_client_error']}")
        if state.get("likely_corrupt"):
            print(
                "This often indicates a corrupt or partial HNSW/SQLite store (e.g. interrupted index).\n"
                "Rebuild with a full persist reset:\n"
                "  python -m dictionnaire.index_chroma_from_embeddings "
                "--reset-persist-directory --confirm-delete-all-chroma-files"
            )
        return 2

    print(f"Available collections: {state['available_collections']}")
    print(f"Target collection exists: {state['target_collection_exists']}")
    if state.get("target_collection_count") is not None:
        print(f"Target collection row count: {state['target_collection_count']}")
    if state.get("target_collection_count_error"):
        print(f"Count / get_collection error: {state['target_collection_count_error']}")
        if state.get("likely_corrupt"):
            print(
                "\nCollection metadata exists but data read failed — store may be corrupt.\n"
                "Try full persist reset + re-index (command above)."
            )
            return 2

    if not state["persist_path_exists"]:
        print(
            "\nNo persist directory yet. Run indexing first, e.g.:\n"
            f'  python -m dictionnaire.index_chroma_from_embeddings --persist-directory "{persist}"',
            file=sys.stderr,
        )
        return 1
    if not state["target_collection_exists"]:
        try:
            client = open_persistent_client(persist)
            names = list_collection_names(client)
        except Exception as ex:
            print(f"\nCould not list collections: {ex!r}", file=sys.stderr)
            return 2
        print(
            f"\nCollection {name!r} not found. Available: {names}\n"
            "Index with matching --collection-name and --persist-directory.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
