"""
Diagnostic script for Chroma persistence health.

Checks:
- persist directory exists
- PersistentClient opens
- collections can be listed
- target collection exists and count is readable
- one test query runs successfully
"""

from __future__ import annotations

import argparse
import json
import sys

from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_COLLECTION_HELP,
    CHROMA_ARGPARSE_PERSIST_HELP,
    ChromaCollectionNotFoundError,
    ChromaIndexIntegrityError,
    ChromaPersistCorruptError,
    RETRIEVAL_INDEX_BAD_MSG,
    describe_persist_state,
    get_collection_for_query,
    print_final_resolved_chroma_settings,
    resolve_collection_name,
    resolve_persist_directory,
    summarize_index_on_disk,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Chroma index health and queryability.")
    parser.add_argument(
        "--persist-directory",
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--collection-name",
        default=None,
        help=CHROMA_ARGPARSE_COLLECTION_HELP,
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON diagnostics.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    persist = resolve_persist_directory(args.persist_directory)
    collection_name = resolve_collection_name(args.collection_name)
    print_final_resolved_chroma_settings(
        script_tag="chroma_health_check",
        persist_path=persist,
        collection_name=collection_name,
        stream=sys.stderr if args.json else sys.stdout,
    )

    layout = summarize_index_on_disk(persist)
    report: dict[str, object] = {
        "persist_directory": str(persist),
        "collection_name": collection_name,
        "verdict": "UNKNOWN",
        "status": "unknown",
        "collections": [],
        "collection_exists": False,
        "collection_count": None,
        "row_count_ok": False,
        "segment_directory_count": layout.get("segment_directory_count"),
        "segment_index_files_detected": layout.get("segment_index_files_detected"),
        "non_sqlite_data_files_present": layout.get("non_sqlite_data_files_present"),
        "build_markers": layout.get("build_markers"),
        "test_query_ok": False,
        "error": None,
    }
    snapshot = describe_persist_state(persist, collection_name)
    report["collections"] = snapshot.get("available_collections", [])
    report["collection_exists"] = bool(snapshot.get("target_collection_exists"))

    try:
        collection = get_collection_for_query(
            persist,
            collection_name,
            phase="health-check",
        )
        count = collection.count()
        report["collection_count"] = int(count)
        report["collection_exists"] = True
        report["row_count_ok"] = count > 0
        report["test_query_ok"] = True
        report["status"] = "healthy"
        report["verdict"] = "OK"
        report["message"] = (
            "Collection exists, row count > 0, and smoke query succeeded."
        )
    except (
        ChromaPersistCorruptError,
        ChromaIndexIntegrityError,
        ChromaCollectionNotFoundError,
        FileNotFoundError,
        RuntimeError,
    ) as exc:
        report["status"] = "corrupted_or_unusable"
        report["verdict"] = "CORRUPTED"
        report["collection_exists"] = bool(snapshot.get("target_collection_exists"))
        report["collection_count"] = snapshot.get("target_collection_count")
        report["row_count_ok"] = bool(
            isinstance(snapshot.get("target_collection_count"), int)
            and snapshot.get("target_collection_count", 0) > 0
        )
        report["test_query_ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["message"] = (
            f"{RETRIEVAL_INDEX_BAD_MSG}\n"
            "Rebuild once (from project root), replacing the live index:\n"
            "  python -m dictionnaire.index_chroma_from_embeddings "
            "--confirm-delete-all-chroma-files"
        )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("--- Chroma health ---")
        print(f"Resolved persist path: {report['persist_directory']}")
        print(f"Collection name: {report['collection_name']!r}")
        print(f"Collection exists: {report['collection_exists']}")
        cnt = report["collection_count"]
        print(f"Row count: {cnt}")
        print(f"Row count OK (>0): {report['row_count_ok']}")
        print(f"Test query OK: {report['test_query_ok']}")
        print(f"Verdict: {report['verdict']}")
        print(f"(detail) Segment directory count: {report['segment_directory_count']}")
        print(f"(detail) Build markers: {report['build_markers']}")
        if report.get("error"):
            print(f"Error: {report['error']}", file=sys.stderr)
        if report.get("message"):
            print(report["message"])

    return 0 if report.get("verdict") == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
