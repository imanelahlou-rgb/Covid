"""
Small runnable demo:
question -> span extraction -> Chroma retrieval -> pretty print
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from entity_extraction.hybrid_extractor import extract_spans_for_chroma_retrieval
from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_COLLECTION_HELP,
    CHROMA_ARGPARSE_PERSIST_HELP,
    ChromaCollectionNotFoundError,
    ChromaIndexIntegrityError,
    ChromaPersistCorruptError,
    print_final_resolved_chroma_settings,
    resolve_collection_name,
    resolve_persist_directory,
)
from dictionnaire.span_candidate_retrieval import (
    ChromaRetriever,
    pretty_print_retrieval,
    retrieve_candidates_for_spans,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run span-level Chroma retrieval demo.")
    parser.add_argument(
        "--question",
        default="Which household family 0001 had a last contact after 2021?",
        help="Question text to process.",
    )
    parser.add_argument(
        "--collection-name",
        default=None,
        help=CHROMA_ARGPARSE_COLLECTION_HELP,
    )
    parser.add_argument(
        "--persist-directory",
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k candidates per span.",
    )
    parser.add_argument(
        "--no-lexical-id-channel",
        action="store_true",
        help="Disable where_document ID overlap channel (dense Chroma only).",
    )
    parser.add_argument(
        "--rule-only",
        action="store_true",
        help="Use rule-based mention extraction only (disable ERNIE/NER).",
    )
    parser.add_argument(
        "--hybrid-debug",
        action="store_true",
        help="Log hybrid extraction debug_trace to stderr.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    persist_path = resolve_persist_directory(args.persist_directory)
    collection_name = resolve_collection_name(args.collection_name)
    print_final_resolved_chroma_settings(
        script_tag="run_retrieval_demo",
        persist_path=persist_path,
        collection_name=collection_name,
    )

    kept_spans, hybrid_info = extract_spans_for_chroma_retrieval(
        args.question,
        debug=args.hybrid_debug,
        enable_ernie=not args.rule_only,
    )
    if args.hybrid_debug:
        sys.stderr.write(
            json.dumps(hybrid_info.get("debug_trace", []), ensure_ascii=False, indent=2) + "\n"
        )

    try:
        retriever = ChromaRetriever(
            collection_name=collection_name,
            persist_directory=str(persist_path),
            top_k=args.top_k,
        )
    except (
        ChromaCollectionNotFoundError,
        ChromaPersistCorruptError,
        ChromaIndexIntegrityError,
        FileNotFoundError,
    ) as ex:
        print(ex, file=sys.stderr)
        return 2
    retrieval = retrieve_candidates_for_spans(
        question=args.question,
        spans=kept_spans,
        retriever=retriever,
        top_k=args.top_k,
        use_lexical_id_channel=not args.no_lexical_id_channel,
    )
    pretty_print_retrieval(retrieval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
