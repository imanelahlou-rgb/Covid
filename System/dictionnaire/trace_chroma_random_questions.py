"""
Trace-level JSONL export: random questions -> spans -> Chroma retrieval (structured, no noisy logs).

Output: outputs/chroma_trace_10_questions.jsonl (default path configurable).
Does not modify retrieval, embeddings, or Chroma behavior.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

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
from dictionnaire.cli_argv import strip_powershell_junk_argv
from dictionnaire.question_span_prep import normalize_text
from entity_extraction.hybrid_extractor import extract_spans_for_chroma_retrieval
from dictionnaire.span_candidate_retrieval import (
    ChromaRetriever,
    RetrievedCandidate,
    TextEmbedder,
    _is_span_queryable,
    embed_text,
    extract_numeric_tokens,
    is_weak_lexical_span,
    lexical_id_seen_in_candidates,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL = ROOT / "eval_set_1.jsonl"
DEFAULT_OUT = ROOT / "outputs" / "chroma_trace_10_questions.jsonl"

_ANGLED_URI_RE = re.compile(r"<(https?://[^>]+)>")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def gold_uris_from_sparql(sparql: str) -> list[str]:
    if not sparql:
        return []
    return list(dict.fromkeys(_ANGLED_URI_RE.findall(sparql)))


def map_source_for_trace(raw: str | None) -> str:
    """Map internal Chroma metadata source to schema vocabulary."""
    if not raw:
        return "label"
    key = raw.strip().lower()
    mapping = {
        "label": "label",
        "alias": "synonym",
        "label_normalized": "label",
        "uri_local": "local_name_variant",
        "id_variant": "id_variant",
    }
    return mapping.get(key, key if key else "label")


def gold_hit_rank(gold_uris: list[str], candidates: list[RetrievedCandidate]) -> int | None:
    if not gold_uris:
        return None
    gold_set = set(gold_uris)
    for c in candidates:
        if c.uri in gold_set:
            return c.rank
    return None


def failure_reason_for_span(
    gold_uris: list[str],
    candidates: list[RetrievedCandidate],
    normalized_span: str,
    contains_digits: bool,
) -> str:
    if not gold_uris:
        return "none"
    if gold_hit_rank(gold_uris, candidates) is not None:
        return "none"
    if is_weak_lexical_span(normalized_span):
        return "bad_span"
    if contains_digits:
        if not lexical_id_seen_in_candidates(normalized_span, candidates):
            return "numeric_mismatch"
        return "semantic_confusion"
    return "missing_alias"


def id_variants_list(normalized_span: str, trace: dict[str, Any]) -> list[str]:
    v = trace.get("id_variants_for_where_document")
    if isinstance(v, list) and v:
        return [str(x) for x in v]
    toks = extract_numeric_tokens(normalized_span)
    out: list[str] = []
    for t in toks:
        from dictionnaire.dictionary_id_aliases import id_display_variants

        for x in id_display_variants(t):
            if x not in out:
                out.append(x)
    return out


def build_span_record(
    span: Any,
    gold_uris: list[str],
    retriever: ChromaRetriever,
    embedder: TextEmbedder,
    top_k: int,
    use_lexical_id_channel: bool,
) -> dict[str, Any]:
    raw = span.text
    norm = normalize_text(span.normalized_text)
    trace: dict[str, Any] = {}
    embedding = embed_text(norm, embedder=embedder)
    candidates = retriever.retrieve(
        embedding,
        query_text=norm,
        top_k=top_k,
        use_lexical_id_channel=use_lexical_id_channel,
        trace=trace,
    )

    gold_set = set(gold_uris)
    cand_rows: list[dict[str, Any]] = []
    for c in candidates:
        cand_rows.append(
            {
                "rank": c.rank,
                "uri": c.uri,
                "indexed_text": c.indexed_text or "",
                "source": map_source_for_trace(c.source),
                "score": float(c.score),
                "is_gold": bool(c.uri in gold_set),
            }
        )

    contains_digits = bool(trace.get("span_has_numeric"))
    hit_rank = gold_hit_rank(gold_uris, candidates)

    return {
        "raw_span": raw,
        "normalized_span": norm,
        "span_length": len(norm),
        "span_type": getattr(span, "extraction_pattern", "") or "unknown",
        "contains_digits": contains_digits,
        "id_variants": id_variants_list(norm, trace),
        "retrieval": {
            "dense_used": True,
            "lexical_used": bool(trace.get("lexical_id_channel_merged")),
            "candidates": cand_rows,
        },
        "evaluation": {
            "hit_at_1": hit_rank == 1 if hit_rank is not None else False,
            "hit_at_3": hit_rank is not None and hit_rank <= 3,
            "hit_at_5": hit_rank is not None and hit_rank <= 5,
            "failure_reason": failure_reason_for_span(
                gold_uris, candidates, norm, contains_digits
            ),
        },
    }


def main() -> int:
    sys.argv = strip_powershell_junk_argv(sys.argv)
    parser = argparse.ArgumentParser(description="Trace JSONL for random eval questions + Chroma.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-questions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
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
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-lexical-id-channel", action="store_true")
    parser.add_argument(
        "--rule-only",
        action="store_true",
        help="Disable ERNIE/NER; rule-based mention extraction only.",
    )
    parser.add_argument(
        "--embed-hybrid-trace",
        action="store_true",
        help="Include hybrid extraction debug fields on each JSON line.",
    )
    args = parser.parse_args()

    persist_path = resolve_persist_directory(args.persist_directory)
    collection_resolved = resolve_collection_name(args.collection_name)
    print_final_resolved_chroma_settings(
        script_tag="trace_chroma_random_questions",
        persist_path=persist_path,
        collection_name=collection_resolved,
    )

    t0 = time.perf_counter()
    items = load_jsonl(args.eval_path)
    if len(items) < args.n_questions:
        raise ValueError(f"Need at least {args.n_questions} questions, found {len(items)}")

    rng = random.Random(args.seed)
    sample = rng.sample(items, args.n_questions)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        retriever = ChromaRetriever(
            collection_name=collection_resolved,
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
    embedder = TextEmbedder()

    n_spans = 0
    with args.out_path.open("w", encoding="utf-8") as out_f:
        for item in sample:
            question = item.get("question", "") or ""
            sparql = item.get("sparql", "") or ""
            gold_uris = gold_uris_from_sparql(sparql)

            kept_spans, hybrid_info = extract_spans_for_chroma_retrieval(
                question,
                debug=args.embed_hybrid_trace,
                enable_ernie=not args.rule_only,
            )
            span_objs: list[dict[str, Any]] = []
            for span in kept_spans:
                if not _is_span_queryable(span):
                    continue
                span_objs.append(
                    build_span_record(
                        span,
                        gold_uris=gold_uris,
                        retriever=retriever,
                        embedder=embedder,
                        top_k=args.top_k,
                        use_lexical_id_channel=not args.no_lexical_id_channel,
                    )
                )
                n_spans += 1

            record: dict[str, Any] = {"question": question, "spans": span_objs}
            if args.embed_hybrid_trace:
                record["hybrid_extraction"] = {
                    k: v for k, v in hybrid_info.items() if not str(k).startswith("_")
                }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - t0
    n_q = len(sample)
    avg = elapsed / n_q if n_q else 0.0
    print(
        f"Processed {n_q} questions, {n_spans} spans, {elapsed:.2f}s total, "
        f"{avg:.2f}s avg/question -> {args.out_path.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
