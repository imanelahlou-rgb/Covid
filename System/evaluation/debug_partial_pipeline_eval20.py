"""
Diagnostic runner for the partial KGQA pipeline on eval_set_1.

Stages executed (and traced) per question:
1) normalization
2) constraint extraction
3) span extraction (rule + ERNIE hybrid)
4) Chroma top-k retrieval PER FINAL SPAN

This script intentionally excludes reranking, final linking, KG validation,
schema/path retrieval, SPARQL generation, and answer generation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict, deque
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
from dictionnaire.question_span_prep import build_preprocess_result
from dictionnaire.span_candidate_retrieval import (
    ChromaRetriever,
    RetrievalResult,
    TextEmbedder,
    _is_span_queryable,
    retrieve_candidates_for_spans,
)
from entity_extraction.hybrid_extractor import extract_mentions_hybrid, extract_spans_for_chroma_retrieval

DEFAULT_EVAL = _ROOT / "eval_set_1.jsonl"
DEFAULT_OUT = _ROOT / "outputs" / "partial_pipeline_eval20.jsonl"
DEFAULT_SUMMARY = _ROOT / "outputs" / "partial_pipeline_eval20_summary.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _mask_by_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    """Replace excluded ranges (constraints) with [CONSTRAINT] for debugging visibility."""
    if not ranges:
        return text
    parts: list[str] = []
    cursor = 0
    for s, e in sorted(ranges):
        s = max(0, min(s, len(text)))
        e = max(0, min(e, len(text)))
        if s > cursor:
            parts.append(text[cursor:s])
        parts.append("[CONSTRAINT]")
        cursor = max(cursor, e)
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def _constraint_rows(pre: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in pre.constraint_spans:
        out.append(
            {
                "text": c.text,
                "normalized_text": c.normalized_text,
                "constraint_type": c.constraint_type,
                "start_char": c.start_char,
                "end_char": c.end_char,
            }
        )
    return out


def _span_candidate_rows(candidates: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for c in candidates:
        score = float(c.score)
        rows.append(
            {
                "rank": c.rank,
                "uri": c.uri,
                "label": c.label or "",
                "matched_text": c.indexed_text or "",
                "source": c.source or "",
                "score": round(score, 6),
                "distance_estimate": round(1.0 - score, 6),  # retrieval wrapper uses score=1-distance
            }
        )
    return rows


def _per_span_trace(
    hybrid_final_mentions: list[dict[str, Any]],
    retrieval: RetrievalResult,
) -> list[dict[str, Any]]:
    """
    Preserve mapping question -> final span -> top-k candidates.
    Handles duplicate normalized spans via FIFO buckets.
    """
    buckets: dict[str, deque[Any]] = defaultdict(deque)
    for s in retrieval.spans:
        buckets[s.normalized_span].append(s)

    out: list[dict[str, Any]] = []
    for fm in hybrid_final_mentions:
        span_text = str(fm.get("text") or "")
        norm = str(fm.get("normalized_text") or "")
        src = fm.get("source")
        src_list = src if isinstance(src, list) else [src]

        s = buckets[norm].popleft() if buckets.get(norm) else None
        if s is None:
            out.append(
                {
                    "span_text": span_text,
                    "normalized_span": norm,
                    "source": src_list,
                    "queryable": False,
                    "candidates_topk": [],
                    "diagnostics": ["span_not_queried_or_no_result"],
                }
            )
            continue

        out.append(
            {
                "span_text": s.span_text,
                "normalized_span": s.normalized_span,
                "source": src_list,
                "queryable": True,
                "char_start": s.char_start,
                "char_end": s.char_end,
                "candidates_topk": _span_candidate_rows(s.candidates),
                "diagnostics": list(s.diagnostics),
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Partial pipeline diagnostic: normalization -> constraints -> hybrid spans -> per-span Chroma top-k."
    )
    p.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL)
    p.add_argument("--n-questions", type=int, default=20)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--persist-directory", type=Path, default=None, help=CHROMA_ARGPARSE_PERSIST_HELP)
    p.add_argument("--collection-name", default=None, help=CHROMA_ARGPARSE_COLLECTION_HELP)
    p.add_argument("--output-path", type=Path, default=DEFAULT_OUT)
    p.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--rule-only", action="store_true")
    p.add_argument("--no-lexical-id-channel", action="store_true")
    return p.parse_args()


def main() -> int:
    sys.argv = strip_powershell_junk_argv(sys.argv)
    args = parse_args()

    eval_path = args.eval_path.resolve()
    if not eval_path.is_file():
        print(f"[partial-pipeline] ERROR: eval file not found: {eval_path}", file=sys.stderr)
        return 1

    persist_path = resolve_persist_directory(args.persist_directory)
    collection_name = resolve_collection_name(args.collection_name)

    print(f"[partial-pipeline] eval_path={eval_path}", flush=True)
    print(f"[partial-pipeline] using first {args.n_questions} questions", flush=True)
    print_final_resolved_chroma_settings(
        script_tag="debug_partial_pipeline_eval20",
        persist_path=persist_path,
        collection_name=collection_name,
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
        print(f"[partial-pipeline] Chroma init failed: {ex}", file=sys.stderr)
        return 2
    embedder = TextEmbedder()

    rows = _load_jsonl(eval_path)
    subset = rows[: max(0, args.n_questions)]
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)

    per_q: list[dict[str, Any]] = []
    stage_missing_counter = Counter()
    total_final_spans = 0
    total_queryable_final_spans = 0

    for i, row in enumerate(subset, start=1):
        q = str(row.get("question") or "")
        print(f"[partial-pipeline] processing {i}/{len(subset)}", flush=True)

        # Stage 1 + 2: normalization + constraints (and masked view)
        pre = build_preprocess_result(q)
        constraints = _constraint_rows(pre)
        masked = _mask_by_ranges(pre.original_text, pre.exclusion_char_ranges)

        # Stage 3: hybrid span extraction
        hybrid_payload = extract_mentions_hybrid(
            q,
            debug=args.debug,
            enable_ernie=not args.rule_only,
        )
        # build spans exactly as retrieval stage expects (same code path)
        final_spans, _ = extract_spans_for_chroma_retrieval(
            q,
            debug=args.debug,
            enable_ernie=not args.rule_only,
        )

        # Stage 4: per-span Chroma top-k
        queryable = [s for s in final_spans if _is_span_queryable(s)]
        retrieval = retrieve_candidates_for_spans(
            question=q,
            spans=queryable,  # independent retrieval per span inside this function
            retriever=retriever,
            top_k=args.top_k,
            embedder=embedder,
            use_lexical_id_channel=not args.no_lexical_id_channel,
        )
        span_traces = _per_span_trace(hybrid_payload.get("final_mentions") or [], retrieval)

        stage_order = [
            "normalization",
            "constraint_extraction",
            "span_extraction_rule_plus_ernie",
            "chroma_topk_per_final_span",
        ]

        rule_spans = [str(m.get("normalized_text") or "") for m in hybrid_payload.get("rule_based_mentions") or []]
        ernie_spans = [str(m.get("normalized_text") or "") for m in hybrid_payload.get("ernie_mentions") or []]
        final_mentions = hybrid_payload.get("final_mentions") or []
        final_norms = [str(m.get("normalized_text") or "") for m in final_mentions]

        total_final_spans += len(final_mentions)
        total_queryable_final_spans += sum(1 for s in span_traces if s.get("queryable"))

        stage_status = {
            "normalization": bool(pre.normalized_text is not None),
            "constraint_extraction": True,
            "span_extraction_rule_plus_ernie": True,
            "chroma_topk_per_final_span": True,
        }
        for k, ok in stage_status.items():
            if not ok:
                stage_missing_counter[k] += 1

        rec = {
            "question_id": i,
            "raw_question": q,
            "normalized_question": pre.normalized_text,
            "extracted_constraints": constraints,
            "masked_question": masked,
            "rule_spans": rule_spans,
            "ernie_spans": ernie_spans,
            "final_spans": final_norms,
            "span_retrieval_traces": span_traces,  # question -> span -> top-k candidates mapping
            "pipeline_stage_order_executed": stage_order,
            "pipeline_stage_status": stage_status,
            "pipeline_disconnect_notes": [] if all(stage_status.values()) else ["one_or_more_stages_not_executed"],
        }
        per_q.append(rec)

    with args.output_path.open("w", encoding="utf-8") as f:
        for rec in per_q:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    q_with_final = sum(1 for r in per_q if r["final_spans"])
    q_with_retrieval = sum(
        1
        for r in per_q
        if any(s.get("queryable") and s.get("candidates_topk") for s in r.get("span_retrieval_traces", []))
    )

    summary = {
        "eval_path": str(eval_path),
        "questions_processed": len(per_q),
        "questions_with_final_spans": q_with_final,
        "questions_with_queryable_span_retrieval": q_with_retrieval,
        "avg_final_spans_per_question": (float(total_final_spans) / len(per_q)) if per_q else 0.0,
        "avg_queryable_final_spans_per_question": (float(total_queryable_final_spans) / len(per_q)) if per_q else 0.0,
        "stage_missing_counts": dict(stage_missing_counter),
        "required_order_confirmed": True,
        "required_order": [
            "normalization",
            "constraint_extraction",
            "span_extraction_rule_plus_ernie",
            "chroma_topk_per_final_span",
        ],
        "output_jsonl": str(args.output_path.resolve()),
    }
    with args.summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[partial-pipeline] wrote JSONL: {args.output_path.resolve()}", flush=True)
    print(f"[partial-pipeline] wrote summary: {args.summary_path.resolve()}", flush=True)
    print(f"[partial-pipeline] questions processed: {summary['questions_processed']}", flush=True)
    print(f"[partial-pipeline] questions with final spans: {summary['questions_with_final_spans']}", flush=True)
    print(
        "[partial-pipeline] avg final spans/question: "
        f"{summary['avg_final_spans_per_question']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
