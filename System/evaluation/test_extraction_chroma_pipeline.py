"""
End-to-end diagnostic: NEW span rules -> Chroma top-k retrieval on eval_set_1.jsonl.

Pipeline per question:
1) normalize / preprocess question
2) generate candidate spans (new canonical rules)
3) filter spans (new canonical rules)
4) query Chroma for each final span
5) print detailed debug trace
"""

from __future__ import annotations

import argparse
import json
import sys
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
    PROJECT_ROOT,
    print_final_resolved_chroma_settings,
    resolve_collection_name,
    resolve_persist_directory,
)
from dictionnaire.cli_argv import strip_powershell_junk_argv
from dictionnaire.question_span_prep import CandidateSpan
from dictionnaire.span_candidate_retrieval import (
    ChromaRetriever,
    TextEmbedder,
    _is_span_queryable,
    retrieve_candidates_for_spans,
)
from entity_extraction.span_extractor import SpanExtractor
from entity_extraction.utils import normalize_text

DEFAULT_EVAL = _ROOT / "eval_set_1.jsonl"
DEFAULT_OUT = _ROOT / "outputs" / "extraction_chroma_pipeline_debug.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _find_span_offsets(question: str, span_text: str, used_after: int = 0) -> tuple[int, int]:
    """
    Best-effort alignment for retrieval dataclass offsets.

    Retrieval logic does not depend on offsets; this is for diagnostics only.
    """
    q = question or ""
    st = (span_text or "").strip()
    if not st:
        return 0, 0
    q_low = q.casefold()
    st_low = st.casefold()
    idx = q_low.find(st_low, max(0, used_after))
    if idx >= 0:
        return idx, idx + len(st)
    idx = q_low.find(st_low)
    if idx >= 0:
        return idx, idx + len(st)
    return 0, 0


def _to_candidate_spans(question: str, final_spans: list[dict[str, str]]) -> list[CandidateSpan]:
    out: list[CandidateSpan] = []
    cursor = 0
    for item in final_spans:
        text = item.get("text", "") or ""
        norm = item.get("normalized", "") or normalize_text(text)
        s, e = _find_span_offsets(question, text, used_after=cursor)
        if e > s:
            cursor = e
        out.append(
            CandidateSpan(
                text=text,
                normalized_text=norm,
                token_start=0,
                token_end=0,
                char_start=s,
                char_end=e,
                gram_size=max(1, len(norm.split())),
                extraction_pattern=f"new_rules:{item.get('source', 'rule')}",
                dropped_reasons=[],
                kept=True,
            )
        )
    return out


def _print_block(
    question: str,
    normalized_question: str,
    raw_spans: list[str],
    final_spans: list[dict[str, str]],
    retrieval_result: Any,
) -> None:
    print("=" * 50)
    print(f"QUESTION: {question}")
    print(f"NORMALIZED: {normalized_question}")
    print()
    print("RAW SPANS:")
    if not raw_spans:
        print("- (none)")
    else:
        for s in raw_spans:
            print(f"- {s}")
    print()
    print("FINAL SPANS SENT TO CHROMA:")
    if not final_spans:
        print("- (none)")
    else:
        for s in final_spans:
            print(f"- {s['text']} (normalized={s['normalized']}, source={s['source']})")
    for span_row in final_spans:
        norm = span_row["normalized"]
        matched = next((x for x in retrieval_result.spans if x.normalized_span == norm), None)
        print()
        print(f"SPAN: {span_row['text']}")
        print(f"NORMALIZED SPAN: {norm}")
        print("TOP K CANDIDATES:")
        if matched is None or not matched.candidates:
            print("  (none)")
            continue
        for cand in matched.candidates:
            print(
                f"  {cand.rank}. label={cand.label or ''} | uri={cand.uri} | score={cand.score:.6f}"
            )
    print()
    print("=" * 50)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Test NEW span extraction rules with Chroma top-k retrieval."
    )
    p.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL)
    p.add_argument("--n-questions", type=int, default=20)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--persist-directory", type=Path, default=None, help=CHROMA_ARGPARSE_PERSIST_HELP)
    p.add_argument("--collection-name", default=None, help=CHROMA_ARGPARSE_COLLECTION_HELP)
    p.add_argument("--ontology-path", type=Path, default=None)
    p.add_argument("--output-path", type=Path, default=DEFAULT_OUT)
    p.add_argument("--quiet-console", action="store_true")
    return p.parse_args()


def main() -> int:
    sys.argv = strip_powershell_junk_argv(sys.argv)
    args = parse_args()

    eval_path = args.eval_path.expanduser()
    if not eval_path.is_absolute():
        eval_path = (PROJECT_ROOT / eval_path).resolve()
    else:
        eval_path = eval_path.resolve()
    if not eval_path.is_file():
        print(f"Eval file not found: {eval_path}", file=sys.stderr)
        return 1

    persist_path = resolve_persist_directory(args.persist_directory)
    collection_name = resolve_collection_name(args.collection_name)
    print(f"[test_extraction_chroma_pipeline] Resolved PROJECT_ROOT: {PROJECT_ROOT.resolve()}")
    print(f"[test_extraction_chroma_pipeline] Resolved embeddings path: N/A (retrieval-only script)")
    print(
        f"[test_extraction_chroma_pipeline] Resolved Chroma persist directory: "
        f"{persist_path.resolve()}"
    )
    print_final_resolved_chroma_settings(
        script_tag="test_extraction_chroma_pipeline",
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
        print(ex, file=sys.stderr)
        return 2

    ontology_path: str | None = None
    if args.ontology_path:
        ontology_candidate = args.ontology_path.expanduser()
        if not ontology_candidate.is_absolute():
            ontology_candidate = (PROJECT_ROOT / ontology_candidate).resolve()
        else:
            ontology_candidate = ontology_candidate.resolve()
        if not ontology_candidate.is_file():
            raise FileNotFoundError(f"Ontology file not found: {ontology_candidate}")
        ontology_path = str(ontology_candidate)
    extractor = SpanExtractor(ontology_path=ontology_path)
    embedder = TextEmbedder()

    rows = _load_jsonl(eval_path)
    subset = rows[: max(0, args.n_questions)]

    output_path = args.output_path.expanduser()
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()
    else:
        output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_f:
        for row in subset:
            question = str(row.get("question") or "")
            trace = extractor.extract_with_trace(question)
            normalized_q = str(trace["normalized_question"])
            raw_spans = list(trace["raw_generated_spans"])
            final_spans = list(trace["final_spans"])

            candidate_spans = _to_candidate_spans(question, final_spans)
            queryable = [s for s in candidate_spans if _is_span_queryable(s)]
            retrieval = retrieve_candidates_for_spans(
                question=question,
                spans=queryable,
                retriever=retriever,
                top_k=args.top_k,
                embedder=embedder,
                use_lexical_id_channel=True,
            )

            if not args.quiet_console:
                _print_block(
                    question=question,
                    normalized_question=normalized_q,
                    raw_spans=raw_spans,
                    final_spans=final_spans,
                    retrieval_result=retrieval,
                )

            out_rec = {
                "question": question,
                "normalized_question": normalized_q,
                "raw_generated_spans": raw_spans,
                "final_spans_sent_to_chroma": final_spans,
                "topk_by_span": [
                    {
                        "span_text": s.span_text,
                        "normalized_span": s.normalized_span,
                        "candidates": [
                            {
                                "rank": c.rank,
                                "uri": c.uri,
                                "label": c.label,
                                "score": c.score,
                                "source": c.source,
                                "indexed_text": c.indexed_text,
                            }
                            for c in s.candidates
                        ],
                        "diagnostics": s.diagnostics,
                        "trace": s.trace,
                    }
                    for s in retrieval.spans
                ],
            }
            out_f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    print(f"Wrote debug JSONL to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
