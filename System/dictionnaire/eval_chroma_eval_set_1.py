"""
Evaluate Chroma span retrieval on eval_set_1.jsonl: span extraction + top-k retrieval + gold hints.

Writes one JSON object per question to: outputs/chroma_eval_set_1_debug.jsonl (project root).
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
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
    describe_persist_state,
    print_final_resolved_chroma_settings,
    resolve_collection_name,
    resolve_persist_directory,
)
from dictionnaire.cli_argv import strip_powershell_junk_argv
from dictionnaire.question_span_prep import normalize_text
from entity_extraction.hybrid_extractor import extract_spans_for_chroma_retrieval
from dictionnaire.span_candidate_retrieval import (
    ChromaRetriever,
    TextEmbedder,
    _is_span_queryable,
    embed_text,
    extract_numeric_tokens,
    lexical_id_seen_in_candidates,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL = ROOT / "eval_set_1.jsonl"
DEFAULT_OUT = ROOT / "outputs" / "chroma_eval_set_1_debug.jsonl"
DEFAULT_PICKLE = Path(__file__).resolve().parent / "kg_normalized_embeddings.pkl"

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


def count_variants_per_uri(pickle_path: Path) -> dict[str, int]:
    if not pickle_path.is_file():
        return {}
    try:
        with pickle_path.open("rb") as f:
            data = pickle.load(f)
    except Exception:
        return {}
    if not isinstance(data, list):
        return {}
    counts: dict[str, int] = defaultdict(int)
    for rec in data:
        if not isinstance(rec, dict):
            continue
        u = str(rec.get("uri", "")).strip()
        t = rec.get("text")
        if u and isinstance(t, str) and t.strip():
            counts[u] += 1
    return dict(counts)


def question_priority_score(item: dict[str, Any]) -> tuple[int, int, int]:
    """Higher is better for selection."""
    q = item.get("question", "") or ""
    sparql = item.get("sparql", "") or ""
    score = 0
    ql = q.lower()
    if re.search(r"\b00\d{2,5}\b|\b\d{5}\b", q):
        score += 5
    if any(
        k in ql
        for k in (
            "household",
            "family",
            "visit",
            "course",
            "vaccination",
            "contact",
            "test",
            "senior",
            "person at risk",
            "calendar",
        )
    ):
        score += 2
    if len(q.split()) >= 14:
        score += 3
    if "COUNT" in sparql:
        score += 1
    if "ASK" in sparql:
        score += 1
    if "SeniorPerson" in sparql or "PersonAtRisk" in sparql or "NonInfectedState" in sparql:
        score += 2
    gold_n = len(gold_uris_from_sparql(sparql))
    diversity = 1 if gold_n >= 2 else 0
    return (score + diversity, gold_n, len(q))


def select_questions(items: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    del seed  # reserved for future stratified sampling
    scored = [(question_priority_score(it), i, it) for i, it in enumerate(items)]
    scored.sort(key=lambda x: (x[0][0], x[0][1], x[0][2]), reverse=True)
    out: list[dict[str, Any]] = []
    seen_i: set[int] = set()
    id_idx = [t for t in scored if re.search(r"\b00\d{2,4}\b|\b\d{5}\b", t[2].get("question", ""))]
    long_idx = [t for t in scored if len((t[2].get("question") or "").split()) >= 12]
    count_idx = [t for t in scored if "COUNT" in (t[2].get("sparql") or "")]

    # Prefer a mix: sweep ID-heavy, long, COUNT, then fill by global priority order
    for _, i, it in id_idx:
        if len(out) >= n:
            break
        if i not in seen_i:
            out.append(it)
            seen_i.add(i)
    for _, i, it in long_idx:
        if len(out) >= n:
            break
        if i not in seen_i:
            out.append(it)
            seen_i.add(i)
    for _, i, it in count_idx:
        if len(out) >= n:
            break
        if i not in seen_i:
            out.append(it)
            seen_i.add(i)
    for _, i, it in scored:
        if len(out) >= n:
            break
        if i not in seen_i:
            out.append(it)
            seen_i.add(i)
    return out[:n]


def gold_hit_rank(gold_uris: list[str], candidates: list[Any]) -> int | None:
    if not gold_uris:
        return None
    gold_set = set(gold_uris)
    for c in candidates:
        if c.uri in gold_set:
            return c.rank
    return None


def classify_failure(
    span_norm: str,
    gold_uris: list[str],
    candidates: list[Any],
    trace: dict[str, Any],
) -> str | None:
    if not gold_uris or gold_hit_rank(gold_uris, candidates) is not None:
        return None
    has_num = bool(trace.get("span_has_numeric"))
    id_overlap = lexical_id_seen_in_candidates(span_norm, candidates)
    if has_num and not id_overlap:
        return "numeric_mismatch_or_missing_alias"
    if has_num and id_overlap:
        return "semantic_confusion_id_present_but_wrong_uri"
    return "semantic_or_missing_alias"


def main() -> int:
    sys.argv = strip_powershell_junk_argv(sys.argv)
    parser = argparse.ArgumentParser(description="Chroma retrieval eval on eval_set_1.jsonl")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--out-path", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pickle-path", type=Path, default=DEFAULT_PICKLE)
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
    parser.add_argument("--n-questions", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-lexical-id-channel", action="store_true")
    parser.add_argument(
        "--rule-only",
        action="store_true",
        help="Disable ERNIE/NER; rule-based mention extraction only.",
    )
    parser.add_argument(
        "--embed-hybrid-trace",
        action="store_true",
        help="Include hybrid extraction debug payload in each output row.",
    )
    args = parser.parse_args()

    persist_path = resolve_persist_directory(args.persist_directory)
    collection_resolved = resolve_collection_name(args.collection_name)
    print_final_resolved_chroma_settings(
        script_tag="eval_chroma_eval_set_1",
        persist_path=persist_path,
        collection_name=collection_resolved,
    )

    items = load_jsonl(args.eval_path)
    selected = select_questions(items, args.n_questions, args.seed)
    uri_variants = count_variants_per_uri(args.pickle_path)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    def _print_chroma_recovery_hint() -> None:
        snap = describe_persist_state(persist_path, collection_resolved)
        print("\n[eval] Chroma diagnostic snapshot (persist path + collections):", file=sys.stderr)
        print(json.dumps(snap, indent=2, ensure_ascii=False), file=sys.stderr)
        print(
            "\n[eval] Recovery (clean atomic rebuild after corruption or missing collection):\n"
            "  1) python -m dictionnaire.index_chroma_from_embeddings "
            "--confirm-delete-all-chroma-files\n"
            "  2) python -m dictionnaire.debug_chroma_persistence\n"
            f"  Use the same --persist-directory / CHROMA_PERSIST_DIRECTORY as eval: {persist_path}\n",
            file=sys.stderr,
        )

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
        print(f"[eval] ChromaRetriever failed: {ex}", file=sys.stderr)
        _print_chroma_recovery_hint()
        return 2
    embedder = TextEmbedder()

    stats_spans = Counter()
    stats_with_gold = Counter()
    failure_patterns: Counter[str] = Counter()

    with args.out_path.open("w", encoding="utf-8") as out_f:
        for item in selected:
            question = item.get("question", "")
            sparql = item.get("sparql", "")
            gold_uris = gold_uris_from_sparql(sparql)

            kept_spans, hybrid_info = extract_spans_for_chroma_retrieval(
                question,
                debug=args.embed_hybrid_trace,
                enable_ernie=not args.rule_only,
            )
            span_payloads: list[dict[str, Any]] = []

            for span in kept_spans:
                if not _is_span_queryable(span):
                    continue
                norm = normalize_text(span.normalized_text)
                trace: dict[str, Any] = {}
                embedding = embed_text(norm, embedder=embedder)
                candidates = retriever.retrieve(
                    embedding,
                    query_text=norm,
                    top_k=args.top_k,
                    use_lexical_id_channel=not args.no_lexical_id_channel,
                    trace=trace,
                )

                cand_rows = []
                for c in candidates:
                    cand_rows.append(
                        {
                            "rank": c.rank,
                            "uri": c.uri,
                            "indexed_text": c.indexed_text or "",
                            "label_metadata": c.label or "",
                            "score": round(float(c.score), 6),
                            "source": c.source or "",
                            "indexed_variant_count_for_uri": uri_variants.get(c.uri, 0),
                        }
                    )

                hit_rank = gold_hit_rank(gold_uris, candidates)
                in1 = hit_rank == 1 if hit_rank is not None else False
                in3 = hit_rank is not None and hit_rank <= 3
                in5 = hit_rank is not None and hit_rank <= 5

                if gold_uris:
                    stats_with_gold["total"] += 1
                    if in1:
                        stats_with_gold["top1"] += 1
                    if in3:
                        stats_with_gold["top3"] += 1
                    if in5:
                        stats_with_gold["top5"] += 1
                stats_spans["total"] += 1
                if in1:
                    stats_spans["top1"] += 1
                if in3:
                    stats_spans["top3"] += 1
                if in5:
                    stats_spans["top5"] += 1

                fail_pat = classify_failure(norm, gold_uris, candidates, trace)
                if fail_pat:
                    failure_patterns[fail_pat] += 1

                span_payloads.append(
                    {
                        "span_text": span.text,
                        "normalized_span": norm,
                        "span_has_numeric": bool(trace.get("span_has_numeric")),
                        "numeric_tokens": extract_numeric_tokens(norm),
                        "lexical_id_channel_eligible": trace.get("lexical_id_channel_eligible"),
                        "lexical_id_channel_queried": trace.get("lexical_id_channel_queried"),
                        "lexical_id_channel_merged": trace.get("lexical_id_channel_merged"),
                        "id_variants_for_where_document": trace.get("id_variants_for_where_document", []),
                        "candidates": cand_rows,
                        "gold_uris": gold_uris,
                        "gold_hit_rank": hit_rank,
                        "gold_in_top1": in1 if gold_uris else None,
                        "gold_in_top3": in3 if gold_uris else None,
                        "gold_in_top5": in5 if gold_uris else None,
                        "failure_pattern": fail_pat,
                    }
                )

            record: dict[str, Any] = {
                "question": question,
                "sparql": sparql,
                "gold_uris": gold_uris,
                "n_spans_evaluated": len(span_payloads),
                "spans": span_payloads,
            }
            if args.embed_hybrid_trace:
                record["hybrid_extraction"] = {
                    k: v for k, v in hybrid_info.items() if not str(k).startswith("_")
                }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    total = stats_spans["total"] or 1
    wg = stats_with_gold["total"] or 1
    print("\n=== Span-level retrieval (all spans with gold defined per-span) ===")
    print(f"Total span evaluations: {stats_spans['total']}")
    print(f"Top-1 hit rate (all spans): {100.0 * stats_spans['top1'] / total:.2f}%")
    print(f"Top-3 hit rate (all spans): {100.0 * stats_spans['top3'] / total:.2f}%")
    print(f"Top-5 hit rate (all spans): {100.0 * stats_spans['top5'] / total:.2f}%")
    print("\n=== Span-level (only spans where question has ≥1 gold URI in SPARQL) ===")
    print(f"Spans in questions with gold: {stats_with_gold['total']}")
    print(f"Top-1 hit rate: {100.0 * stats_with_gold['top1'] / wg:.2f}%")
    print(f"Top-3 hit rate: {100.0 * stats_with_gold['top3'] / wg:.2f}%")
    print(f"Top-5 hit rate: {100.0 * stats_with_gold['top5'] / wg:.2f}%")

    print("\n=== Failure pattern counts (spans with gold, miss @5) ===")
    for k, v in failure_patterns.most_common():
        print(f"  {k}: {v}")

    print("\n=== Common failure themes (manual summary) ===")
    print(
        "- numeric_mismatch_or_missing_alias: ID-like span but no digit overlap in top-k texts → "
        "dictionary surface / padding / different ID wording vs question."
    )
    print(
        "- semantic_confusion_id_present_but_wrong_uri: digit overlap exists but gold URI not in top-k → "
        "dense retrieval + lexical merge still favor wrong entity."
    )
    print(
        "- semantic_or_missing_alias: non-ID span miss → class/person name ambiguity or missing synonyms."
    )

    print(f"\nWrote: {args.out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
