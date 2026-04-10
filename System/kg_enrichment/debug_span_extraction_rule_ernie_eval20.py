"""
Span-only debug experiment on eval_set_1 (first N questions, default 20).

Pipeline tested here (only):
question -> rule-based spans + ERNIE spans -> simple merge/filter -> final spans

No Chroma retrieval, linking, reranking, KG validation, or downstream QA.

Run (from project root):
    python -m kg_enrichment.debug_span_extraction_rule_ernie_eval20
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dictionnaire.cli_argv import strip_powershell_junk_argv
from dictionnaire.shared_normalize import normalize_text
from entity_extraction.hybrid_extractor import extract_mentions_hybrid

STOPWORDS = {
    "a",
    "an",
    "the",
    "for",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "from",
    "with",
    "and",
    "or",
}
EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")
WORD_RE = re.compile(r"\w", flags=re.UNICODE)
ANGLED_URI_RE = re.compile(r"<(https?://[^>]+)>")

DEFAULT_EVAL_PATH = _ROOT / "eval_set_1.jsonl"
DEFAULT_JSONL = _ROOT / "outputs" / "span_extraction_rule_ernie_eval20.jsonl"
DEFAULT_SUMMARY = _ROOT / "outputs" / "span_extraction_rule_ernie_eval20_summary.json"
DEFAULT_REPORT = _ROOT / "outputs" / "span_extraction_rule_ernie_eval20_report.md"


def _clean_text(text: str) -> str:
    t = EDGE_PUNCT_RE.sub("", text or "").strip()
    return normalize_text(t)


def _is_noise_span(norm: str) -> bool:
    if not norm:
        return True
    if len(norm) <= 1:
        return True
    toks = [t for t in norm.split() if t]
    if not toks:
        return True
    if len(toks) == 1 and toks[0] in STOPWORDS:
        return True
    if all(t in STOPWORDS for t in toks):
        return True
    if len(toks) > 8 and not any(ch.isdigit() for ch in norm):
        return True
    if len(norm) > 90 and not any(ch.isdigit() for ch in norm):
        return True
    if WORD_RE.search(norm) is None:
        return True
    return False


def _to_norm_map(items: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for it in items:
        raw = str(it.get("text") or "").strip()
        norm = _clean_text(raw)
        if _is_noise_span(norm):
            continue
        prev = out.get(norm)
        score = it.get("score")
        if prev is None or len(raw) > len(prev.get("text", "")):
            out[norm] = {
                "text": raw,
                "normalized_text": norm,
                "source": source,
                "score": float(score) if isinstance(score, (int, float)) else None,
            }
    return out


def _merge_spans_simple(
    rule_mentions: list[dict[str, Any]],
    ernie_mentions: list[dict[str, Any]],
    *,
    ernie_strong_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Simple deterministic merge:
    1) spans seen in both
    2) strong ERNIE spans
    3) rule-based fallback spans
    """
    rule_map = _to_norm_map(rule_mentions, "rule_based")
    ernie_map = _to_norm_map(ernie_mentions, "ernie")

    both_keys = sorted(set(rule_map) & set(ernie_map))
    ernie_only_keys = sorted(
        k
        for k, v in ernie_map.items()
        if k not in both_keys and (v.get("score") or 0.0) >= ernie_strong_threshold
    )
    rule_only_keys = sorted(
        k for k in rule_map if k not in both_keys and k not in set(ernie_only_keys)
    )

    final: list[dict[str, Any]] = []
    for k in both_keys:
        r = rule_map[k]
        e = ernie_map[k]
        txt = e["text"] if len(e["text"]) >= len(r["text"]) else r["text"]
        final.append(
            {
                "text": txt,
                "normalized_text": k,
                "source": ["rule_based", "ernie"],
                "priority": "both",
                "ernie_score": e.get("score"),
            }
        )
    for k in ernie_only_keys:
        e = ernie_map[k]
        final.append(
            {
                "text": e["text"],
                "normalized_text": k,
                "source": ["ernie"],
                "priority": "ernie_strong",
                "ernie_score": e.get("score"),
            }
        )
    for k in rule_only_keys:
        r = rule_map[k]
        final.append(
            {
                "text": r["text"],
                "normalized_text": k,
                "source": ["rule_based"],
                "priority": "rule_fallback",
                "ernie_score": None,
            }
        )

    removed: list[dict[str, Any]] = []
    for m in (rule_mentions + ernie_mentions):
        t = str(m.get("text") or "").strip()
        n = _clean_text(t)
        if _is_noise_span(n):
            removed.append({"text": t, "normalized_text": n, "reason": "noise_filter"})
    return final, removed


def _load_eval_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _gold_uris_from_sparql(sparql: str) -> list[str]:
    if not sparql:
        return []
    return list(dict.fromkeys(ANGLED_URI_RE.findall(sparql)))


def _print_question_block(idx: int, total: int, rec: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(f"QUESTION {idx}/{total}")
    print("=" * 72)
    print(rec["question"])

    print("\nRULE CANDIDATE SPANS")
    for s in rec["rule_spans"]:
        print(f" - {s}")

    print("\nERNIE SPANS")
    if not rec["ernie_spans"]:
        print(" - (none)")
    else:
        for s in rec["ernie_spans"]:
            print(f" - {s}")

    print("\nFINAL MERGED/FILTERED SPANS")
    if not rec["final_spans"]:
        print(" - (none)")
    else:
        for s in rec["final_spans"]:
            print(f" - {s}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Span extraction only: rule + ERNIE on first 20 eval_set_1 questions."
    )
    p.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    p.add_argument("--n-questions", type=int, default=20)
    p.add_argument("--ernie-strong-threshold", type=float, default=0.65)
    p.add_argument("--output-jsonl", type=Path, default=DEFAULT_JSONL)
    p.add_argument("--output-summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--output-report", type=Path, default=DEFAULT_REPORT)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main() -> int:
    sys.argv = strip_powershell_junk_argv(sys.argv)
    args = parse_args()

    eval_path = args.eval_path.resolve()
    if not eval_path.is_file():
        print(f"[span-debug] ERROR: eval file not found: {eval_path}", file=sys.stderr)
        return 1

    print(f"[span-debug] loading dataset: {eval_path}")
    rows = _load_eval_rows(eval_path)
    subset = rows[: max(0, args.n_questions)]
    print(f"[span-debug] using first {len(subset)} questions")

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)

    question_records: list[dict[str, Any]] = []
    for i, row in enumerate(subset, start=1):
        print(f"[span-debug] extracting spans for question {i}/{len(subset)}")
        q = str(row.get("question") or "")
        hybrid = extract_mentions_hybrid(q, debug=args.debug)
        rule_mentions = list(hybrid.get("rule_based_mentions") or [])
        ernie_mentions = list(hybrid.get("ernie_mentions") or [])

        final_spans, removed_noise = _merge_spans_simple(
            rule_mentions,
            ernie_mentions,
            ernie_strong_threshold=args.ernie_strong_threshold,
        )

        rule_spans = sorted(
            {
                m.get("normalized_text") or _clean_text(str(m.get("text") or ""))
                for m in rule_mentions
                if str(m.get("text") or "").strip()
            }
        )
        ernie_spans = sorted(
            {
                m.get("normalized_text") or _clean_text(str(m.get("text") or ""))
                for m in ernie_mentions
                if str(m.get("text") or "").strip()
            }
        )
        final_norm = [f["normalized_text"] for f in final_spans]

        rec: dict[str, Any] = {
            "question_id": i,
            "question": q,
            "rule_spans": rule_spans,
            "ernie_spans": ernie_spans,
            "final_spans": final_norm,
            "final_spans_with_meta": final_spans,
            "removed_noise_spans": removed_noise,
            "gold_spans": None,
            "gold_uris": _gold_uris_from_sparql(str(row.get("sparql") or "")),
            "metrics": None,
            "notes": "No explicit gold spans available in eval_set_1 rows; qualitative report only.",
        }
        question_records.append(rec)
        _print_question_block(i, len(subset), rec)

    with args.output_jsonl.open("w", encoding="utf-8") as jf:
        for rec in question_records:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_with_final = sum(1 for r in question_records if r["final_spans"])
    avg_final = (
        statistics.mean([len(r["final_spans"]) for r in question_records])
        if question_records
        else 0.0
    )
    summary = {
        "eval_path": str(eval_path),
        "questions_processed": len(question_records),
        "questions_with_at_least_one_final_span": n_with_final,
        "avg_final_spans_per_question": round(float(avg_final), 4),
        "metrics_available": False,
        "metrics_reason": "eval_set_1 does not provide explicit gold text spans",
        "outputs": {
            "jsonl": str(args.output_jsonl.resolve()),
            "summary": str(args.output_summary.resolve()),
            "report": str(args.output_report.resolve()),
        },
    }
    with args.output_summary.open("w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)

    report_lines = [
        "# Span Extraction Debug Report (Rule + ERNIE, eval_set_1 first N)",
        "",
        f"- Eval file: `{eval_path}`",
        f"- Questions processed: **{summary['questions_processed']}**",
        f"- Questions with >=1 final span: **{summary['questions_with_at_least_one_final_span']}**",
        f"- Average final spans/question: **{summary['avg_final_spans_per_question']}**",
        "- Metrics: **not computed** (no explicit gold text spans in eval_set_1)",
        "",
        "## Per-question quick view",
        "",
    ]
    for r in question_records:
        report_lines.append(f"### Q{r['question_id']}: {r['question']}")
        report_lines.append(f"- Rule spans ({len(r['rule_spans'])}): {r['rule_spans']}")
        report_lines.append(f"- ERNIE spans ({len(r['ernie_spans'])}): {r['ernie_spans']}")
        report_lines.append(f"- Final spans ({len(r['final_spans'])}): {r['final_spans']}")
        report_lines.append("")
    with args.output_report.open("w", encoding="utf-8") as rf:
        rf.write("\n".join(report_lines) + "\n")

    print("\n[span-debug] saved results")
    print(f"[span-debug] JSONL:   {args.output_jsonl.resolve()}")
    print(f"[span-debug] SUMMARY: {args.output_summary.resolve()}")
    print(f"[span-debug] REPORT:  {args.output_report.resolve()}")
    print("\n[span-debug] final summary")
    print(f" - total questions processed: {summary['questions_processed']}")
    print(
        " - questions with >=1 final span: "
        f"{summary['questions_with_at_least_one_final_span']}"
    )
    print(f" - avg final spans/question: {summary['avg_final_spans_per_question']}")
    print(" - metrics: unavailable (no explicit gold spans in eval_set_1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
