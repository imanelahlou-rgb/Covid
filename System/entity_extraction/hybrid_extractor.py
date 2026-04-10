"""
Hybrid mention extraction: rule-based n-gram spans + optional Hugging Face NER, then shared normalization and filtering.

Outputs are compatible with ``dictionnaire.span_candidate_retrieval.retrieve_candidates_for_spans``.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from dictionnaire.question_span_prep import (
    CandidateSpan,
    PreprocessResult,
    build_preprocess_result,
)
from dictionnaire.shared_normalize import normalize_text

from entity_extraction import config
from entity_extraction.ernie_extractor import ErnieMentionExtractor
from entity_extraction.span_extractor import SpanExtractor

logger = logging.getLogger(__name__)

_ernie_singleton: ErnieMentionExtractor | None = None


def _get_ernie_singleton() -> ErnieMentionExtractor:
    """
    Lazy shared extractor instance (one load per process).

    Call only when ``enable_ernie`` is true at the hybrid layer; ``config.ENABLE_ERNIE_EXTRACTION``
    only sets the default for callers that do not pass an explicit flag.
    """
    global _ernie_singleton
    if _ernie_singleton is None:
        _ernie_singleton = ErnieMentionExtractor(
            model_name_or_path=config.ERNIE_MODEL_NAME_OR_PATH,
            device=config.ERNIE_DEVICE,
            aggregation_strategy=config.ERNIE_AGGREGATION_STRATEGY,
        )
    return _ernie_singleton


def _copy_span(span: CandidateSpan) -> CandidateSpan:
    """Shallow copy so filter mutations do not affect cached rule-based results."""
    return replace(span, dropped_reasons=[], kept=True)


def _resolve_char_span(
    question: str,
    surface: str,
    start_hint: int | None,
    end_hint: int | None,
) -> tuple[int, int] | None:
    """Map a mention surface to character offsets in the original question."""
    st = surface.strip()
    if not st:
        return None
    if (
        start_hint is not None
        and end_hint is not None
        and 0 <= start_hint < end_hint <= len(question)
    ):
        chunk = question[start_hint:end_hint].strip()
        if chunk.casefold() == st.casefold():
            return (start_hint, end_hint)
    low = question.casefold()
    idx = low.find(st.casefold())
    if idx >= 0:
        return (idx, idx + len(st))
    return None


def _char_span_to_tokens(pre: PreprocessResult, char_start: int, char_end: int) -> tuple[int, int, int]:
    """Find inclusive token indices covering ``[char_start, char_end)``."""
    ts: int | None = None
    te: int | None = None
    for i, (a, b) in enumerate(pre.token_offsets):
        if min(b, char_end) > max(a, char_start):
            if ts is None:
                ts = i
            te = i
    if ts is None or te is None:
        return 0, 0, 1
    return ts, te, te - ts + 1


def _dict_to_candidate_span(
    pre: PreprocessResult,
    mention: dict[str, Any],
) -> CandidateSpan | None:
    """Build a ``CandidateSpan`` from an ERNIE/NER mention dict."""
    text = (mention.get("text") or "").strip()
    if not text:
        return None
    norm = normalize_text(text)
    start_hint = mention.get("start")
    end_hint = mention.get("end")
    aligned = _resolve_char_span(pre.original_text, text, start_hint, end_hint)
    if aligned is None:
        return None
    char_start, char_end = aligned
    ts, te, gram = _char_span_to_tokens(pre, char_start, char_end)
    label = mention.get("label") or "ner"
    pattern = f"ernie:{label}"
    return CandidateSpan(
        text=text,
        normalized_text=norm,
        token_start=ts,
        token_end=te,
        char_start=char_start,
        char_end=char_end,
        gram_size=gram,
        extraction_pattern=pattern,
        dropped_reasons=[],
        kept=True,
    )


def _rule_span_to_mention_dict(span: CandidateSpan) -> dict[str, Any]:
    return {
        "text": span.text,
        "normalized_text": span.normalized_text,
        "source": "rule_based",
        "start": span.char_start,
        "end": span.char_end,
        "label": span.extraction_pattern,
        "score": None,
    }


def _ernie_dict_to_public_mention(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    out["normalized_text"] = normalize_text(out.get("text") or "")
    return out


def extract_mentions_hybrid(
    question: str,
    debug: bool = False,
    enable_rule_based: bool | None = None,
    enable_ernie: bool | None = None,
    *,
    ernie_extractor: ErnieMentionExtractor | None = None,
) -> dict[str, Any]:
    """
    Extract mentions from rule-based spans, optional NER, merge, normalize, filter, and dedupe.

    Normalization uses ``dictionnaire.shared_normalize.normalize_text`` (same as Chroma lookup).

    When ``enable_rule_based`` / ``enable_ernie`` are omitted, ``entity_extraction.config`` defaults apply.

    Returns keys:
        ``question``, ``rule_based_mentions``, ``ernie_mentions``, ``merged_mentions_raw``,
        ``merged_mentions_normalized``, ``removed_mentions``, ``final_mentions``, ``debug_trace``.
    """
    rb = enable_rule_based if enable_rule_based is not None else config.ENABLE_RULE_BASED_EXTRACTION
    er = enable_ernie if enable_ernie is not None else config.ENABLE_ERNIE_EXTRACTION

    debug_trace: list[dict[str, Any]] = []
    empty = {
        "question": question,
        "rule_based_mentions": [],
        "ernie_mentions": [],
        "merged_mentions_raw": [],
        "merged_mentions_normalized": [],
        "removed_mentions": [],
        "final_mentions": [],
        "debug_trace": debug_trace,
    }
    if not (question or "").strip():
        debug_trace.append({"stage": "init", "detail": "empty_question"})
        return empty

    pre = build_preprocess_result(question)
    debug_trace.append(
        {
            "stage": "preprocess",
            "normalized_question": pre.normalized_text,
            "n_tokens": len(pre.tokens),
            "exclusion_ranges": pre.exclusion_char_ranges,
        }
    )

    rule_based_mentions: list[dict[str, Any]] = []
    extractor_trace: dict[str, Any] | None = None
    if rb:
        extractor_trace = SpanExtractor().extract_with_trace(question)
        for item in extractor_trace.get("final_spans", []):
            aligned = _resolve_char_span(
                pre.original_text,
                str(item.get("text", "")),
                None,
                None,
            )
            if aligned is None:
                continue
            rule_based_mentions.append(
                {
                    "text": str(item.get("text", "")),
                    "normalized_text": str(item.get("normalized", "")),
                    "source": item.get("source", "kg_rule"),
                    "start": aligned[0],
                    "end": aligned[1],
                    "label": f"kg:{item.get('type', 'concept')}",
                    "score": None,
                }
            )
        debug_trace.append(
            {
                "stage": "rule_based",
                "kept_count": len(rule_based_mentions),
                "span_summary": [m["text"] for m in rule_based_mentions],
                "structured_constraints": (extractor_trace or {}).get("structured_constraints", []),
            }
        )
    else:
        debug_trace.append({"stage": "rule_based", "skipped": True})

    ernie_mentions: list[dict[str, Any]] = []
    ernie_trace: dict[str, Any] = {"stage": "ernie"}
    if er:
        ext = ernie_extractor if ernie_extractor is not None else _get_ernie_singleton()
        try:
            raw_ernie = ext.extract(
                question,
                max_mentions=config.ERNIE_MAX_MENTIONS,
                debug=debug,
            )
            ernie_mentions = [_ernie_dict_to_public_mention(x) for x in raw_ernie]
        except Exception as ex:  # pragma: no cover
            logger.exception("ERNIE extraction raised unexpectedly: %s", ex)
            ernie_trace["error"] = repr(ex)
        ernie_trace["count"] = len(ernie_mentions)
        ernie_trace["surface_forms"] = [m["text"] for m in ernie_mentions]
        debug_trace.append(ernie_trace)
    else:
        ernie_trace["skipped"] = True
        ernie_trace["count"] = 0
        debug_trace.append(ernie_trace)

    merged_raw = [*rule_based_mentions, *[dict(m) for m in ernie_mentions]]
    for m in merged_raw:
        if "normalized_text" not in m or m.get("normalized_text") is None:
            m["normalized_text"] = normalize_text(m.get("text") or "")

    merged_normalized = [dict(m) for m in merged_raw]
    debug_trace.append(
        {
            "stage": "merge_normalize",
            "raw_count": len(merged_raw),
            "samples": [
                {"text": m.get("text"), "normalized": m.get("normalized_text")} for m in merged_raw[:8]
            ],
        }
    )

    combined_spans: list[CandidateSpan] = []
    sources_by_id: dict[int, set[str]] = {}

    if rb:
        for raw_m in rule_based_mentions:
            base = {
                "text": raw_m.get("text"),
                "normalized_text": raw_m.get("normalized_text"),
                "source": "rule_based",
                "start": raw_m.get("start"),
                "end": raw_m.get("end"),
                "label": raw_m.get("label"),
                "score": None,
            }
            csp = _dict_to_candidate_span(pre, base)
            if csp is None:
                continue
            csp = replace(csp, extraction_pattern=f"rule:{csp.extraction_pattern}")
            combined_spans.append(csp)
            sources_by_id.setdefault(id(csp), set()).add("rule_based")

    if er:
        for raw_m in ernie_mentions:
            base = {
                "text": raw_m.get("text"),
                "normalized_text": None,
                "source": "ernie",
                "start": raw_m.get("start"),
                "end": raw_m.get("end"),
                "label": raw_m.get("label"),
                "score": raw_m.get("score"),
            }
            csp = _dict_to_candidate_span(pre, base)
            if csp is None:
                debug_trace.append(
                    {
                        "stage": "ernie_align",
                        "dropped": raw_m.get("text"),
                        "reason": "char_span_unresolved",
                    }
                )
                continue
            combined_spans.append(csp)
            sources_by_id.setdefault(id(csp), set()).add("ernie")

    removed_mentions: list[dict[str, Any]] = []
    kept_spans = [s for s in combined_spans if normalize_text(s.text)]
    debug_trace.append(
        {
            "stage": "filter",
            "kept": len(kept_spans),
            "dropped": 0,
            "note": "legacy n-gram span filtering disabled; primary KG extractor is authoritative",
        }
    )

    # Deduplicate primarily on normalized_text; merge provenance and keep richest surface form.
    by_norm: dict[str, list[CandidateSpan]] = {}
    for sp in kept_spans:
        key = normalize_text(sp.normalized_text)
        by_norm.setdefault(key, []).append(sp)

    final_mentions: list[dict[str, Any]] = []
    for norm_key, group in sorted(by_norm.items(), key=lambda x: x[0]):
        merged_sources: set[str] = set()
        for sp in group:
            merged_sources |= sources_by_id.get(id(sp), set())
            parsed = _sources_from_extraction_pattern(sp.extraction_pattern)
            merged_sources |= parsed
        best = max(group, key=lambda s: (len(s.text.strip()), -abs(s.char_end - s.char_start)))
        sources_list = sorted(merged_sources)
        src_field: str | list[str] = sources_list[0] if len(sources_list) == 1 else sources_list
        final_mentions.append(
            {
                "text": best.text,
                "normalized_text": norm_key,
                "source": src_field,
                "start": best.char_start,
                "end": best.char_end,
                "label": best.extraction_pattern,
                "score": None,
            }
        )

    debug_trace.append(
        {
            "stage": "dedupe",
            "unique_normalized": len(final_mentions),
        }
    )

    return {
        "question": question,
        "rule_based_mentions": rule_based_mentions,
        "ernie_mentions": ernie_mentions,
        "merged_mentions_raw": merged_raw,
        "merged_mentions_normalized": merged_normalized,
        "removed_mentions": removed_mentions,
        "final_mentions": final_mentions,
        "debug_trace": debug_trace,
    }


def _candidate_spans_from_final_mentions(
    pre: PreprocessResult, final_mentions: list[dict[str, Any]]
) -> list[CandidateSpan]:
    """Rebuild ``CandidateSpan`` objects for Chroma retrieval (downstream contract)."""
    out: list[CandidateSpan] = []
    for m in final_mentions:
        text = (m.get("text") or "").strip()
        norm = normalize_text(m.get("normalized_text") or text)
        cs = int(m.get("start") or 0)
        ce = int(m.get("end") or 0)
        ts, te, gram = _char_span_to_tokens(pre, cs, ce)
        src = m.get("source")
        if isinstance(src, list):
            pat = "hybrid:" + "+".join(sorted(str(x) for x in src))
        else:
            pat = f"hybrid:{src}"
        out.append(
            CandidateSpan(
                text=text,
                normalized_text=norm,
                token_start=ts,
                token_end=te,
                char_start=cs,
                char_end=ce,
                gram_size=gram,
                extraction_pattern=pat,
                dropped_reasons=[],
                kept=True,
            )
        )
    return out


def _sources_from_extraction_pattern(pattern: str) -> set[str]:
    if pattern.startswith("rule:"):
        return {"rule_based"}
    if pattern.startswith("ernie:"):
        return {"ernie"}
    if pattern.startswith("hybrid:"):
        parts = pattern.split(":", 1)[-1].split("+")
        return {p for p in parts if p in ("rule_based", "ernie")}
    return set()


def extract_spans_for_chroma_retrieval(
    question: str,
    *,
    debug: bool = False,
    enable_rule_based: bool | None = None,
    enable_ernie: bool | None = None,
    ernie_extractor: ErnieMentionExtractor | None = None,
) -> tuple[list[CandidateSpan], dict[str, Any]]:
    """
    Run hybrid extraction respecting module config when flags are omitted.

    Returns candidate spans suitable for ``retrieve_candidates_for_spans``, plus the hybrid dict
    for optional logging.
    """
    payload = extract_mentions_hybrid(
        question,
        debug=debug,
        enable_rule_based=enable_rule_based,
        enable_ernie=enable_ernie,
        ernie_extractor=ernie_extractor,
    )
    pre = build_preprocess_result(question)
    spans = _candidate_spans_from_final_mentions(pre, payload["final_mentions"])
    return spans, payload


def extract_candidate_spans_hybrid_for_chroma(
    question: str,
    *,
    debug: bool = False,
) -> tuple[list[CandidateSpan], dict[str, Any]]:
    """
    Convenience alias: hybrid spans + trace using ``entity_extraction.config`` flags.
    """
    return extract_spans_for_chroma_retrieval(question, debug=debug)


def legacy_extract_candidate_spans_from_question_only(
    question: str,
) -> list[CandidateSpan]:
    """Rule-based only using primary KG extractor."""
    spans, _payload = extract_spans_for_chroma_retrieval(
        question,
        enable_ernie=False,
        enable_rule_based=True,
    )
    return spans
