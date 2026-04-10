"""
Local CPU-friendly token-classification mention extractor (ERNIE-compatible interface).

Uses a Hugging Face ``token-classification`` pipeline with lazy model loading inside
``ErnieMentionExtractor``. If loading or inference fails, ``extract`` returns an empty
list and logs the reason (no crash).
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


class ErnieMentionExtractor:
    """
    Lazily loads a token-classification model and extracts entity mention strings.

    The default model id in ``entity_extraction.config`` is a compact NER checkpoint
    suitable for CPU; swap ``model_name_or_path`` for a true ERNIE token-classification
    model when available.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cpu",
        aggregation_strategy: str = "simple",
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.aggregation_strategy = aggregation_strategy
        self._pipeline: Any | None = None
        self._load_error: str | None = None

    def _ensure_pipeline(self) -> bool:
        if self._pipeline is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            import torch
            from transformers import AutoTokenizer, pipeline

            torch.set_grad_enabled(False)
            tok = AutoTokenizer.from_pretrained(self.model_name_or_path)
            # device=-1 requests CPU in older transformers; string "cpu" is also accepted.
            dev = self.device
            if dev.lower() == "cpu":
                dev_arg: int | str = -1
            else:
                dev_arg = dev
            self._pipeline = pipeline(
                "token-classification",
                model=self.model_name_or_path,
                tokenizer=tok,
                aggregation_strategy=self.aggregation_strategy,
                device=dev_arg,
            )
            logger.info(
                "ErnieMentionExtractor: loaded token-classification model %s on %s",
                self.model_name_or_path,
                self.device,
            )
            return True
        except Exception as ex:  # pragma: no cover - env-specific
            self._load_error = f"{type(ex).__name__}: {ex}"
            logger.error(
                "ErnieMentionExtractor: failed to load %s: %s",
                self.model_name_or_path,
                self._load_error,
            )
            self._pipeline = None
            return False

    def extract(
        self,
        question: str,
        max_mentions: int = 10,
        debug: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Run NER over ``question`` and return mention dicts.

        Each item matches the project convention:
        ``text``, ``normalized_text`` (None until hybrid step), ``source`` = ``ernie``,
        ``start``/``end`` char offsets when available, ``label``, ``score``.
        """
        trace: list[str] = []
        if not (question or "").strip():
            trace.append("empty_question")
            if debug:
                logger.debug("ErnieMentionExtractor trace: %s", trace)
            return []

        if not self._ensure_pipeline():
            trace.append(f"pipeline_unavailable: {self._load_error or 'unknown'}")
            if debug:
                logger.debug("ErnieMentionExtractor trace: %s", trace)
            return []

        assert self._pipeline is not None
        try:
            raw = self._pipeline(question)
        except Exception as ex:  # pragma: no cover - runtime guards
            logger.warning("ErnieMentionExtractor: inference failed: %s", ex)
            trace.append(f"inference_error: {ex!r}")
            if debug:
                logger.debug("ErnieMentionExtractor trace: %s", trace)
            return []

        spans = self._postprocess_pipeline_output(question, raw, trace)
        if debug:
            trace.append(f"raw_pipeline_tokens={len(raw)}")
            trace.append(f"spans_before_cap={len(spans)}")
        deduped = _dedupe_surface_spans(spans)
        if debug:
            trace.append(f"spans_after_surface_dedupe={len(deduped)}")
        out = deduped[: max(0, max_mentions)]
        if debug:
            trace.append(f"final_count={len(out)}")
            logger.debug("ErnieMentionExtractor trace: %s", "; ".join(trace))
        return out

    def _postprocess_pipeline_output(
        self,
        question: str,
        raw: list[dict[str, Any]],
        trace: list[str],
    ) -> list[dict[str, Any]]:
        """Turn HF token-classification entries into contiguous mention dicts."""
        if not raw:
            trace.append("pipeline_empty")
            return []

        merged: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        for item in raw:
            word = (item.get("word") or "").strip()
            label = item.get("entity_group") or item.get("entity") or None
            score = item.get("score")
            start = item.get("start")
            end = item.get("end")

            if not word and start is not None and end is not None:
                try:
                    word = question[int(start) : int(end)]
                except (TypeError, ValueError, IndexError):
                    word = ""

            word = _strip_bad_wordpiece_artifacts(word)
            if not word or not word.strip():
                continue

            try:
                si = int(start) if start is not None else None
                ei = int(end) if end is not None else None
            except (TypeError, ValueError):
                si, ei = None, None

            fl = float(score) if score is not None else None

            if current is None:
                current = {
                    "text": word,
                    "label": label,
                    "score": fl,
                    "start": si,
                    "end": ei,
                }
                continue

            adjacent = _is_adjacent_mention(current, si, ei, question)
            same_group = _same_entity_group(current.get("label"), label)
            if adjacent and same_group and si is not None and current.get("end") is not None:
                glue = question[int(current["end"]) : int(si)]
                if glue and not re.fullmatch(r"\s*", glue):
                    merged.append(_finalize_chunk(current))
                    current = {
                        "text": word,
                        "label": label,
                        "score": fl,
                        "start": si,
                        "end": ei,
                    }
                    continue
                new_text = question[int(current["start"]) : int(ei)] if (
                    current.get("start") is not None and ei is not None
                ) else f'{current["text"]}{glue}{word}'
                new_scores = [s for s in (current.get("score"), fl) if s is not None]
                current = {
                    "text": new_text.strip(),
                    "label": current.get("label") or label,
                    "score": max(new_scores) if new_scores else None,
                    "start": current.get("start"),
                    "end": ei,
                }
            else:
                merged.append(_finalize_chunk(current))
                current = {
                    "text": word,
                    "label": label,
                    "score": fl,
                    "start": si,
                    "end": ei,
                }

        if current is not None:
            merged.append(_finalize_chunk(current))

        mentions: list[dict[str, Any]] = []
        for chunk in merged:
            text = (chunk.get("text") or "").strip()
            if not text:
                continue
            mentions.append(
                {
                    "text": text,
                    "normalized_text": None,
                    "source": "ernie",
                    "start": chunk.get("start"),
                    "end": chunk.get("end"),
                    "label": chunk.get("label"),
                    "score": chunk.get("score"),
                }
            )

        return mentions


def _finalize_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    text = (chunk.get("text") or "").strip()
    text = re.sub(r"\s+", " ", text)
    return {
        "text": text,
        "start": chunk.get("start"),
        "end": chunk.get("end"),
        "label": chunk.get("label"),
        "score": chunk.get("score"),
    }


def _same_entity_group(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return True
    return _strip_bio_prefix(a) == _strip_bio_prefix(b)


def _strip_bio_prefix(label: str) -> str:
    if label and label.split("-", 1)[0] in ("B", "I", "E", "S"):
        parts = label.split("-", 1)
        if len(parts) > 1:
            return parts[1]
    return label


def _is_adjacent_mention(
    current: dict[str, Any],
    start: int | None,
    end: int | None,
    question: str,
) -> bool:
    if start is None or current.get("end") is None:
        return False
    try:
        between = question[int(current["end"]) : int(start)]
    except (TypeError, ValueError, IndexError):
        return False
    return bool(re.fullmatch(r"\s*", between))


def _strip_bad_wordpiece_artifacts(word: str) -> str:
    """Remove common ## / Ġ artifacts while keeping the surface form useful."""
    w = word.replace("Ġ", " ").replace("##", "")
    w = re.sub(r"\s+", " ", w).strip()
    return w


def _dedupe_surface_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop exact duplicate surface strings, keeping highest score when present."""
    best: dict[str, dict[str, Any]] = {}
    for sp in spans:
        key = sp["text"].strip().lower()
        prev = best.get(key)
        if prev is None:
            best[key] = sp
            continue
        ps = prev.get("score")
        cs = sp.get("score")
        if cs is not None and (ps is None or cs > ps):
            best[key] = sp
    return list(best.values())
