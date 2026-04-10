"""
Primary KG mention extractor adapter for KGQA.

This module now uses ``kg_span_extractor.KGSpanExtractor`` as the canonical
mention extraction engine and exposes a project-compatible output contract for
downstream Chroma retrieval.
"""

from __future__ import annotations

import re
from typing import Any

from dictionnaire.shared_normalize import normalize_text

from entity_extraction import config
from kg_span_extractor import ExtractedSpan, KGSpanExtractor


class SpanExtractor:
    def __init__(
        self,
        ontology_path: str | None = None,
        dictionary_terms: Any = None,
    ) -> None:
        self._extractor = KGSpanExtractor()
        self._max_mentions = max(1, int(config.MAX_MENTIONS_TO_CHROMA))
        self._include_generic = bool(config.INCLUDE_GENERIC_SCHEMA_CONCEPTS)
        self._include_structured_numeric = bool(config.INCLUDE_STRUCTURED_NUMERIC_SPANS)
        self._include_date_spans = bool(config.INCLUDE_DATE_SPANS)
        self._generic_singletons = {"person", "household", "address"}
        self._generic_phrases = {
            "commenced on",
            "started on",
            "begins on",
            "ends on",
            "member of household",
        }
        self._date_re = re.compile(
            r"(?:\b\d{4}-\d{2}-\d{2}\b)|(?:\b(?:january|february|march|april|may|june|"
            r"july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b)",
            re.IGNORECASE,
        )

    def extract(self, question: str) -> dict[str, list[dict[str, str]]]:
        trace = self.extract_with_trace(question)
        return {"spans": trace["final_spans"]}

    def extract_with_trace(self, question: str) -> dict[str, object]:
        """
        Return extraction output plus debug-friendly intermediate artifacts.

        Keys:
            normalized_question: str
            raw_generated_spans: list[str]
            final_spans: list[dict[str, str]]
        """
        normalized_q = normalize_text(question)
        extracted = self._extractor.extract(question)
        final_spans, structured_constraints = self._adapt_for_pipeline(extracted)
        return {
            "normalized_question": normalized_q,
            "raw_generated_spans": [s.text for s in extracted if s.queryable],
            "final_spans": final_spans,
            "structured_constraints": structured_constraints,
        }

    def _adapt_for_pipeline(
        self, extracted: list[ExtractedSpan]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        mention_rows: list[dict[str, str]] = []
        constraints: list[dict[str, str]] = []
        seen: set[str] = set()

        for span in extracted:
            normalized = normalize_text(span.text)
            if not normalized:
                continue

            if not span.queryable or span.span_type == "literal_constraint":
                constraints.append(
                    {
                        "text": span.text,
                        "normalized": normalized,
                        "type": "constraint",
                        "source": "kg_rule",
                    }
                )
                if self._include_structured_numeric:
                    mention_rows.append(
                        {
                            "text": span.text,
                            "normalized": normalized,
                            "type": "constraint",
                            "source": "kg_rule",
                        }
                    )
                continue

            if not self._include_date_spans and self._date_re.search(normalized):
                continue
            if (not self._include_generic) and normalized in self._generic_singletons:
                continue
            if normalized in self._generic_phrases:
                continue

            if normalized in seen:
                continue
            seen.add(normalized)
            mention_rows.append(
                {
                    "text": span.text,
                    "normalized": normalized,
                    "type": "concept",
                    "source": "kg_rule",
                }
            )

        mention_rows.sort(key=lambda s: (-len(s["normalized"].split()), -len(s["normalized"])))
        mention_rows = mention_rows[: self._max_mentions]
        return mention_rows, constraints
