"""Hybrid entity mention extraction (rule-based + optional Hugging Face NER)."""

from __future__ import annotations

from entity_extraction.hybrid_extractor import (
    extract_candidate_spans_hybrid_for_chroma,
    extract_mentions_hybrid,
    extract_spans_for_chroma_retrieval,
)
from entity_extraction.ernie_extractor import ErnieMentionExtractor
from entity_extraction.span_extractor import SpanExtractor

__all__ = [
    "ErnieMentionExtractor",
    "SpanExtractor",
    "extract_mentions_hybrid",
    "extract_spans_for_chroma_retrieval",
    "extract_candidate_spans_hybrid_for_chroma",
]
