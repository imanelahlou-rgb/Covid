from __future__ import annotations

import unittest

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dictionnaire.span_candidate_retrieval import (
    RetrievedCandidate,
    RetrievalResult,
    retrieve_candidates_for_spans,
)
from dictionnaire.question_span_prep import CandidateSpan


class _FakeRetriever:
    def __init__(self):
        self.last_query_text = None

    def retrieve(self, embedding, query_text, top_k, use_lexical_id_channel=True):
        self.last_query_text = query_text
        if "bilal filali" in query_text:
            return [
                RetrievedCandidate(
                    uri="http://ontology.eil.utoronto.ca/icity/COVID#person_bilal_filali_3",
                    label="Bilal Filali 3",
                    description="demo",
                    type="instance",
                    score=0.80,
                    rank=1,
                    indexed_text="bilal filali",
                    source="label",
                ),
                RetrievedCandidate(
                    uri="http://example.org/person/bilal_filali",
                    label="Bilal Filali",
                    description="demo",
                    type="instance",
                    score=0.79,
                    rank=2,
                    indexed_text="bilal filali",
                    source="label",
                ),
            ]
        return [
            RetrievedCandidate(
                uri=f"http://example.org/e/{i}",
                label=f"candidate-{i}",
                description="demo",
                type="instance",
                score=0.9 - 0.1 * i,
                rank=i,
                indexed_text=f"candidate {i}",
                source="label",
            )
            for i in range(1, top_k + 1)
        ]

    def retrieve_from_address_literals(self, *, embedding, query_text, top_k):
        if "boulevard anfa" in query_text:
            return [
                RetrievedCandidate(
                    uri="http://ontology.eil.utoronto.ca/icity/COVID#Address_Casablanca_1",
                    label="Address_Casablanca_1",
                    description="",
                    type="instance",
                    score=0.98,
                    rank=1,
                    indexed_text="boulevard anfa",
                    source="address_literal::street",
                )
            ]
        return []


class _FakeEmbedder:
    def embed_text(self, text: str):
        return [0.1, 0.2, 0.3]


class TestSpanCandidateRetrieval(unittest.TestCase):
    def _mk_span(self, text: str) -> CandidateSpan:
        n = text.lower()
        return CandidateSpan(
            text=text,
            normalized_text=n,
            token_start=0,
            token_end=max(0, len(n.split()) - 1),
            char_start=0,
            char_end=len(text),
            gram_size=max(1, len(n.split())),
            extraction_pattern="test",
        )

    def test_address_literal_strategy(self) -> None:
        retriever = _FakeRetriever()
        result: RetrievalResult = retrieve_candidates_for_spans(
            question="Is Boulevard Anfa linked to somebody?",
            spans=[self._mk_span("Boulevard Anfa")],
            retriever=retriever,
            top_k=3,
            embedder=_FakeEmbedder(),
        )
        self.assertEqual(result.spans[0].trace.get("matching_strategy"), "address_literal_index")
        self.assertIn("Address_Casablanca_1", result.spans[0].candidates[0].label)

    def test_sparql_intent_filtered(self) -> None:
        retriever = _FakeRetriever()
        result = retrieve_candidates_for_spans(
            question="count earliest cases",
            spans=[self._mk_span("count"), self._mk_span("earliest")],
            retriever=retriever,
            top_k=3,
            embedder=_FakeEmbedder(),
        )
        self.assertTrue(all(not s.candidates for s in result.spans))
        self.assertTrue(all(s.trace.get("filtered_as") == "sparql_intent" for s in result.spans))

    def test_household_city_context_injected(self) -> None:
        retriever = _FakeRetriever()
        _ = retrieve_candidates_for_spans(
            question="household 0014 in Casablanca",
            spans=[self._mk_span("household 0014")],
            retriever=retriever,
            top_k=3,
            embedder=_FakeEmbedder(),
        )
        self.assertIn("casablanca", retriever.last_query_text)

    def test_covid_person_boost_strategy(self) -> None:
        retriever = _FakeRetriever()
        result = retrieve_candidates_for_spans(
            question="Bilal Filali",
            spans=[self._mk_span("Bilal Filali")],
            retriever=retriever,
            top_k=3,
            embedder=_FakeEmbedder(),
        )
        self.assertEqual(
            result.spans[0].trace.get("matching_strategy"),
            "covid_person_exact_or_boosted",
        )
        self.assertIn("person_bilal_filali_3", result.spans[0].candidates[0].uri)

    def test_owl_exact_override_person_at_risk(self) -> None:
        retriever = _FakeRetriever()
        result = retrieve_candidates_for_spans(
            question="PersonAtRisk",
            spans=[self._mk_span("PersonAtRisk")],
            retriever=retriever,
            top_k=3,
            embedder=_FakeEmbedder(),
        )
        self.assertEqual(result.spans[0].trace.get("matching_strategy"), "owl_class_exact_override")
        self.assertEqual(result.spans[0].candidates[0].score, 1.0)


if __name__ == "__main__":
    unittest.main()
