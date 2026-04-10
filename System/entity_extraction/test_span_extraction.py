"""
Lightweight tests/examples for ontology-guided span extraction.

Run:
    python -m entity_extraction.test_span_extraction
"""

from __future__ import annotations

from pathlib import Path
import json

from entity_extraction.span_extractor import SpanExtractor

_SYSTEM_ROOT = Path(__file__).resolve().parent.parent


def _build_extractor() -> SpanExtractor:
    # In this workspace, the available TTL is a toy file. The extractor still works
    # because rule concepts are the primary ontology-guided vocabulary.
    ttl_path = _SYSTEM_ROOT / "dictionnaire" / "dictionary_sync" / "tests" / "test_data" / "toy.ttl"
    if ttl_path.exists():
        return SpanExtractor(ontology_path=str(ttl_path))
    return SpanExtractor()


def run_examples() -> None:
    extractor = _build_extractor()

    examples = [
        {
            "question": "What is the health state of vaccinated persons after 14 days?",
            "must_include": {"health state", "vaccinated", "vaccination", "14 days"},
        },
        {
            "question": "Is person P001 a super spreader after contact with positive cases?",
            "must_include": {"super spreader", "contact with positive case"},
        },
        {
            "question": "Who died from breakthrough infection after being vaccinated at least 14 days before testing positive?",
            "must_include": {"covid death", "breakthrough infection", "at least 14", "vaccination"},
        },
    ]

    for i, sample in enumerate(examples, start=1):
        result = extractor.extract(sample["question"])
        print(f"\nExample {i}")
        print(f"Question: {sample['question']}")
        print(json.dumps(result, indent=2))

        normalized = {item["normalized"] for item in result["spans"]}
        missing = [m for m in sample["must_include"] if m not in normalized]
        if missing:
            raise AssertionError(
                f"Missing expected spans for example {i}: {missing}. Got: {sorted(normalized)}"
            )

    print("\nAll span extraction examples passed.")


if __name__ == "__main__":
    run_examples()
