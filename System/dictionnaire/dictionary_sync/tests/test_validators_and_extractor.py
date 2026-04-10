from __future__ import annotations

from pathlib import Path

from dictionary_sync.kg_extractor import derive_label_from_uri, extract_base_dictionary
from dictionary_sync.validators import clean_llm_aliases


def test_clean_llm_aliases_filters_noise() -> None:
    out = clean_llm_aliases(
        ["  person ", "Person", "", "x", "entity", "human"],
        label="Person",
        min_length=2,
    )
    assert "person" not in [x.lower() for x in out]
    assert "entity" not in [x.lower() for x in out]
    assert "human" in out


def test_fallback_label_generation() -> None:
    assert derive_label_from_uri("http://example.org/SomeEntityName") == "Some Entity Name"
    assert derive_label_from_uri("http://example.org/some_entity-name") == "some entity name"


def test_extract_base_dictionary_with_toy_ttl() -> None:
    toy = Path(__file__).parent / "test_data" / "toy.ttl"
    entries = extract_base_dictionary(str(toy))
    assert "http://example.org/hasSymptom" in entries
    prop = entries["http://example.org/hasSymptom"]
    assert prop.uri_type == "property"
    assert prop.label == "has symptom"
