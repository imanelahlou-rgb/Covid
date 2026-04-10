from __future__ import annotations

from dictionary_sync.fingerprint import compute_entry_fingerprint


def test_fingerprint_stable_with_order_and_whitespace_changes() -> None:
    a = {
        "uri": "http://example.org/A",
        "label": "A",
        "description_from_kg": "Alpha   item",
        "uri_type": "class",
        "rdf_types": ["z", "a"],
        "domain": ["d2", "d1"],
        "range": [],
        "parent_classes": [],
        "child_classes": ["c2", "c1"],
        "aliases_from_kg": [" Foo ", "Bar"],
    }
    b = {
        "uri": "http://example.org/A",
        "label": "A",
        "description_from_kg": "Alpha item",
        "uri_type": "class",
        "rdf_types": ["a", "z"],
        "domain": ["d1", "d2"],
        "range": [],
        "parent_classes": [],
        "child_classes": ["c1", "c2"],
        "aliases_from_kg": ["Bar", "Foo"],
    }
    assert compute_entry_fingerprint(a) == compute_entry_fingerprint(b)


def test_fingerprint_changes_on_semantic_change() -> None:
    a = {"uri": "u", "label": "L", "description_from_kg": "x"}
    b = {"uri": "u", "label": "L", "description_from_kg": "y"}
    assert compute_entry_fingerprint(a) != compute_entry_fingerprint(b)
