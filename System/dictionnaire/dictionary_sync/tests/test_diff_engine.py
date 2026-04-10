from __future__ import annotations

from dictionary_sync.diff_engine import diff_base_entries
from dictionary_sync.models import BaseDictionaryEntry


def _entry(uri: str, fp: str) -> BaseDictionaryEntry:
    return BaseDictionaryEntry(uri=uri, label=uri, source_fingerprint=fp)


def test_diff_detects_all_buckets() -> None:
    previous = {
        "u1": _entry("u1", "same"),
        "u2": _entry("u2", "old"),
        "u3": _entry("u3", "removed"),
    }
    current = {
        "u1": _entry("u1", "same"),
        "u2": _entry("u2", "new"),
        "u4": _entry("u4", "added"),
    }
    diff = diff_base_entries(previous, current)
    assert set(diff.added_entries) == {"u4"}
    assert set(diff.removed_entries) == {"u3"}
    assert set(diff.modified_entries) == {"u2"}
    assert set(diff.unchanged_entries) == {"u1"}
