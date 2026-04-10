from __future__ import annotations

from typing import Dict

from .models import BaseDictionaryEntry, DictionaryDiffResult


def diff_base_entries(
    previous_entries: Dict[str, BaseDictionaryEntry],
    current_entries: Dict[str, BaseDictionaryEntry],
) -> DictionaryDiffResult:
    added: Dict[str, BaseDictionaryEntry] = {}
    removed: Dict[str, BaseDictionaryEntry] = {}
    modified: Dict[str, BaseDictionaryEntry] = {}
    unchanged: Dict[str, BaseDictionaryEntry] = {}

    previous_uris = set(previous_entries.keys())
    current_uris = set(current_entries.keys())

    for uri in current_uris - previous_uris:
        added[uri] = current_entries[uri]

    for uri in previous_uris - current_uris:
        removed[uri] = previous_entries[uri]

    for uri in previous_uris & current_uris:
        prev = previous_entries[uri]
        cur = current_entries[uri]
        if prev.source_fingerprint != cur.source_fingerprint:
            modified[uri] = cur
        else:
            unchanged[uri] = cur

    return DictionaryDiffResult(
        added_entries=added,
        removed_entries=removed,
        modified_entries=modified,
        unchanged_entries=unchanged,
    )
