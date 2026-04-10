from __future__ import annotations

from dictionary_sync.config import SyncConfig
from dictionary_sync.merge import merge_entries
from dictionary_sync.models import BaseDictionaryEntry, LLMEnrichmentEntry
from dictionary_sync.sync_dictionary import _apply_remove_policy


def test_merge_dedupes_aliases_and_prefers_llm_description() -> None:
    base = BaseDictionaryEntry(
        uri="u",
        label="Covid Test",
        aliases_from_kg=["Test", "covid test"],
        description_from_kg="from kg",
        source_fingerprint="fp",
    )
    llm = LLMEnrichmentEntry(
        uri="u",
        synonyms_llm=["Covid Test", "Diagnostic test"],
        aliases_llm=["test"],
        description_llm="from llm",
    )
    merged = merge_entries({"u": base}, {"u": llm}, "deprecate")["u"]
    assert "Covid Test" in merged.aliases
    assert "Diagnostic test" in merged.aliases
    assert merged.best_description == "from llm"


def test_removed_entry_policy_deprecate() -> None:
    current = {"u1": BaseDictionaryEntry(uri="u1", label="A", source_fingerprint="a")}
    removed = {"u2": BaseDictionaryEntry(uri="u2", label="B", source_fingerprint="b")}
    out = _apply_remove_policy(current, removed, "deprecate")
    assert "u2" in out
    assert out["u2"].status == "deprecated"


def test_removed_entry_policy_delete() -> None:
    current = {"u1": BaseDictionaryEntry(uri="u1", label="A", source_fingerprint="a")}
    removed = {"u2": BaseDictionaryEntry(uri="u2", label="B", source_fingerprint="b")}
    out = _apply_remove_policy(current, removed, "delete")
    assert "u2" not in out
