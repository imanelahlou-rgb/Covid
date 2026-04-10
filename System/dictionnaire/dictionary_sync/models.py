from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional

StatusType = Literal["active", "deprecated", "deleted", "needs_refresh"]


@dataclass
class BaseDictionaryEntry:
    uri: str
    label: str
    description_from_kg: str = ""
    uri_type: str = "unknown"
    rdf_types: List[str] = field(default_factory=list)
    domain: List[str] = field(default_factory=list)
    range: List[str] = field(default_factory=list)
    parent_classes: List[str] = field(default_factory=list)
    child_classes: List[str] = field(default_factory=list)
    aliases_from_kg: List[str] = field(default_factory=list)
    source_fingerprint: str = ""
    last_synced_at: str = ""
    status: StatusType = "active"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LLMEnrichmentEntry:
    uri: str
    synonyms_llm: List[str] = field(default_factory=list)
    aliases_llm: List[str] = field(default_factory=list)
    description_llm: str = ""
    llm_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MergedDictionaryEntry:
    uri: str
    label: str
    aliases: List[str] = field(default_factory=list)
    best_description: str = ""
    description_from_kg: str = ""
    description_llm: str = ""
    uri_type: str = "unknown"
    rdf_types: List[str] = field(default_factory=list)
    domain: List[str] = field(default_factory=list)
    range: List[str] = field(default_factory=list)
    parent_classes: List[str] = field(default_factory=list)
    child_classes: List[str] = field(default_factory=list)
    source_fingerprint: str = ""
    status: StatusType = "active"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DictionaryDiffResult:
    added_entries: Dict[str, BaseDictionaryEntry] = field(default_factory=dict)
    removed_entries: Dict[str, BaseDictionaryEntry] = field(default_factory=dict)
    modified_entries: Dict[str, BaseDictionaryEntry] = field(default_factory=dict)
    unchanged_entries: Dict[str, BaseDictionaryEntry] = field(default_factory=dict)

    @property
    def summary(self) -> Dict[str, int]:
        return {
            "added_count": len(self.added_entries),
            "removed_count": len(self.removed_entries),
            "modified_count": len(self.modified_entries),
            "unchanged_count": len(self.unchanged_entries),
        }


@dataclass
class SyncReport:
    timestamp: str
    total_previous_entries: int
    total_current_kg_entries: int
    added_count: int
    removed_count: int
    modified_count: int
    unchanged_count: int
    refreshed_by_llm_count: int
    errors: List[Dict[str, str]] = field(default_factory=list)
    dry_run: bool = False
    remove_policy: str = "deprecate"
    mode: str = "incremental"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SyncArtifacts:
    base_entries: Dict[str, BaseDictionaryEntry]
    llm_entries: Dict[str, LLMEnrichmentEntry]
    merged_entries: Dict[str, MergedDictionaryEntry]
    diff: DictionaryDiffResult
    report: SyncReport
