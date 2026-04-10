from __future__ import annotations

from typing import Dict

from .config import RemovePolicy
from .models import BaseDictionaryEntry, LLMEnrichmentEntry, MergedDictionaryEntry
from .validators import dedupe_text_list


def _merge_aliases(base: BaseDictionaryEntry, llm: LLMEnrichmentEntry | None) -> list[str]:
    values = [base.label] + base.aliases_from_kg
    if llm:
        values.extend(llm.synonyms_llm)
        values.extend(llm.aliases_llm)
    return dedupe_text_list(values)


def _best_description(base: BaseDictionaryEntry, llm: LLMEnrichmentEntry | None) -> str:
    if llm and llm.description_llm:
        return llm.description_llm
    return base.description_from_kg


def merge_entries(
    base_by_uri: Dict[str, BaseDictionaryEntry],
    llm_by_uri: Dict[str, LLMEnrichmentEntry],
    remove_policy: RemovePolicy,
) -> Dict[str, MergedDictionaryEntry]:
    merged: Dict[str, MergedDictionaryEntry] = {}
    for uri, base in base_by_uri.items():
        if remove_policy == "delete" and base.status == "deleted":
            continue
        llm = llm_by_uri.get(uri)
        merged[uri] = MergedDictionaryEntry(
            uri=base.uri,
            label=base.label,
            aliases=_merge_aliases(base, llm),
            best_description=_best_description(base, llm),
            description_from_kg=base.description_from_kg,
            description_llm=llm.description_llm if llm else "",
            uri_type=base.uri_type,
            rdf_types=base.rdf_types,
            domain=base.domain,
            range=base.range,
            parent_classes=base.parent_classes,
            child_classes=base.child_classes,
            source_fingerprint=base.source_fingerprint,
            status=base.status,
        )
    return merged
