from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List

from .models import BaseDictionaryEntry, LLMEnrichmentEntry
from .validators import clean_llm_aliases, normalize_text

logger = logging.getLogger(__name__)


class BaseLLMEnricher(ABC):
    def __init__(self, prompt_version: str = "v1", max_llm_items: int = 10) -> None:
        self.prompt_version = prompt_version
        self.max_llm_items = max_llm_items

    @abstractmethod
    def enrich(self, base_entry: BaseDictionaryEntry) -> LLMEnrichmentEntry:
        raise NotImplementedError

    def _finalize(self, base_entry: BaseDictionaryEntry, raw: Dict[str, object], model: str) -> LLMEnrichmentEntry:
        synonyms_raw = raw.get("synonyms_llm", [])
        aliases_raw = raw.get("aliases_llm", [])
        description_raw = raw.get("description_llm", "")
        synonyms = clean_llm_aliases(
            synonyms_raw if isinstance(synonyms_raw, list) else [],
            base_entry.label,
        )[: self.max_llm_items]
        aliases = clean_llm_aliases(
            aliases_raw if isinstance(aliases_raw, list) else [],
            base_entry.label,
        )[: self.max_llm_items]
        description = normalize_text(str(description_raw))
        return LLMEnrichmentEntry(
            uri=base_entry.uri,
            synonyms_llm=synonyms,
            aliases_llm=aliases,
            description_llm=description,
            llm_metadata={
                "model": model,
                "prompt_version": self.prompt_version,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        )


class MockEnricher(BaseLLMEnricher):
    def enrich(self, base_entry: BaseDictionaryEntry) -> LLMEnrichmentEntry:
        tokens = [t for t in base_entry.label.split(" ") if len(t) > 2]
        synthetic = list(dict.fromkeys([base_entry.label] + tokens))
        raw = {
            "synonyms_llm": synthetic[1:],
            "aliases_llm": [base_entry.label.lower()],
            "description_llm": base_entry.description_from_kg,
        }
        return self._finalize(base_entry, raw, model="mock-enricher")


class OpenAIEnricher(BaseLLMEnricher):
    """Placeholder integration hook; falls back to mock-style output if key missing."""

    def enrich(self, base_entry: BaseDictionaryEntry) -> LLMEnrichmentEntry:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.warning("OPENAI_API_KEY not set. Falling back to deterministic dry enrichment.")
            raw = {
                "synonyms_llm": [],
                "aliases_llm": [],
                "description_llm": "",
            }
            return self._finalize(base_entry, raw, model="openai-placeholder-dry")

        # Future integration point: replace with actual provider call.
        # Keep shape deterministic and parse-safe for production sync.
        raw = {
            "synonyms_llm": [],
            "aliases_llm": [],
            "description_llm": "",
        }
        return self._finalize(base_entry, raw, model="openai-placeholder")


def refresh_llm_entries(
    previous_llm_by_uri: Dict[str, LLMEnrichmentEntry],
    to_refresh: Dict[str, BaseDictionaryEntry],
    unchanged: Dict[str, BaseDictionaryEntry],
    enricher: BaseLLMEnricher,
) -> Dict[str, LLMEnrichmentEntry]:
    result = dict(previous_llm_by_uri)
    for uri in to_refresh:
        result[uri] = enricher.enrich(to_refresh[uri])
    for uri in unchanged:
        if uri not in result:
            result[uri] = enricher.enrich(unchanged[uri])
    return result
