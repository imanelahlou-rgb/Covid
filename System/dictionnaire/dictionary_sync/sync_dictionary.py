from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .config import SyncConfig
from .diff_engine import diff_base_entries
from .io_utils import (
    dump_base_entries,
    dump_llm_entries,
    dump_merged_entries,
    ensure_dir,
    load_base_entries,
    load_llm_entries,
    write_json,
)
from .kg_extractor import extract_base_dictionary_with_errors
from .llm_enricher import BaseLLMEnricher, MockEnricher, OpenAIEnricher, refresh_llm_entries
from .merge import merge_entries
from .models import BaseDictionaryEntry, SyncArtifacts, SyncReport

logger = logging.getLogger(__name__)


def _select_enricher(use_mock_llm: bool, config: SyncConfig) -> BaseLLMEnricher:
    if use_mock_llm:
        return MockEnricher(prompt_version=config.prompt_version, max_llm_items=config.max_llm_items)
    return OpenAIEnricher(prompt_version=config.prompt_version, max_llm_items=config.max_llm_items)


def _apply_remove_policy(
    base_entries: Dict[str, BaseDictionaryEntry],
    removed_entries: Dict[str, BaseDictionaryEntry],
    remove_policy: str,
) -> Dict[str, BaseDictionaryEntry]:
    if not removed_entries:
        return base_entries
    updated = dict(base_entries)
    if remove_policy == "delete":
        return updated
    for uri, old in removed_entries.items():
        old.status = "deprecated"
        updated[uri] = old
    return updated


def run_sync_pipeline(
    kg_path: str,
    previous_base_path: Optional[str],
    previous_llm_path: Optional[str],
    output_dir: str,
    config: SyncConfig,
    use_mock_llm: bool = False,
) -> SyncArtifacts:
    errors: List[Dict[str, str]] = []
    previous_base = load_base_entries(previous_base_path) if previous_base_path else {}
    previous_llm = load_llm_entries(previous_llm_path) if previous_llm_path else {}
    logger.info("Previous base=%d, previous llm=%d", len(previous_base), len(previous_llm))

    current_base, extraction_errors = extract_base_dictionary_with_errors(kg_path)
    errors.extend(extraction_errors)
    diff = diff_base_entries(previous_base, current_base)
    logger.info("Diff summary: %s", diff.summary)

    refresh_targets = dict(diff.added_entries)
    refresh_targets.update(diff.modified_entries)
    enricher = _select_enricher(use_mock_llm=use_mock_llm, config=config)
    refreshed_llm = refresh_llm_entries(
        previous_llm_by_uri=previous_llm,
        to_refresh=refresh_targets,
        unchanged=diff.unchanged_entries,
        enricher=enricher,
    )

    # Handle removals in LLM layer
    if config.remove_policy == "delete":
        for uri in diff.removed_entries:
            refreshed_llm.pop(uri, None)
    else:
        for uri in diff.removed_entries:
            refreshed_llm.pop(uri, None)

    final_base = _apply_remove_policy(current_base, diff.removed_entries, config.remove_policy)
    if config.remove_policy == "delete":
        for uri in diff.removed_entries:
            final_base.pop(uri, None)

    merged = merge_entries(final_base, refreshed_llm, config.remove_policy)
    refreshed_count = len(refresh_targets)

    report = SyncReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_previous_entries=len(previous_base),
        total_current_kg_entries=len(current_base),
        added_count=len(diff.added_entries),
        removed_count=len(diff.removed_entries),
        modified_count=len(diff.modified_entries),
        unchanged_count=len(diff.unchanged_entries),
        refreshed_by_llm_count=refreshed_count,
        errors=errors,
        dry_run=config.dry_run,
        remove_policy=config.remove_policy,
        mode=config.mode,
    )

    if not config.dry_run:
        out = ensure_dir(output_dir)
        dump_base_entries(str(out / "base_dictionary.jsonl"), final_base)
        dump_llm_entries(str(out / "llm_enrichment.jsonl"), refreshed_llm)
        dump_merged_entries(str(out / "merged_dictionary.jsonl"), merged)
        write_json(str(out / "sync_report.json"), report.to_dict())
        logger.info("Artifacts written to %s", out)
    else:
        logger.info("Dry-run enabled: no files were written")

    return SyncArtifacts(
        base_entries=final_base,
        llm_entries=refreshed_llm,
        merged_entries=merged,
        diff=diff,
        report=report,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Incremental KG dictionary synchronizer")
    parser.add_argument("--kg", required=True, help="Path to RDF/TTL knowledge graph")
    parser.add_argument("--previous-base", default="", help="Path to previous base_dictionary.jsonl")
    parser.add_argument("--previous-llm", default="", help="Path to previous llm_enrichment.jsonl")
    parser.add_argument("--output-dir", required=True, help="Output directory for synced artifacts")
    parser.add_argument("--mode", default="incremental", choices=["incremental", "full"])
    parser.add_argument("--remove-policy", default="deprecate", choices=["delete", "deprecate"])
    parser.add_argument("--dry-run", action="store_true", help="Compute sync without writing artifacts")
    parser.add_argument("--use-mock-llm", action="store_true", help="Use deterministic mock enricher")
    parser.add_argument("--prompt-version", default="v1", help="Prompt template version id")
    parser.add_argument("--max-llm-items", type=int, default=10, help="Max aliases/synonyms to keep")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    config = SyncConfig(
        remove_policy=args.remove_policy,
        dry_run=args.dry_run,
        mode=args.mode,
        prompt_version=args.prompt_version,
        max_llm_items=args.max_llm_items,
    )
    run_sync_pipeline(
        kg_path=args.kg,
        previous_base_path=args.previous_base or None,
        previous_llm_path=args.previous_llm or None,
        output_dir=args.output_dir,
        config=config,
        use_mock_llm=args.use_mock_llm,
    )


if __name__ == "__main__":
    main()
