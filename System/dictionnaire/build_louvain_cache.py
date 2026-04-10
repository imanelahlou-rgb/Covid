#!/usr/bin/env python3
"""Build Louvain community + normalized degree centrality cache from RDF KG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kg_enrichment.structural_disambiguation import compute_louvain_centrality_cache


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Louvain structural cache for KGQA disambiguation.")
    parser.add_argument("--kg-path", required=True, help="Path to RDF KG file (e.g., .ttl).")
    parser.add_argument(
        "--output-path",
        default="kg_enrichment/louvain_centrality_cache.json",
        help="Output cache path.",
    )
    parser.add_argument("--graph-format", default="turtle", help="RDF format passed to rdflib.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Louvain.")
    args = parser.parse_args()

    payload = compute_louvain_centrality_cache(
        kg_path=Path(args.kg_path),
        output_path=Path(args.output_path),
        graph_format=args.graph_format,
        seed=args.seed,
    )
    print(json.dumps(payload.get("meta", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
