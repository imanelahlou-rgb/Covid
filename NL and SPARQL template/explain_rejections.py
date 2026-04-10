#!/usr/bin/env python3
"""
Read rejected.jsonl and print a summary of rejection reasons with explanations
and example questions. Run after validate_kgqa_strict.py --rejected rejected.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict

# Human-readable explanations for each reason code (from validate_kgqa_strict.py)
REASON_EXPLANATIONS = {
    "invalid_json": "The line was not valid JSON (parse error).",
    "empty_question": "The natural-language question is empty.",
    "nl_contains_uri": "The question contains a URI (e.g. http://..., www., urn:).",
    "nl_contains_angle_brackets": "The question contains angle brackets <...>.",
    "nl_raw_ontology_prefix": "The question contains raw ontology prefixes (e.g. rdf:, owl:, xsd:).",
    "nl_sparql_keyword": "The question contains SPARQL keywords (e.g. SELECT, WHERE, FILTER, DISTINCT, ORDER, LIMIT, AS).",
    "nl_technical_artifact": "The question contains technical names (e.g. NamedIndividual, durationAge, beginOf, inXSDDate).",
    "nl_underscore_heavy_identifier": "The question has heavy use of underscores (e.g. birthDate_..., State_..._123).",
    "nl_namespace_fragment": "The question contains namespace fragments (e.g. ontology.eil, w3.org).",
    "nl_repetitive_machine_like": "The question repeats 'that' in a machine-like way.",
    "nl_unresolved_placeholder": "The question still has placeholders (e.g. <C>, #LOCATING).",
    "sparql_empty": "The SPARQL query is empty.",
    "sparql_missing_select_or_ask": "The SPARQL does not start with SELECT or ASK.",
    "sparql_missing_where": "The SPARQL has no WHERE { ... }.",
    "sparql_unbalanced_braces": "Curly braces in the SPARQL are not balanced.",
    "sparql_meta_class": "The SPARQL uses meta classes (e.g. owl:NamedIndividual, rdfs:Class).",
    "semantic_how_many_without_count": "The question asks 'how many' but the SPARQL has no COUNT.",
    "semantic_yes_no_without_ask_or_boolean": "The question is yes/no (Is/Are/Does...) but the SPARQL is SELECT, not ASK or boolean.",
    "semantic_ask_but_nl_not_yes_no": "The SPARQL is ASK (yes/no) but the NL question does not look like a yes/no question (e.g. 'best' is 'o1' instead of the real question).",
}


def get_question(entry: dict) -> str:
    q = (entry.get("best") or entry.get("question") or "").strip()
    if q in ("o1", "o2", "o3") and "paraphrases" in entry:
        q = (entry["paraphrases"].get(q) or q)
    return q[:120] + ("..." if len(q) > 120 else "")


def main() -> None:
    p = Path("rejected.jsonl")
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
    if not p.is_file():
        print(f"File not found: {p}", file=sys.stderr)
        print("Usage: python explain_rejections.py [rejected.jsonl]", file=sys.stderr)
        sys.exit(1)

    by_reason = defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                by_reason[("invalid_json",)].append({"question": "(invalid JSON line)"})
                continue
            reasons = tuple(entry.get("_rejected_reason", []))
            if not reasons:
                continue
            by_reason[reasons].append(entry)

    print("=" * 70)
    print("REJECTION REASONS SUMMARY")
    print("=" * 70)

    for reasons, entries in sorted(by_reason.items(), key=lambda x: -len(x[1])):
        count = len(entries)
        reason_labels = " + ".join(reasons)
        print(f"\n[{count}] {reason_labels}\n")
        for code in reasons:
            expl = REASON_EXPLANATIONS.get(code, "(no description)")
            print(f"  • {code}: {expl}")
        print("\n  Example questions:")
        for entry in entries[:3]:
            q = get_question(entry)
            print(f"    - {q}")
        if len(entries) > 3:
            print(f"    ... and {len(entries) - 3} more.")

    print("\n" + "=" * 70)
    print("Total rejected entries:", sum(len(v) for v in by_reason.values()))
    print("=" * 70)


if __name__ == "__main__":
    main()
