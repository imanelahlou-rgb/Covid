"""
Print hybrid extraction stages for a handful of sample questions.

Run from the project root (directory containing ``dictionnaire`` and ``entity_extraction``):

    python -m entity_extraction.debug_hybrid_extraction

Optional: disable downloads / NER::

    set ENABLE_ERNIE_EXTRACTION=false
    python -m entity_extraction.debug_hybrid_extraction

(Use ``$env:ENABLE_ERNIE_EXTRACTION=\"false\"`` in PowerShell.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow ``python -m entity_extraction.debug_hybrid_extraction`` without PYTHONPATH tweaks.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from entity_extraction.hybrid_extractor import extract_mentions_hybrid  # noqa: E402


def _banner(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _print_mentions(label: str, items: list[dict]) -> None:
    print(label)
    if not items:
        print("  (none)")
        return
    for m in items:
        print(" ", json.dumps(m, ensure_ascii=False))


def main() -> int:
    questions = [
        "Which household family 0001 had a last contact after 2021?",
        "Who is the contact person for health state record 005?",
        "Which test visit 012 was before 2020?",
        "Did adam filali have a first contact before 2021?",
        "Which symptom was recorded for household 0042?",
        "How many person records were created after 2022?",
    ]

    for q in questions:
        _banner("QUESTION")
        print(q)

        data = extract_mentions_hybrid(q, debug=True)

        _print_mentions("RULE-BASED MENTIONS", data["rule_based_mentions"])
        _print_mentions("ERNIE MENTIONS", data["ernie_mentions"])
        _print_mentions("MERGED RAW", data["merged_mentions_raw"])
        _print_mentions("NORMALIZED (merged list)", data["merged_mentions_normalized"])
        _print_mentions("REMOVED", data["removed_mentions"])
        _print_mentions("FINAL FOR CHROMA", data["final_mentions"])

        print("\nDEBUG TRACE (stages):")
        for step in data.get("debug_trace", []):
            print(" ", json.dumps(step, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
