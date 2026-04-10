"""
Answer-format rules for KGQA dataset:
- ASK queries: natural_language_answer MUST start with "Yes," or "No," and be a complete sentence.
- SELECT queries: MUST NOT start with "Yes," or "No,"; state factual value; remove confirmation words.
- Questions starting with What/Which/When/Where: answer must NEVER start with "Yes," or "No,".
Does not modify: question, sparql, entity names, dates, values, or semantic meaning.
"""

from __future__ import annotations

import copy
import re
from typing import Any


def _question_starts_wh(question: str) -> bool:
    q = (question or "").strip()
    return (
        q.startswith("What ")
        or q.startswith("Which ")
        or q.startswith("When ")
        or q.startswith("Where ")
    )


def _sparql_is_ask(sparql: str) -> bool:
    return (sparql or "").strip().upper().startswith("ASK")


def _strip_yes_no_prefix(s: str) -> str:
    """Remove leading 'Yes,' or 'No,' and trim; preserve rest of content."""
    if not s:
        return s
    s = s.strip()
    if re.match(r"^Yes\s*,", s, re.I):
        return re.sub(r"^Yes\s*,\s*", "", s, flags=re.I).strip()
    if re.match(r"^No\s*,", s, re.I):
        return re.sub(r"^No\s*,\s*", "", s, flags=re.I).strip()
    return s


def _to_ask_sentence(yn: str) -> str:
    """Turn yes/no into a complete sentence starting with Yes, or No,"""
    if not yn:
        return "No, that is not correct."
    low = yn.strip().lower()
    if low in ("yes", "true"):
        return "Yes, that is correct."
    if low in ("no", "false"):
        return "No, that is not correct."
    if yn.strip().startswith("Yes,") or yn.strip().startswith("Yes "):
        rest = _strip_yes_no_prefix(yn)
        return "Yes, " + (rest if rest else "that is correct.").rstrip(".") + "."
    if yn.strip().startswith("No,") or yn.strip().startswith("No "):
        rest = _strip_yes_no_prefix(yn)
        return "No, " + (rest if rest else "that is not correct.").rstrip(".") + "."
    return yn


def _to_factual_value(yn: str) -> str:
    """Express boolean as factual value (no Yes/No prefix)."""
    if not yn:
        return "false"
    low = yn.strip().lower()
    if low in ("yes", "true"):
        return "true"
    if low in ("no", "false"):
        return "false"
    return _strip_yes_no_prefix(yn)


def correct_answer_format(entry: dict[str, Any]) -> dict[str, Any]:
    """
    Apply strict answer-format rules. Returns a new entry with only 'answer' and
    'answers' possibly changed. Does not modify question, sparql, or semantics.
    """
    entry = copy.deepcopy(entry)
    question = (entry.get("question") or "").strip()
    sparql = (entry.get("sparql") or "").strip()
    answer = (entry.get("answer") or "").strip()
    answers_list = list(entry.get("answers") or [])

    is_ask = _sparql_is_ask(sparql)
    wh_start = _question_starts_wh(question)

    # Rule: What/Which/When/Where → answer must NEVER start with "Yes," or "No,"
    if wh_start:
        if is_ask:
            # ASK but wh-question: state factual value, no Yes/No
            new_ans = _to_factual_value(answer)
            entry["answer"] = new_ans
            entry["answers"] = [_to_factual_value(a) for a in answers_list] if answers_list else [new_ans]
        else:
            # SELECT + wh: ensure no Yes/No prefix; direct value
            new_ans = _strip_yes_no_prefix(answer)
            entry["answer"] = new_ans
            entry["answers"] = [_strip_yes_no_prefix(a) for a in answers_list] if answers_list else [new_ans]
        return entry

    # Not a wh-question
    if is_ask:
        # ASK: answer MUST start with "Yes," or "No," and be a complete sentence
        new_ans = _to_ask_sentence(answer)
        entry["answer"] = new_ans
        if answers_list:
            entry["answers"] = [_to_ask_sentence(a) for a in answers_list]
        else:
            entry["answers"] = [new_ans]
        return entry

    # SELECT (and not wh): MUST NOT start with Yes/No; direct value; remove confirmation words
    new_ans = _strip_yes_no_prefix(answer)
    entry["answer"] = new_ans
    entry["answers"] = [_strip_yes_no_prefix(a) for a in answers_list] if answers_list else [new_ans]
    return entry


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("kgqa_dataset.jsonl")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out_path is None:
        out_path = path.parent / (path.stem + "_formatted.jsonl")

    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    with open(out_path, "w", encoding="utf-8") as f:
        for line in lines:
            entry = json.loads(line)
            corrected = correct_answer_format(entry)
            f.write(json.dumps(corrected, ensure_ascii=False) + "\n")
    print("Wrote", out_path)
