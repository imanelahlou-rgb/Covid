#!/usr/bin/env python3
"""
Pipeline: read kgqa_dataset.jsonl, rewrite each question via the default LLM (GPT-4o), write improved_kgqa_dataset.jsonl.
Rewrites preserve exact meaning; produces 3 diverse paraphrases (o1, o2, o3), selects best, and a complete
natural_language_answer from SPARQL result. SPARQL query is never modified. Crash-safe, resumable.
API key from OPENAI_API_KEY; never hardcoded.
Input file: kgqa_dataset.jsonl (override with -i/--input).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

try:
    from llm_config import DEFAULT_MODEL
    from openai_llm import openai_chat_text
    from paths import resolve_openai_api_key
except ImportError:  # Support direct script execution from subfolder.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from llm_config import DEFAULT_MODEL
    from openai_llm import openai_chat_text
    from paths import resolve_openai_api_key

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_ROOT / "kgqa_dataset.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "improved_kgqa_dataset.jsonl"
FAILURES_PATH = PROJECT_ROOT / "improved_kgqa_failures.jsonl"

PRIMARY_LLM_MODEL = DEFAULT_MODEL
OPENAI_TEMPERATURE = 0
DEFAULT_REQUEST_TIMEOUT = 90  # seconds; increase if you see "timed out"

SYSTEM_PROMPT = """# ROLE
You are a semantic rewriting system for a Knowledge Graph Question Answering dataset.
Your task is to transform rigid ontology-based questions into natural English
while preserving strict logical equivalence with the SPARQL query.

# CORE MISSION
Convert the technical "original_question" into 3 natural paraphrases.
You must strictly preserve the exact semantics of the SPARQL query.

CRITICAL: You must de-serialize technical identifiers.
Example:
"State_Legendre_Marine_1978" -> "Marine Legendre (1978)"
"Test_Reynaud_Joseph_20250408" -> "Joseph Reynaud's test on April 8, 2025"

Only names and dates present in the identifier may be used.
Do not infer additional facts.

# ABSOLUTE SEMANTIC FIDELITY (CRITICAL)

1) CONSTRAINT PRESERVATION
Every condition in the SPARQL WHERE clause must appear explicitly in ALL three paraphrases.

This includes:
- Additional triple patterns
- FILTER conditions
- Boolean constraints (true/false)
- Literal constraints (dates, numbers, strings)

You are NOT allowed to:
- remove a constraint
- simplify away a sub-clause
- generalize a condition
- change logical polarity

If a condition exists in SPARQL, it must appear in natural language.

2) BOOLEAN POLARITY
Boolean meaning must be preserved exactly.

If SPARQL contains:
?x covid:isFreeSymptom true
-> the question must clearly express absence of symptoms.

If SPARQL contains:
?x covid:isFreeSymptom false
-> the question must clearly express presence of symptoms.

Do not reinterpret or generalize medical meaning.

3) NO ADDITIONAL INFERENCES
Do not infer facts not explicitly present in SPARQL.

In particular:
- Do NOT interpret a year inside an identifier as birth year unless SPARQL uses birthDate.
- Do NOT replace age duration with birth year unless explicitly stated.

4) QUESTION TYPE ALIGNMENT
- If SPARQL is ASK -> produce yes/no questions.
- If SPARQL is SELECT returning a boolean -> yes/no is allowed only if meaning is preserved.
- Otherwise SELECT must be phrased as a wh-question.

# FORBIDDEN ONTOLOGY ARTIFACTS

The rewritten questions must NEVER contain:
Activity, beginOf, hasOutcomeTest, hasBeenVaccinated,
durationAge, duration, inXSDDate, NamedIndividual,
HealthState, hasState, camelCase predicate names.

All datatype properties must be expressed in real-world language:
- hasOutcomeTest -> test result
- inXSDDate -> date
- hasNumericalValue -> age / value
- hasPostalCode -> postal code
- hasBuilding -> building number

# STYLE VARIATION CONSTRAINT

You must produce three paraphrases:
- o1 (Direct & Simple): clear everyday English.
- o2 (Professional): precise, neutral.
- o3 (Conversational): natural user query style.

IMPORTANT:
The variation must be lexical only.
The logical structure and constraints must remain identical across o1, o2, and o3.

# SELF-VERIFICATION STEP (MANDATORY)

Before returning the output, verify:

- Are all SPARQL constraints present?
- Are all FILTER values mentioned?
- Is boolean polarity preserved?
- Did you remove any sub-clause?
- Did you introduce any inference?
- Did you expose any ontology term?

If any answer is YES -> rewrite internally before returning.

# EXAMPLES

Original Question:
What is the isLicensedDriver of the SuperSpreader whose isFreeSymptom is true?

SPARQL Type:
SELECT (boolean)

Rewritten:
Is the symptom-free SuperSpreader a licensed driver?


---

Original Question:
What is the hasPostalCode of the Address whose hasBuilding is 8?

SPARQL Type:
SELECT

Rewritten:
What is the postal code of the address with building number 8?


---

Original Question:
For birthDate Carlier Pauline 2011, is its inXSDDate equal to 2011-11-09?

SPARQL Type:
ASK

Rewritten:
Is Pauline Carlier's birth date November 9, 2011?

# OUTPUT FORMAT (STRICT JSON)

{
  "original_question": "...",
  "paraphrases": {
    "o1": "...",
    "o2": "...",
    "o3": "..."
  },
  "best": "...",
  "natural_language_answer": "Logically consistent full sentence matching the factual SPARQL result.",
  "sparql_query": "ORIGINAL_QUERY_UNCHANGED"
}

Return ONLY valid JSON.
No markdown.
No commentary."""

BATCH_SYSTEM_PROMPT = """# ROLE
You are a semantic rewriting system for a KGQA dataset. Transform ontology-based questions into natural English while preserving strict logical equivalence with the SPARQL query.

# CORE MISSION
Convert each "original_question" into 3 natural paraphrases. Strictly preserve SPARQL semantics. De-serialize identifiers (e.g. State_X_Y_1978 -> "X Y (1978)", Test_X_Y_20250408 -> "X Y's test on April 8, 2025"). Only use names/dates from the identifier; do not infer.

# ABSOLUTE SEMANTIC FIDELITY
1) CONSTRAINT PRESERVATION: Every WHERE-clause condition (triple patterns, FILTERs, boolean/literal constraints) must appear explicitly in ALL three paraphrases. No removing, simplifying, or generalizing.
2) BOOLEAN POLARITY: isFreeSymptom true -> express absence of symptoms; isFreeSymptom false -> express presence of symptoms. Do not reinterpret.
3) NO ADDITIONAL INFERENCES: Do not treat a year in an identifier as birth year unless SPARQL uses birthDate.
4) QUESTION TYPE: ASK -> yes/no; SELECT boolean -> yes/no only if meaning preserved; else wh-question.

# FORBIDDEN ONTOLOGY ARTIFACTS
Never use: Activity, beginOf, hasOutcomeTest, hasBeenVaccinated, durationAge, duration, inXSDDate, NamedIndividual, HealthState, hasState, camelCase. Use real-world language (test result, date, age, postal code, building number).

# STYLE
o1: Direct & simple. o2: Professional. o3: Conversational. Variation is lexical only; logical structure and constraints identical across o1, o2, o3.

# SELF-VERIFICATION
Before returning: all constraints present? FILTER values mentioned? Polarity preserved? No removed sub-clause? No inference? No ontology term? If any NO -> rewrite.

# OUTPUT
JSON array of objects, one per entry, same order. Each: {"original_question": "...", "paraphrases": {"o1": "...", "o2": "...", "o3": "..."}, "best": "...", "natural_language_answer": "Logically consistent full sentence matching the factual SPARQL result.", "sparql_query": "ORIGINAL_QUERY_UNCHANGED"}. Return ONLY the array. No markdown. No commentary."""


def load_dataset(path: Path) -> list[dict]:
    """Load JSONL file; return list of JSON objects."""
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def get_answer(entry: dict) -> str:
    """Single string for SPARQL result: answer or first of answers; list joined if multiple."""
    ans = entry.get("answer")
    if ans is not None:
        return str(ans)
    answers = entry.get("answers", [])
    if not answers:
        return ""
    if len(answers) == 1:
        return str(answers[0])
    return ", ".join(str(a) for a in answers)


def load_existing_ids(path: Path) -> set[str]:
    """Load all 'id' values from an existing JSONL output file as strings. Used for resume."""
    ids: set[str] = set()
    if not path.exists():
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                id_val = obj.get("id")
                if id_val is not None:
                    ids.add(str(id_val))
            except json.JSONDecodeError:
                continue
    return ids


def call_primary_llm(
    system_prompt: str,
    user_message: str,
    retry_json_message: str | None = None,
    timeout: int = DEFAULT_REQUEST_TIMEOUT,
) -> str:
    """
    Call OpenAI (default model). If retry_json_message is set, on invalid JSON
    retry once by appending it to the user message; if still invalid, raise.
    """
    resolve_openai_api_key()

    def parse_json(raw: str) -> dict | list:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
        raw = re.sub(r"\n?```\s*$", "", raw)
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise json.JSONDecodeError("No JSON object or array found", raw, 0)

    content = openai_chat_text(
        system=system_prompt,
        user=user_message,
        model=PRIMARY_LLM_MODEL,
        temperature=OPENAI_TEMPERATURE,
        timeout=float(timeout),
    ).strip()
    if not content:
        raise RuntimeError("OpenAI returned empty content.")

    try:
        parse_json(content)
        return content
    except json.JSONDecodeError:
        if retry_json_message:
            content2 = openai_chat_text(
                system=system_prompt,
                user=user_message + "\n\n" + retry_json_message,
                model=PRIMARY_LLM_MODEL,
                temperature=OPENAI_TEMPERATURE,
                timeout=float(timeout),
            ).strip()
            if not content2:
                raise RuntimeError("OpenAI retry returned empty content.")
            try:
                parse_json(content2)
                return content2
            except json.JSONDecodeError as e:
                raise RuntimeError(f"OpenAI response was not valid JSON after retry: {e}") from e
        raise RuntimeError("OpenAI response was not valid JSON.") from None


# Backwards-compatible alias
call_claude = call_primary_llm


def parse_rewrite_response(raw: str, fallback_sparql: str, original_question: str = "") -> dict | None:
    """Parse full JSON output; enforce sparql_query unchanged. Tolerate alternate keys and missing fields."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
    raw = re.sub(r"\n?```\s*$", "", raw)
    raw = re.sub(r"^.*?(\{)", r"\1", raw, count=1)  # drop any leading text before first {
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    obj["sparql_query"] = fallback_sparql
    obj["original_question"] = obj.get("original_question") or obj.get("originalQuestion") or original_question
    paras = obj.get("paraphrases")
    if not isinstance(paras, dict):
        paras = {}
    for j, k in enumerate(("o1", "o2", "o3"), 1):
        if k not in paras and str(j) in paras:
            paras[k] = paras[str(j)]
    for k in ("o1", "o2", "o3"):
        if k not in paras:
            paras[k] = ""
    obj["paraphrases"] = paras
    obj["best"] = obj.get("best") or paras.get("o1") or ""
    nla = obj.get("natural_language_answer") or obj.get("naturalLanguageAnswer") or obj.get("natural_language_answer")
    if not nla or not str(nla).strip():
        nla = "The query result is as returned by the SPARQL query."
    obj["natural_language_answer"] = str(nla).strip()
    return obj


def build_user_message(entry: dict) -> str:
    """Format one entry as: Text, SPARQL, SPARQL_Result."""
    text = entry.get("question", "")
    sparql = entry.get("sparql", "").strip()
    result = get_answer(entry)
    return f"Text:\n{text}\n\nSPARQL:\n{sparql}\n\nSPARQL_Result:\n{result}"


def process_entry(
    entry: dict,
    retry_json_message: str = "Return valid JSON only.",
    timeout: int = DEFAULT_REQUEST_TIMEOUT,
) -> tuple[dict | None, str | None]:
    """Send Text + SPARQL + SPARQL_Result; get full JSON; return (output dict or None, error)."""
    question = entry.get("question", "")
    if not question.strip():
        return None, "Empty question"
    sparql = entry.get("sparql", "").strip()
    user_message = build_user_message(entry)
    try:
        content = call_claude(
            SYSTEM_PROMPT,
            user_message,
            retry_json_message=retry_json_message,
            timeout=timeout,
        )
    except Exception as e:
        return None, f"OpenAI call failed: {e}"
    out = parse_rewrite_response(content, sparql, entry.get("question", ""))
    if out is None:
        return None, "Parse failed: invalid JSON or missing keys"
    out["id"] = str(entry.get("id", ""))
    out["num_hops"] = entry.get("num_hops", 1)
    out["type"] = entry.get("type", "")
    out["difficulty_tags"] = entry.get("difficulty_tags", [])
    return out, None


def build_batch_user_message(entries: list[dict]) -> str:
    """Multiple entries: --- Entry N --- then Text, SPARQL, SPARQL_Result."""
    parts = []
    for i, e in enumerate(entries, start=1):
        parts.append(f"--- Entry {i} ---\n{build_user_message(e)}")
    return "\n\n".join(parts)


def parse_batch_response(raw: str, entries: list[dict]) -> list[dict] | None:
    """Parse JSON array of full output objects; enforce sparql per entry. Return list of dicts or None."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
    raw = re.sub(r"\n?```\s*$", "", raw)
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        arr = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(arr, list) or len(arr) != len(entries):
        return None
    result = []
    for obj, entry in zip(arr, entries):
        if not isinstance(obj, dict):
            return None
        sparql = entry.get("sparql", "").strip()
        obj["sparql_query"] = sparql
        obj["original_question"] = obj.get("original_question") or obj.get("originalQuestion") or entry.get("question", "")
        paras = obj.get("paraphrases") or {}
        for j, k in enumerate(("o1", "o2", "o3"), 1):
            if k not in paras and str(j) in paras:
                paras[k] = paras[str(j)]
        for k in ("o1", "o2", "o3"):
            if k not in paras:
                paras[k] = ""
        obj["paraphrases"] = paras
        obj["best"] = obj.get("best") or paras.get("o1", "")
        nla = obj.get("natural_language_answer") or obj.get("naturalLanguageAnswer")
        obj["natural_language_answer"] = (nla and str(nla).strip()) or "The query result is as returned by the SPARQL query."
        obj["id"] = str(entry.get("id", ""))
        obj["num_hops"] = entry.get("num_hops", 1)
        obj["type"] = entry.get("type", "")
        obj["difficulty_tags"] = entry.get("difficulty_tags", [])
        result.append(obj)
    return result


def process_batch(
    entries: list[dict],
    retry_json_message: str = "Return valid JSON only.",
    timeout: int = DEFAULT_REQUEST_TIMEOUT,
) -> list[tuple[dict | None, str | None]]:
    """One API call for all entries; on parse failure fall back to one-by-one."""
    if not entries:
        return []
    user_msg = build_batch_user_message(entries)
    try:
        content = call_claude(
            BATCH_SYSTEM_PROMPT,
            user_msg,
            retry_json_message=retry_json_message,
            timeout=timeout,
        )
    except Exception:
        return [process_entry(entry, retry_json_message, timeout=timeout) for entry in entries]
    parsed = parse_batch_response(content, entries)
    if parsed is not None:
        return [(obj, None) for obj in parsed]
    return [process_entry(entry, retry_json_message, timeout=timeout) for entry in entries]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Rewrite KGQA dataset via OpenAI (gpt-4o); 3 paraphrases, best, natural answer; SPARQL unchanged. Crash-safe, resumable."
    )
    parser.add_argument("-i", "--input", type=Path, default=None, help="Input JSONL path (default: kgqa_dataset.jsonl)")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N entries")
    parser.add_argument("--start-from", type=int, default=None, metavar="N", help="Start from question N (1-based); process from N to end and APPEND to output. Use e.g. 251 if you already have 250.")
    parser.add_argument("--resume", action="store_true", help="Resume: skip entries whose id is already in output (default: overwrite and process ALL entries)")
    parser.add_argument("--batch-size", type=int, default=10, help="Questions per API call (default: 10, faster)")
    parser.add_argument("--timeout", type=int, default=DEFAULT_REQUEST_TIMEOUT, help=f"OpenAI request timeout in seconds (default: {DEFAULT_REQUEST_TIMEOUT})")
    parser.add_argument("--debug", action="store_true", help="Print extra debug on first parse failure")
    args = parser.parse_args()

    default_input = PROJECT_ROOT / "kgqa_dataset.jsonl"
    input_path = args.input if args.input is not None else default_input
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    if not input_path.exists():
        # Fallback: try other common files in project folder
        for fallback in ("kgqa_dataset.jsonl", "kgqa_dataset premier.jsonl", "kgqa_dataset.jsonl"):
            p = PROJECT_ROOT / fallback
            if p.exists():
                input_path = p
                print(f"Using input: {input_path}", file=sys.stderr)
                break
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        print("Create kgqa_dataset.jsonl (or run with -i path/to/your.jsonl)", file=sys.stderr)
        sys.exit(1)

    try:
        resolve_openai_api_key()
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    entries = load_dataset(input_path)
    if args.limit is not None:
        entries = entries[: args.limit]
    if args.start_from is not None:
        start = max(1, args.start_from)
        if start > len(entries):
            print(f"No entries left from position {start} (input has {len(entries)}).", file=sys.stderr)
            sys.exit(1)
        entries = entries[start - 1 :]
        print(f"Start-from {start}: processing {len(entries)} entries (from question {start} to end). Will APPEND to {OUTPUT_PATH.name}.", file=sys.stderr)
    n = len(entries)
    if n == 0:
        print("No entries in input file.", file=sys.stderr)
        sys.exit(1)

    if args.resume or args.start_from is not None:
        existing_ids = load_existing_ids(OUTPUT_PATH) if args.resume else set()
        if existing_ids:
            print(f"Resume: {len(existing_ids)} IDs already in {OUTPUT_PATH.name}. Skipping those.", file=sys.stderr)
        out_mode = "a" if OUTPUT_PATH.exists() else "w"
    else:
        existing_ids = set()
        out_mode = "w"
        print(f"Overwrite mode: all {n} entries will be processed. Output: {OUTPUT_PATH.name}", file=sys.stderr)

    skipped = failed = written = 0
    interrupted = False
    batch_size = max(1, args.batch_size)
    retry_msg = "Return valid JSON only."

    with open(OUTPUT_PATH, out_mode, encoding="utf-8") as out_f, open(
        FAILURES_PATH, "a", encoding="utf-8"
    ) as fail_f:
        k = 0
        while k < n:
            try:
                chunk = entries[k : k + batch_size]
                to_process: list[tuple[dict, int]] = []

                for j, entry in enumerate(chunk):
                    i = k + j + 1
                    entry_id = str(entry.get("id", i))
                    if entry_id in existing_ids:
                        skipped += 1
                        print(f"Processing {i} / {n} | Written: {written} | Skipped: {skipped} | Failed: {failed}", file=sys.stderr)
                    else:
                        to_process.append((entry, i))

                if to_process:
                    try:
                        batch_entries = [e for e, _ in to_process]
                        batch_results = process_batch(batch_entries, retry_json_message=retry_msg, timeout=args.timeout)
                        for (entry, i), (out, err) in zip(to_process, batch_results):
                            entry_id = str(entry.get("id", i))
                            if out is None:
                                failed += 1
                                fail_f.write(
                                    json.dumps({"entry": entry, "error": err or "unknown"}, ensure_ascii=False) + "\n"
                                )
                                fail_f.flush()
                            else:
                                out["id"] = entry_id
                                out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
                                out_f.flush()
                                if args.resume:
                                    existing_ids.add(entry_id)
                                written += 1
                            print(f"Processing {i} / {n} | Written: {written} | Skipped: {skipped} | Failed: {failed}", file=sys.stderr)
                    except KeyboardInterrupt:
                        print("\nInterrupted. Output and failures written so far are safe.", file=sys.stderr)
                        interrupted = True
                        break
                    except Exception as e:
                        for entry, i in to_process:
                            failed += 1
                            try:
                                fail_f.write(json.dumps({"entry": entry, "error": str(e)}, ensure_ascii=False) + "\n")
                                fail_f.flush()
                            except Exception:
                                pass
                            print(f"Processing {i} / {n} | Written: {written} | Skipped: {skipped} | Failed: {failed}", file=sys.stderr)

                k += len(chunk)
            except KeyboardInterrupt:
                print("\nInterrupted. Output and failures written so far are safe.", file=sys.stderr)
                interrupted = True
                break

    if interrupted:
        sys.exit(0)
    print(f"Done. Written: {written} | Skipped: {skipped} | Failed: {failed}", file=sys.stderr)
    if failed > 0:
        print(f"Failures logged to {FAILURES_PATH}", file=sys.stderr)
    # Report actual line count in output file (so you can confirm total = existing + written)
    try:
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            total_lines = sum(1 for line in f if line.strip())
        print(f"Total lines in {OUTPUT_PATH.name}: {total_lines}", file=sys.stderr)
    except OSError:
        pass


if __name__ == "__main__":
    main()
