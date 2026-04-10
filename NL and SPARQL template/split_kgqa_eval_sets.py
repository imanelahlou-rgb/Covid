from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any


SPARQL_KEYS = ("sparql", "query", "best_sparql", "sparql_query")
ANSWER_KEYS = ("answer", "gold_answer", "answers", "natural_language_answer")
QUESTION_KEYS = ("o1", "o2", "o3")
TYPE_KEYS = ("type", "question_type", "hop_type", "label")
SINGLE_HOP = "single-hop"
MULTI_HOP = "multi-hop"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split KGQA dataset into two JSONL eval sets using stratified "
            "single-hop/multi-hop balancing and random question variant selection."
        )
    )
    parser.add_argument(
        "--input-base",
        default="improved_kgqa_dataset_v2",
        help="Dataset base name without extension (.json or .jsonl).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--out1",
        default="eval_set_1.jsonl",
        help="Output file for first split.",
    )
    parser.add_argument(
        "--out2",
        default="eval_set_2.jsonl",
        help="Output file for second split.",
    )
    parser.add_argument(
        "--skip-log",
        default="skipped_examples.log",
        help="Path for skipped examples log.",
    )
    parser.add_argument(
        "--type-log",
        default="question_type_assignment.log",
        help="Path for logging question type source (explicit vs inferred).",
    )
    return parser.parse_args()


def detect_input_file(base_name: str, root: Path) -> Path:
    json_path = root / f"{base_name}.json"
    jsonl_path = root / f"{base_name}.jsonl"

    if json_path.exists():
        return json_path
    if jsonl_path.exists():
        return jsonl_path

    raise FileNotFoundError(
        f"Could not find '{base_name}.json' or '{base_name}.jsonl' in {root}"
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Line {line_no} is not a JSON object.")
                records.append(obj)
        return records

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("JSON input must be a list of objects.")
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Item {i} in JSON array is not an object.")
        return data

    raise ValueError(f"Unsupported file extension: {path.suffix}")


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_question_type(value: Any) -> str | None:
    text = normalize_text(value).lower()
    if not text:
        return None
    compact = text.replace("_", "-").replace(" ", "")

    single_aliases = {
        "single-hop",
        "singlehop",
        "single",
        "1-hop",
        "1hop",
        "one-hop",
        "onehop",
    }
    multi_aliases = {
        "multi-hop",
        "multihop",
        "multi",
        "2-hop",
        "2hop",
        "two-hop",
        "twohop",
        "complex",
    }
    if compact in single_aliases:
        return SINGLE_HOP
    if compact in multi_aliases:
        return MULTI_HOP
    return None


def infer_question_type_from_sparql(sparql: str) -> str:
    """
    Deterministic heuristic for hop type inference.

    Rules:
    - multi-hop if query shows compositional graph traversal:
      - >= 3 non-filter triple patterns in WHERE, or
      - >= 2 variable-to-variable joins, or
      - nested structures/subqueries/path operators commonly used in composed queries.
    - otherwise single-hop.
    """
    cleaned = re.sub(r"#.*", "", sparql)
    lowered = cleaned.lower()

    if "{" not in lowered or "}" not in lowered:
        return SINGLE_HOP

    # Extract likely triple-like statements from all blocks.
    statements = [s.strip() for s in re.split(r"[.;]\s*", cleaned) if s.strip()]
    triple_like_count = 0
    var_join_count = 0

    for stmt in statements:
        stmt_lower = stmt.lower()
        if any(
            token in stmt_lower
            for token in ("filter", "bind", "optional", "values", "group by", "order by", "limit")
        ):
            continue
        tokens = stmt.split()
        if len(tokens) < 3:
            continue
        if tokens[0].startswith("?") and (tokens[1].startswith("?") or tokens[1].startswith("<") or tokens[1] == "a"):
            triple_like_count += 1
            if tokens[0].startswith("?") and len(tokens) > 2 and tokens[2].startswith("?"):
                var_join_count += 1

    nested_or_path = any(
        marker in lowered
        for marker in ("select" + " " + "{", "exists", "not exists", "union", " minus ", " / ", " + ", " * ")
    )

    if triple_like_count >= 3 or var_join_count >= 2 or nested_or_path:
        return MULTI_HOP
    return SINGLE_HOP


def choose_question(example: dict[str, Any], rng: random.Random) -> str:
    candidates = []
    for key in QUESTION_KEYS:
        text = normalize_text(example.get(key))
        if text:
            candidates.append(text)
    # Support datasets where reformulations are nested under "paraphrases".
    paraphrases = example.get("paraphrases")
    if isinstance(paraphrases, dict):
        for key in QUESTION_KEYS:
            text = normalize_text(paraphrases.get(key))
            if text:
                candidates.append(text)
    if not candidates:
        return ""
    return rng.choice(candidates)


def pick_first_non_empty(example: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = example.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            if value.strip():
                return value.strip()
            continue
        if isinstance(value, list):
            if len(value) > 0:
                return value
            continue
        return value
    return None


def get_question_type_and_source(rec: dict[str, Any], sparql: str) -> tuple[str, str]:
    for key in TYPE_KEYS:
        normalized = normalize_question_type(rec.get(key))
        if normalized is not None:
            return normalized, f"explicit:{key}"
    return infer_question_type_from_sparql(sparql), "inferred:sparql"


def transform_examples(
    records: list[dict[str, Any]], rng: random.Random
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    processed: list[dict[str, Any]] = []
    skipped_logs: list[str] = []
    type_logs: list[str] = []

    for idx, rec in enumerate(records):
        question = choose_question(rec, rng)
        if not question:
            skipped_logs.append(f"index={idx} skipped: empty o1/o2/o3")
            continue

        sparql = pick_first_non_empty(rec, SPARQL_KEYS)
        if sparql is None or (isinstance(sparql, str) and not sparql.strip()):
            skipped_logs.append(f"index={idx} skipped: missing sparql/query/best_sparql")
            continue

        answer = pick_first_non_empty(rec, ANSWER_KEYS)
        if answer is None or (isinstance(answer, str) and not answer.strip()):
            skipped_logs.append(f"index={idx} skipped: missing answer/gold_answer/answers")
            continue

        sparql_text = sparql if not isinstance(sparql, str) else sparql.strip()
        question_type, source = get_question_type_and_source(rec, sparql_text)
        type_logs.append(f"index={idx} type={question_type} source={source}")

        processed.append(
            {
                "question": question,
                "sparql": sparql_text,
                "answer": answer,
                "question_type": question_type,
            }
        )

    return processed, skipped_logs, type_logs


def stratified_split(
    rows: list[dict[str, Any]], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    single_bucket = [r for r in rows if r["question_type"] == SINGLE_HOP]
    multi_bucket = [r for r in rows if r["question_type"] == MULTI_HOP]

    rng.shuffle(single_bucket)
    rng.shuffle(multi_bucket)

    single_mid = len(single_bucket) // 2
    multi_mid = len(multi_bucket) // 2

    part1 = single_bucket[:single_mid] + multi_bucket[:multi_mid]
    part2 = single_bucket[single_mid:] + multi_bucket[multi_mid:]

    # Final shuffle keeps per-set ordering random without changing type counts.
    rng.shuffle(part1)
    rng.shuffle(part2)
    return part1, part2


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_skip_log(path: Path, skip_logs: list[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for entry in skip_logs:
            f.write(entry + "\n")


def write_lines(path: Path, lines: list[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def strip_internal_fields(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"question": r["question"], "sparql": r["sparql"], "answer": r["answer"]} for r in rows]


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    rng = random.Random(args.seed)

    input_file = detect_input_file(args.input_base, root)
    records = load_records(input_file)

    processed, skipped_logs, type_logs = transform_examples(records, rng)
    part1, part2 = stratified_split(processed, rng)
    output_part1 = strip_internal_fields(part1)
    output_part2 = strip_internal_fields(part2)

    out1 = root / args.out1
    out2 = root / args.out2
    skip_log_path = root / args.skip_log
    type_log_path = root / args.type_log

    write_jsonl(out1, output_part1)
    write_jsonl(out2, output_part2)
    write_skip_log(skip_log_path, skipped_logs)
    write_lines(type_log_path, type_logs)

    single_count = sum(1 for r in processed if r["question_type"] == SINGLE_HOP)
    multi_count = sum(1 for r in processed if r["question_type"] == MULTI_HOP)
    set1_single = sum(1 for r in part1 if r["question_type"] == SINGLE_HOP)
    set1_multi = sum(1 for r in part1 if r["question_type"] == MULTI_HOP)
    set2_single = sum(1 for r in part2 if r["question_type"] == SINGLE_HOP)
    set2_multi = sum(1 for r in part2 if r["question_type"] == MULTI_HOP)

    print(f"Input file: {input_file}")
    print(f"Total input examples: {len(records)}")
    print(f"Valid examples: {len(processed)}")
    print(f"Type distribution (valid): {SINGLE_HOP}={single_count}, {MULTI_HOP}={multi_count}")
    print(f"Skipped examples: {len(skipped_logs)} (details in {skip_log_path.name})")
    print(f"Wrote {len(output_part1)} rows to {out1.name} ({SINGLE_HOP}={set1_single}, {MULTI_HOP}={set1_multi})")
    print(f"Wrote {len(output_part2)} rows to {out2.name} ({SINGLE_HOP}={set2_single}, {MULTI_HOP}={set2_multi})")
    print(f"Type assignment log: {type_log_path.name}")


if __name__ == "__main__":
    main()
