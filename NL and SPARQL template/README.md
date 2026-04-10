# KGQA Dataset Pipeline — Generation + Rewriting

Minimal pipeline to produce a **benchmark-ready KGQA dataset**: (1) template-based generation, (2) natural-language rewriting via OpenAI, (3) strict validation filter.

## Requirements

- Python 3.8+
- Dependencies: `rdflib`, `PyYAML` (generation); `openai` (rewriting). See `requirements.txt`.
- **Ontology:** RDF TTL at `../Application/ontology/covid_inferred.ttl` (relative to this folder). The generator expects this path.
- **Rewriting:** Set `OPENAI_API_KEY` in your environment before running the improvement step.

## Pipeline (three steps)

### Step 1 — Generate synthetic questions

```bash
pip install -r requirements.txt
python kgqa_dataset_generator_fixed.py -n 500 -o kgqa_dataset.jsonl --seed 42
```

- **Input:** RDF graph (`../Application/ontology/covid_inferred.ttl`), templates (`templates/nl_sparql_templates.yaml`).
- **Output:** `kgqa_dataset.jsonl` (or path given by `-o`) with `question`, `sparql`, `answer`, `answers`, `id`, `type`, etc.
- Details: see **README_GENERATOR.md** and **KGQA_GENERATOR_EXPLAINED.md**.

### Step 2 — Rewrite questions into natural language

```bash
set OPENAI_API_KEY=your-key
python improvement_pipeline.py -i kgqa_dataset.jsonl
```

Or on Windows: **RUN_IMPROVEMENT.bat** (set `OPENAI_API_KEY` first; default input is `kgqa_dataset.jsonl`).

- **Input:** JSONL from Step 1 (or a subset). Override with `-i path/to/input.jsonl`.
- **Output:** `improved_kgqa_dataset.jsonl` (rewritten questions, same SPARQL/answers), `improved_kgqa_failures.jsonl` (if any).
- By default the script **overwrites** the output and processes all input lines (no skip). Use `--resume` to append/skip already-written IDs, or `--start-from N` to process from question N to end and append.

### Step 3 — Validate (filter incoherent QA pairs)

```bash
python validate_kgqa_strict.py improved_kgqa_dataset.jsonl -o validated.jsonl --valid-only
```

- **Input:** JSONL from Step 2 (or Step 1). Uses only the NL question (`best` or `question`) and the SPARQL (`sparql_query` or `sparql`).
- **Output:** Strict filter — keeps only semantically coherent and logically valid QA pairs. Rejected entries get a `_rejected_reason` list (URIs in NL, SPARQL keywords in question, malformed SPARQL, question–SPARQL mismatch, etc.).
- **Options:**
  - `--valid-only` : write only accepted entries (no `_rejected_reason` in output).
  - `--rejected fichier.jsonl` : write rejected entries to a separate file.
- The validator does **not** rewrite or fix; it only filters. Use the output as the final benchmark dataset.

## Repository layout (minimal)

```
NL and SPARQL template/
├── README.md                    ← this file (pipeline overview)
├── README_GENERATOR.md          ← generator usage and template notes
├── KGQA_GENERATOR_EXPLAINED.md  ← detailed generator design
├── SANITY_CHECKLIST.md          ← checks after generator changes
├── requirements.txt
├── kgqa_dataset_generator_fixed.py   ← Step 1: generation
├── improvement_pipeline.py            ← Step 2: rewriting
├── validate_kgqa_strict.py            ← Step 3: strict validation filter
├── kgqa_candidate_filter.py          ← used by generator
├── kgqa_whitelist.py
├── kgqa_answer_format.py
├── kgqa_diversity.py
├── templates/
│   └── nl_sparql_templates.yaml      ← generation templates
├── prompts/
│   ├── improve_question_quality.md  ← rewriting criteria (reference)
│   └── improve_question_quality.json
├── RUN_IMPROVEMENT.bat               ← Windows: run improvement (set OPENAI_API_KEY)
└── dataset/                           ← optional: place outputs here

../Application/
└── ontology/
    └── covid_inferred.ttl             ← KG used by generator (path fixed in script)
```

## Reproducibility

- **Generation:** Same `--seed` and same RDF/templates produce the same question set.
- **Rewriting:** Deterministic only if you fix model/temperature (script uses gpt-4o, temperature 0).

## Output → benchmark

Use **`validated.jsonl`** (after Step 3) as the final benchmark dataset. Alternatively, use `kgqa_dataset.jsonl` (synthetic only) or `improved_kgqa_dataset.jsonl` (rewritten, unvalidated). Each line is one (question, SPARQL, answer(s)); split train/dev/test as needed for your evaluation.
