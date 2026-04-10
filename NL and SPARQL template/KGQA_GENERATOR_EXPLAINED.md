# kgqa_dataset_generator_fixed — Detailed Explanation

## 1) High-level goal and expected inputs/outputs

### Goal
Generate a **synthetic KGQA (Knowledge Graph Question Answering) dataset**: each item is a natural-language question, a SPARQL 1.1 query, and one or more answers. The generator uses a **two-stage architecture** (Locating → Asking), **OWL-compatible** patterns, and a **whitelist** of allowed classes/properties. It supports **resume** (append to existing JSONL, skip duplicate SPARQL) and **streaming write** with optional fsync.

### Inputs
| Input | Source | Format |
|-------|--------|--------|
| **RDF graph** | File (default: `Application/ontology/covid_inferred.ttl`) | Turtle |
| **Templates** | File (default: `templates/nl_sparql_templates.yaml`) | YAML (asking + locating strategies) |
| **Existing output** (resume) | Optional JSONL at `output_path` | One JSON object per line |

### Outputs
| Output | Path | Format |
|--------|------|--------|
| **Dataset** | `-o` / `output_path` (default: `kgqa_dataset.jsonl`) | JSONL: `question`, `sparql`, `answer`, `answers`, `id`, `type`, `template_name`, `signature`, `num_hops`, `difficulty_tags` |
| **Console** | stdout/stderr | Progress, phase timings, final report (quotas, rejections, slow queries) |

### CLI
- `-n` / `--total`: total questions (default 100). With resume, only `total - existing_count` are generated.
- `-o` / `--output`: output JSONL path.
- `--rdf`: RDF TTL path.
- `--seed`: random seed (default 42) for reproducibility.
- `--fast`: lighter index (fewer entities/patterns), skip multi_hop/logical in distribution, fewer retries.

### Environment
No required env vars. Paths default to `PROJECT_ROOT` (script directory) and `APPLICATION_ROOT = PROJECT_ROOT.parent / "Application"`.

---

## 2) Step-by-step pipeline flow

1. **Parse CLI** → `total_questions`, `output_path`, `rdf_path`, `seed`, `fast`.
2. **Resume** (if `output_path` exists): load lines, parse JSON, extract normalized SPARQL → `seen_queries`; count → `existing_count`. `run_target = total_questions - existing_count`.
3. **Load RDF** → `Graph` via `load_rdf(rdf_path)`.
4. **Build KGIndex** → `KGIndex(g, fast=fast)`: instances by class, object/datatype props, 2-hop/3-hop patterns (whitelist-only), `allowed_properties` / `allowed_classes`.
5. **Build subclass closure** → `build_subclass_closure(g)` for intersection validity (no super/subclass in AND).
6. **Load templates** → `load_templates(templates_path)` → `TemplateStore(raw)`.
7. **Quotas** → From `BALANCED_TYPE_PERCENTAGES` (or `DEFAULT_TARGET_DISTRIBUTION` / `FAST_TARGET_DISTRIBUTION` if not balanced): `balanced_target_counts(run_target)` or `compute_quotas(run_target, distribution)`.
8. **Main loop** (balanced mode):
   - For each slot: `qm.pick_required_request()` → `(required_type, require_multihop)`.
   - If `require_multihop`, use multi_hop generators; else use `balanced_generators[required_type]`.
   - Up to `MAX_ATTEMPTS_PER_ITEM` attempts: call generator → postprocess NL → `validate_final` (run SPARQL, check non-empty, NL no technical) → `validate_whitelist_final` (triple-based predicate/type checks) → duplicate check (`normalize_query(sparql)` in `seen_queries`) → `qm.can_accept` → diversity `dc.would_accept` → `dc.record_accept` → `correct_answer_format` → assign `id`, `type`, `template_name`, `signature` → `stream_write_accepted`.
   - If a slot cannot be filled (e.g. multi_hop), redistribute: `try_fill_slots(missing_total, type_name, apply_diversity=False)` for types in `REDISTRIBUTION_PRIORITY`.
9. **Quota-first mode** (non-balanced): shuffle types, fill each type up to quota via `try_fill_slots`, then redistribute missing.
10. **Close file**, build report (per-type counts, missing, rejections, diversity stats, slow queries), print FINAL REPORT.

**Major functions (order of use):**
- `load_rdf`, `load_templates`, `build_subclass_closure`, `get_whitelisted_classes`
- `KGIndex._build`, `TemplateStore.get_asking_query` / `get_locating_where`
- Per-type: `try_generate_count`, `try_generate_qualifier_literal`, `try_generate_qualifier_relational`, `try_generate_multi_hop`, `try_generate_comparison`, `try_generate_logical`
- Multi-hop: `try_generate_multi_hop` → `generate_from_path_variants` or `_try_multi_hop_with_loc`; variants: `_multihop_variant_queryattribute_target`, `_multihop_variant_verify_target`, `_multihop_variant_count_targets`, `_multihop_variant_compare_targets`
- Validation: `postprocess_question`, `validate_final`, `validate_whitelist_final`, `correct_answer_format`
- Write: `stream_write_accepted` (write + flush; fsync every `FSYNC_EVERY_N`)

---

## 3) Two-stage architecture (Locating vs Asking)

- **Locating** binds the variable `?e` (and optionally `?target_var` in multi-hop). It is a SPARQL snippet (e.g. `?e a <C> .`, or `?e a <C> . ?e <P1> ?mid . ?mid <P2> <E>`) that identifies the set of entities the question is about.
- **Asking** consumes that set and asks something about it: count, attribute value, name, verify, comparison (max/min), etc. Placeholders like `<C>`, `<K>`, `<P>`, `<E>`, `<V>` are filled from the KG and whitelist.
- **Variable reuse**: Locating uses `?e` (and in multi-hop `?target_var`). Asking templates add patterns such as `?e <K> ?val` or `COUNT(DISTINCT ?e)`. For Count/SelectAmong, the template contains `# LOCATING_SNIPPET` replaced by the full locating WHERE snippet so that `?e` is bound by the locating part and used in the asking part.
- **Composition**: e.g. Count + ConceptName → locating `?e a <C> .` is substituted into the asking template’s `# LOCATING_SNIPPET`; then `<C>` is replaced with the chosen class URI. Logical (Intersection/Union) composes two locating snippets with AND or UNION.

---

## 4) Template selection and instantiation

- **Selection**: Driven by **type** (count, qualifier, comparison, multi_hop, logical, verify). Each type maps to asking strategies in `TYPE_ASKING` and optionally locating in `TYPE_LOCATING_REQUIREMENT`. The **QuotaManager** (balanced mode) picks `(required_type, require_multihop)`; **balanced_generators** maps type to a list of `(callable, actual_type)`. One generator is chosen at random per attempt.
- **Placeholders**: Tokens `<C>`, `<C2>`, `<E>`, `<E2>`, `<K>`, `<P>`, `<P1>`, `<P2>`, `<P3>`, `<V>`, `<OP>`, `<K1>`, `<K2>`, `<K1_value>` are replaced by `replace_placeholders(text, bindings)`. If any remain after composition, the record is rejected (`has_unreplaced_placeholders`).
- **Quotas**: Enforced by **QuotaManager** (`target_by_type`, `count_by_type`, `target_multihop`, `count_multihop`) and **DiversityController** (signature cap, bucket targets). Verify is 0% in balanced distribution; multi_hop has a fixed percentage (e.g. 20%).
- **Signatures**: `compute_signature(rec, type_name)` → `type|asking|locating|property_path|main_class` for diversity cap. `template_name` in output is the asking template; `signature` is e.g. `Count_ConceptName` or `QueryAttribute_MultiHop2`.

---

## 5) SPARQL construction and validation

- **Construction**: Templates from YAML provide `query` strings with placeholders. Snippets are combined (e.g. locating substituted into asking), then `replace_placeholders` fills URIs and literals. Literals use `literal_to_sparql()` (typed when possible; xsd:string for untyped strings). Filters use `build_verify_filter()` for datatype-aware comparisons (xsd:date, xsd:decimal, etc.).
- **SPARQL 1.1**: SELECT/ASK only. No UPDATE. Uses `BIND`, `FILTER`, `ORDER BY`, `LIMIT 1` (or no LIMIT for count). DISTINCT used where needed (e.g. multi-hop `SELECT DISTINCT ?val`).
- **Prefixes**: Queries use full URIs in angle brackets (`<http://...>`); no prefix expansion in the script.
- **Typing**: Type triples use `?e a <ClassURI>`. Numeric/date ORDER BY use BIND(xsd:decimal(?val) AS ?valNum) or equivalent per `datatype_rules` in the YAML.
- **Validation**: `validate_final` re-executes SPARQL and requires non-empty result and clean NL. `validate_whitelist_final` parses triples via `_parse_sparql_triple_tokens`: only **predicate** is checked against `allowed_properties`; only **object** of type triples is checked against `allowed_classes`; subject and non-type object are not validated as properties. Intersection of two classes is rejected if one is super/subclass of the other (`is_valid_intersection`).

---

## 6) Answers: obtaining and formatting

- **Execution**: `build_and_execute(g, query_str, allow_multi_answer, slow_query_log)` runs the query. ASK → returns `[["true"]]` or `[["false"]]`. SELECT → list of rows; each binding is stringified (Literal → `str(v)`).
- **Single vs list**: `answer` is the primary answer (first row, first column for single-value; or count/yes/no). `answers` is the list of all acceptable answers (e.g. all rows’ first column for multi-answer).
- **Datatypes**: Literals are returned as strings; URIs as strings. Booleans for ASK are `"true"` / `"false"`.
- **Formatting**: `correct_answer_format(entry)` (from `kgqa_answer_format`): for ASK, answer must start with "Yes," or "No," (full sentence); for SELECT with What/Which/When/Where, answer must not start with Yes/No; strips confirmation words. Does not change question, SPARQL, or semantics.

---

## 7) Filtering and validation rules

- **Technical URIs** (`is_technical_uri`): Blacklist namespaces (owl, rdf, rdfs, xsd, skos). Rejected for class/property sampling and in NL.
- **Whitelist**: Only `is_allowed_class` / `is_allowed_property` (from `kgqa_whitelist` local names). Excluded classes `is_excluded_class` (e.g. State, Activity). Final SPARQL validated by `validate_whitelist_final` (predicate → property, type object → class).
- **Class/property candidates**: `get_filtered_classes(index, min_instances=MIN_CLASS_INSTANCES, min_prop_usage=MIN_PROP_USAGE, require_props=True)`; `is_valid_property_candidate(p, ..., expected_value_kind, min_usage=MIN_PROP_USAGE)`; `is_valid_entity_candidate(e, p, index)`. Meta-class blacklist, OWLAPI error namespace, BNodes excluded.
- **NL**: No raw URIs, no technical substrings (`NL_TECHNICAL_FORBIDDEN`). `postprocess_question` collapses whitespace and dedupes adjacent tokens; rejects if NL contains "http://" etc.
- **Resampling**: Generators retry with new samples; no explicit resample limit in generator (filter has `MAX_RESAMPLE_TRIES`). Failed attempts counted in `failed_by_type` / `failed_by_template_group`.
- **Unanswerable**: Empty result or empty answer string rejected; `ALLOW_ZERO_COUNT` controls whether count "0" is accepted.
- **Intersection**: For logical AND, `is_valid_intersection(c1, c2, subclass_closure)` forbids same class or super/subclass pair.

---

## 8) Diversity controller

- **Coverage targets**: `COVERAGE_TARGETS` by main property (e.g. hasCovidTest, hasBeenVaccinated, hasState). `get_bucket_key(rec)` → first predicate local name or "other". Bucket count capped per target; excess rejected (`REJECT_BUCKET_FULL`).
- **Signature cap**: `cap_per_signature` (default 25). Same structural signature (type|asking|locating|path|main_class) cannot exceed cap (`REJECT_SIGNATURE_CAP`).
- **Windowing**: `recent_entities` and `recent_properties` are deques (maxlen=`window_size_recent`). Each accepted record pushes entity URIs and predicate URIs. Reject if any entity (or property) appears ≥ `max_entity_reuse_recent` (or `max_property_reuse_recent`) in the window (`REJECT_ENTITY_REUSE`, `REJECT_PROPERTY_REUSE`).
- **Anti-popularity**: `weighted_choice` / `weighted_choice_pairs`: weights = 1/(1+usage); prefer less-used entities/properties/classes. Can be disabled with `enable_anti_popularity=False`.
- **Deduping**: Normalized SPARQL (`normalize_query`) in `seen_queries`; duplicate queries are never written.

---

## 9) Randomness and reproducibility

- **Source**: `random.Random(seed)` created once in `run_generator` (default `seed=42`) and passed to all generators and `QuotaManager`. No global `random` in the main loop.
- **Reproducibility**: Same `seed` and same inputs (RDF, templates, existing output) produce the same sequence of attempts and accept/reject decisions. CLI `--seed` sets the seed.
- **Shuffle**: `rng.shuffle` used for type order, path variants, and candidate lists. Multi-hop pattern order is shuffled per run.

---

## 10) Performance hotspots

- **RDF load**: `g.parse(path, format="turtle")` — time and memory scale with TTL size.
- **KGIndex._build**: Iterates all triples; builds `instances_by_class`, `out_object_props`, `out_datatype_props`, `prop_usage`; then 2-hop/3-hop pattern enumeration over a sample of entities (`max_entities`, `max_patterns`, `max_three_hop`). With `fast=True`, lower caps (300 entities, 800 2-hop, 200 3-hop) reduce time and memory.
- **get_whitelisted_classes**: Calls `get_filtered_classes` (iterates classes, counts instances, optional nontrivial-fact check). Called many times per run; no cache by default.
- **whitelist_uri_to_surface**: For each URI/kind, may call `index.get_label(uri)` (triple lookup or dict). Called for every class/property/entity in NL and in multi-hop path strings.
- **try_generate_qualifier_relational**: Builds `candidates` by iterating `index.entities_with_props` and for each `out_object_props_allowed.get(s, [])` — O(entities × degree).
- **Multi-hop**: For each pattern attempt, multiple variant calls (QueryAttribute, Verify, Count, SelectAmong); each may run SPARQL. Up to 300 (2-hop) or 150 (3-hop) pattern attempts per slot when multi_hop is required.
- **validate_final**: Re-executes SPARQL for every candidate record (double execution for accepted ones: once in generator, once in validation).
- **Resume**: Loads full output file into memory (lines); `seen_queries` holds normalized query strings — memory linear in existing dataset size.

---

# Optimization summary (implemented)

## List of concrete optimizations

| # | What / Where | Why | Expected impact |
|---|----------------|-----|-----------------|
| 1 | **Cache `get_whitelisted_classes(index)`** — module-level cache keyed by `id(index)`; populated on first call, returned on subsequent calls. | `get_whitelisted_classes` calls `get_filtered_classes` and list comprehensions over classes; used in count, comparison, logical, qualifier. | Fewer repeated iterations over all classes; faster slot filling. |
| 2 | **Cache `whitelist_uri_to_surface` per index** — store on `index._surface_cache` dict keyed by `(uri, kind)`. | Called for every class/property/entity in NL and path strings; may call `get_label`. | Fewer label lookups and CamelCase splits; lower CPU per question. |
| 3 | **Cache TemplateStore getters** — `get_asking_query` / `get_locating_where` results in `self._ask_cache` / `self._loc_cache` keyed by `(name, variant)`. | Same template (e.g. Count/0, ConceptName/0) is fetched many times per run. | Fewer YAML dict traversals. |
| 4 | **Cache `KGIndex.get_entities_for_class(c)`** — in KGIndex, `_entities_for_class_cache` dict; compute and store on first call per class. | Used in count, qualifier, comparison, logical; same class can be queried repeatedly across attempts. | O(1) after first call per class; less list building. |
| 5 | **Cache `is_valid_property_candidate` in filter** — in `kgqa_candidate_filter`, optional cache keyed by `(id(index), p_uri, subject_class_uri, expected_value_kind, allow_metadata, min_usage)`. | Function iterates all `out_object_props`/`out_datatype_props`; called very frequently with same (p, kind). | Large reduction in repeated iterations over index. |
| 6 | **Phase timers** — collect (phase_name, duration) in `run_generator` for load RDF, build index, subclass closure, load templates, generation; print summary at end. | Makes it easy to see where time is spent without changing logic. | Better diagnostics; no behavior change. |
| 7 | **Log SPARQL snippet on execution exception** — in `build_and_execute`, on `except` log at DEBUG the exception and first 200 chars of query. | Failures are easier to debug. | Better debuggability. |
| 8 | **Type hints and docstrings** — add return types and short docstrings where missing for key helpers. | Clarity and maintainability. | No behavior/performance change. |

## Sanity checklist (behavior unchanged)

- [ ] **Same total and per-type counts**: Run with fixed `--seed 42 -n 100` twice (fresh output); compare `per_type_count` and `total_generated` — should be identical.
- [ ] **Same validation pass rate**: Compare `rejection_stats` (and optionally `failed_attempts_per_type`) between runs with same seed and target — should match.
- [ ] **Output schema unchanged**: Each written line must have the same keys: `question`, `sparql`, `answer`, `answers`, `id`, `type`, `template_name`, `signature`, `num_hops`, `difficulty_tags`.
- [ ] **Whitelist validator**: Run a small set of generated records through `validate_whitelist_final` — same accept/reject as before.
- [ ] **Resume behavior**: Run 1) `-n 50`, then 2) `-n 100` with same seed; second run should add 50 lines and report `total_generated=100`; no duplicate SPARQL in file.
- [ ] **Reproducibility**: Two full runs with same `--seed`, `--rdf`, `-o` (from empty file) produce byte-identical output file.
