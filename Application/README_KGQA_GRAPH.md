# Graph setup for KGQA dataset generation

To generate the synthetic KGQA dataset **with all question types** (including multi-hop), the graph must be prepared so that:

1. **Inferred ontology** exists: `ontology/covid_inferred.ttl` (produced by the inference engine).
2. **Labels** exist on named individuals so multi-hop "QueryName" questions can be answered.

## Pipeline

### 1. Produce the inferred graph (if not already done)

From the `Application` directory:

```bash
python engine.py
```

This reads `ontology/covidapplication.ttl`, runs rules, and writes `ontology/covid_inferred.ttl`.

### 2. Enrich the graph for KGQA

From the `Application` directory:

```bash
python enrich_kg_for_kgqa.py
```

This adds `rdfs:label` to every named individual that does not already have one, using a human-readable form derived from the URI (e.g. `Manifestation_Albert_Marc_1952_20250413` → "Albert Marc 1952 20250413"). A backup is saved as `ontology/covid_inferred.before_enrich.ttl`.

Options:

- `--input path/to/file.ttl` — input graph (default: `ontology/covid_inferred.ttl`)
- `--output path/to/out.ttl` — output graph (default: overwrite input)
- `--no-backup` — do not create a backup file

### 3. Run the KGQA generator

From the `NL and SPARQL template` directory:

```bash
python kgqa_dataset_generator.py -n 500
```

The generator loads `Application/ontology/covid_inferred.ttl` by default. With labels present, multi-hop questions (2-hop and 3-hop) can use "QueryName" when the start entity has a label.

## Why this is needed

- **Multi-hop** templates locate an entity via a path (e.g. *?e manifestationOf ?m . ?m hasState ?target*) and then ask for the name or an attribute of *?e*.
- The generator needs either **rdfs:label** (for "What is the name of...") or a **datatype property** (for "What is the X of...") on that start entity.
- Many individuals in the inferred TTL do not have labels; the enrich script adds them from the URI so all types (including multi_hop) can be instantiated.

## Optional: use a different graph file

To use an enriched copy without overwriting `covid_inferred.ttl`:

```bash
python enrich_kg_for_kgqa.py --output ontology/covid_inferred_labeled.ttl
```

Then run the generator with:

```bash
python kgqa_dataset_generator.py -n 500 --rdf "path/to/Application/ontology/covid_inferred_labeled.ttl"
```
