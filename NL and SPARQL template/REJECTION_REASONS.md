# Why entries are rejected by validate_kgqa_strict

The validator keeps only QA pairs that look like **natural questions** and **valid SPARQL**, and where the **question intent matches the query type**. Below is what each rejection reason means and how to fix or avoid it.

---

## Natural language (NL) checks

| Code | Meaning | Example / Fix |
|------|----------|----------------|
| **empty_question** | The question text is empty. | Ensure `best` or `question` is set and not blank. |
| **nl_contains_uri** | The question contains a URL or URI (e.g. `http://`, `www.`, `urn:`). | Paraphrase without exposing URIs. |
| **nl_contains_angle_brackets** | The question contains `<...>`. | Use natural wording, not XML/turtle syntax. |
| **nl_raw_ontology_prefix** | The question contains prefixes like `rdf:`, `owl:`, `xsd:`. | Use natural language, not ontology prefixes. |
| **nl_sparql_keyword** | A SPARQL keyword appears in the question (e.g. **SELECT**, **WHERE**, **FILTER**, **DISTINCT**, **ORDER**, **LIMIT**, **AS**). | Rephrase so the question doesn’t use these words (e.g. “in which” instead of “where”, “number of” instead of “distinct”). |
| **nl_technical_artifact** | The question contains technical names (e.g. `NamedIndividual`, `durationAge`, `beginOf`, `inXSDDate`, `hasBeenVaccinated`). | Use normal words (e.g. “start date”, “vaccination”, “age”). |
| **nl_underscore_heavy_identifier** | The question has identifiers with many underscores (e.g. `birthDate_...`, `State_..._123`). | Use readable names or generic wording. |
| **nl_namespace_fragment** | The question mentions ontology/namespace fragments (e.g. `ontology.eil`, `w3.org`). | Remove or paraphrase. |
| **nl_repetitive_machine_like** | The question repeats “that” in an unnatural way. | Simplify or rephrase. |
| **nl_unresolved_placeholder** | The question still has placeholders like `<C>` or `#LOCATING`. | Replace with real wording. |

---

## SPARQL structure checks

| Code | Meaning | Fix |
|------|----------|-----|
| **sparql_empty** | No SPARQL query. | Provide a non-empty `sparql_query` or `sparql`. |
| **sparql_missing_select_or_ask** | The query doesn’t start with `SELECT` or `ASK`. | Use a proper SELECT or ASK query. |
| **sparql_missing_where** | There is no `WHERE { ... }`. | Add a WHERE block. |
| **sparql_unbalanced_braces** | `{` and `}` don’t match. | Fix the SPARQL braces. |
| **sparql_meta_class** | The query uses meta classes (e.g. `owl:NamedIndividual`, `rdfs:Class`). | Use instance-level patterns only. |

---

## Question–SPARQL intent (semantic) checks

| Code | Meaning | Fix |
|------|----------|-----|
| **semantic_how_many_without_count** | The question asks “how many” but the SPARQL has no `COUNT`. | Use `SELECT (COUNT(...) AS ?count)` (or similar) in the query. |
| **semantic_yes_no_without_ask_or_boolean** | The question is yes/no (e.g. “Is…?”, “Does…?”) but the SPARQL is a plain `SELECT`, not `ASK` or a boolean result. | Use `ASK { ... }` (or equivalent) for yes/no questions. |
| **semantic_ask_but_nl_not_yes_no** | The SPARQL is `ASK` (yes/no) but the NL doesn’t look like a yes/no question. | Either rephrase the question as yes/no, or change the query to SELECT. **Common cause:** `best` is set to `"o1"` (or `"o2"`/`"o3"`) instead of the actual question text; the validator then sees “o1” as the question and rejects. Fix by setting `best` to the chosen paraphrase string, e.g. `best: "Is the building number of Address Casablanca 32 linked to..."`. |

---

## Seeing why your entries were rejected

1. Run the validator with a rejected file:
   ```bash
   python validate_kgqa_strict.py improved_kgqa_dataset.jsonl -o validated.jsonl --valid-only --rejected rejected.jsonl
   ```
2. Run the explanation script on `rejected.jsonl`:
   ```bash
   python explain_rejections.py rejected.jsonl
   ```
   This prints a summary of each reason, short explanations, and example questions.

You can also open `rejected.jsonl`: each line is one rejected entry and includes a list `"_rejected_reason": ["reason1", "reason2"]` explaining why it was rejected.
