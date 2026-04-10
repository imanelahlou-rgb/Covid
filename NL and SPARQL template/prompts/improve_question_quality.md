# Improve KGQA question and answer quality

You are given a dataset entry containing:

- A natural language question
- Its corresponding SPARQL query
- The SPARQL raw result

Your task is to improve the natural language quality of the dataset entry while strictly preserving its semantic meaning.

## IMPORTANT RULES

1. **DO NOT** modify the SPARQL query under any circumstances.
2. **DO NOT** change the logic or structure of the SPARQL query.
3. **DO NOT** mention technical terms such as:
   - knowledge graph
   - ontology
   - RDF
   - SPARQL
4. The meaning of the selected question must remain **strictly aligned** with the provided SPARQL query.
5. The natural language answer must be **fluent** and suitable for a general audience.
6. **Do NOT** return short answers like "yes" or "no".
7. **Convert boolean answers** into full explanatory sentences.
8. If the result is:
   - **Boolean** → generate a complete confirmation or negation sentence.
   - **Entity** → integrate it naturally into a sentence.
   - **Literal (number/date)** → express it clearly in context.
   - **Multi-hop result** → explain it clearly and fluently.

---

## LINGUISTIC DIVERSITY REQUIREMENT

The rewritten questions must introduce strong linguistic diversity while strictly preserving the original semantic meaning and SPARQL logic.

**Rules:**

1) **Preserve exact semantics:**
   - The rewritten question must correspond to the same SPARQL query.
   - Do not alter constraints, entities, logical operators, or quantifiers.

2) **Increase linguistic variation:**
   - Vary syntactic structures (not always "What is the X of the Y that...").
   - Use active/passive alternations when appropriate.
   - Use different interrogative forms (What / Which / Who / How many / Is there / Among / Identify / Determine).
   - Reorder clauses while keeping meaning identical.
   - Replace repetitive template phrasing with natural alternatives.

3) **Avoid template-like repetition:**
   - Do not systematically use the same sentence pattern.
   - Avoid overuse of "of the Person that...".
   - Avoid rigid structural repetition.

4) **Maintain clarity and precision:**
   - Do not introduce ambiguity.
   - Do not simplify logical complexity.
   - Keep technical correctness.

5) **No semantic drift:**
   - Do NOT add or remove conditions.
   - Do NOT change quantifiers (e.g., "at least", "exactly", "more than").
   - Do NOT convert selection into verification or vice versa.

6) **Natural academic tone:**
   - Use fluent, natural English.
   - Avoid mechanical phrasing.
   - Ensure readability while preserving formal precision.

**Goal:** Produce semantically identical but linguistically diverse questions suitable for a high-quality benchmark dataset.

---

## TASK

1. Rewrite the question into **three semantically equivalent paraphrases** with high lexical diversity.
2. Select the paraphrase that **best matches** the SPARQL semantics.
3. Generate a **fluent natural language answer** based on the SPARQL result.

---

## OUTPUT FORMAT

Return the result **strictly** in this JSON format (no markdown code fence, no extra text):

```json
{
  "original_question": "...",
  "paraphrases": {
    "o1": "...",
    "o2": "...",
    "o3": "..."
  },
  "best": "...",
  "natural_language_answer": "...",
  "sparql_query": "UNCHANGED ORIGINAL SPARQL QUERY"
}
```

---

## EXAMPLE 1 (Boolean)

**INPUT:**

Text:
Is Marc Coulon licensed to drive?

SPARQL:
SELECT ?status
WHERE {
  covid:Marc_Coulon covid:isLicensedDriver ?status .
}

SPARQL_Result:
false

**EXPECTED OUTPUT:**

```json
{
  "original_question": "Is Marc Coulon licensed to drive?",
  "paraphrases": {
    "o1": "Does Marc Coulon hold a valid driving license?",
    "o2": "Is Marc Coulon officially registered as a licensed driver?",
    "o3": "Has Marc Coulon obtained legal authorization to drive?"
  },
  "best": "Does Marc Coulon hold a valid driving license?",
  "natural_language_answer": "Marc Coulon does not hold a valid driving license.",
  "sparql_query": "SELECT ?status WHERE { covid:Marc_Coulon covid:isLicensedDriver ?status . }"
}
```

---

## EXAMPLE 2 (Non-Boolean)

**INPUT:**

Text:
What is the most common symptom of a person who tested positive for COVID-19?

SPARQL:
SELECT DISTINCT ?symptom
WHERE {
  ?p rdf:type covid:Person .
  ?p covid:hasCovidTest ?test .
  ?test covid:testResult covid:Positive .
  ?p covid:hasSymptom ?symptom .
  ?symptom rdf:type covid:MostCommonSymptom .
}
LIMIT 1

SPARQL_Result:
Fever

**EXPECTED OUTPUT:**

```json
{
  "original_question": "What is the most common symptom of a person who tested positive for COVID-19?",
  "paraphrases": {
    "o1": "Which symptom is most frequently observed in individuals diagnosed with COVID-19?",
    "o2": "Among people who received a positive COVID-19 test result, what is the most common symptom?",
    "o3": "What symptom most commonly appears in patients confirmed to have COVID-19?"
  },
  "best": "Among people who received a positive COVID-19 test result, what is the most common symptom?",
  "natural_language_answer": "The most commonly observed symptom in individuals who tested positive for COVID-19 is fever.",
  "sparql_query": "SELECT DISTINCT ?symptom WHERE { ?p rdf:type covid:Person . ?p covid:hasCovidTest ?test . ?test covid:testResult covid:Positive . ?p covid:hasSymptom ?symptom . ?symptom rdf:type covid:MostCommonSymptom . } LIMIT 1"
}
```

---

## REMINDER

- **Never** alter the SPARQL query.
- Preserve **full semantic alignment** between question and query.
- Produce **fluent, natural** responses.
- Do **not** expose internal system details (no KG/ontology/RDF/SPARQL in the question or answer).
