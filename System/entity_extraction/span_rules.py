"""
Rule layer for ontology-guided span extraction.

Rules are derived from the validated ontology/PDF analysis:
- concept groups
- dependency expansion
- filtering priorities
"""

from __future__ import annotations

from dataclasses import dataclass

from entity_extraction.utils import normalize_text


@dataclass(frozen=True, slots=True)
class RuleConcept:
    normalized: str
    canonical_text: str
    concept_group: str
    concept_type: str = "concept"
    source: str = "rule"


# Concept lexicon grouped by ontology domain family.
CONCEPT_GROUPS: dict[str, list[str]] = {
    "person": [
        "person",
        "person health state covid",
        "household",
        "address",
        "senior person",
        "women",
        "men",
        "seniors",
    ],
    "infection_testing": [
        "health state",
        "infected state",
        "non infected state",
        "recovered state",
        "symptomatic",
        "asymptomatic",
        "covid test",
        "test result",
        "positive",
        "negative",
        "symptom",
        "contact with positive case",
        "date of recovery",
    ],
    "vaccination": [
        "vaccinated",
        "unvaccinated",
        "vaccination",
        "vaccine",
        "vaccine shot",
        "dose",
        "first dose",
        "second dose",
        "third dose",
        "booster dose",
        "astrazeneca",
        "covaxin",
    ],
    "risk": [
        "person at risk",
        "risk of infection",
        "super spreader",
        "resistant person covid",
        "contact person",
        "transmits covid to",
    ],
    "death": [
        "covid death",
        "died from covid",
        "breakthrough infection",
        "breakthrough infection person",
    ],
}

# Normalize common lexical variants to canonical ontology-style forms.
SYNONYM_TO_CANONICAL: dict[str, str] = {
    "health status": "health state",
    "condition": "health state",
    "tested positive": "positive",
    "positive test": "positive",
    "tested negative": "negative",
    "negative test": "negative",
    "vaccine doses": "dose",
    "booster shot": "booster dose",
    "super-spreader": "super spreader",
    "superspreader": "super spreader",
    "at risk": "person at risk",
    "risk at infection": "risk of infection",
}

# Dependency expansion:
# if key appears, include related concepts to help downstream linking/retrieval.
DEPENDENCY_EXPANSION: dict[str, list[str]] = {
    "infected state": ["covid test", "positive", "health state"],
    "recovered state": ["covid test", "negative", "14 days"],
    "symptomatic": ["symptom"],
    "vaccinated": ["vaccination", "vaccine", "dose"],
    "vaccination": ["vaccine", "dose"],
    "super spreader": ["contact with positive case", "at least 5", "14 days"],
    "resistant person covid": ["contact with positive case", "at least 10", "5 days"],
    "person at risk": ["contact with positive case"],
    "breakthrough infection": ["vaccination", "infected state", "covid death", "14 days"],
    "covid death": ["infected state"],
}

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "and",
    "or",
    "as",
}

LOW_INFORMATION_SINGLE_TOKENS = {
    "is",
    "are",
    "was",
    "were",
    "do",
    "did",
    "does",
    "what",
    "which",
    "who",
    "when",
    "where",
    "how",
}


def build_rule_concepts() -> dict[str, RuleConcept]:
    """Build normalized rule concept map."""
    out: dict[str, RuleConcept] = {}
    for group, phrases in CONCEPT_GROUPS.items():
        for phrase in phrases:
            norm = normalize_text(phrase)
            if not norm:
                continue
            out.setdefault(
                norm,
                RuleConcept(
                    normalized=norm,
                    canonical_text=phrase,
                    concept_group=group,
                ),
            )
    # Add synonym entries pointing to canonical forms.
    for synonym, canonical in SYNONYM_TO_CANONICAL.items():
        synonym_norm = normalize_text(synonym)
        canonical_norm = normalize_text(canonical)
        if canonical_norm in out:
            out[synonym_norm] = RuleConcept(
                normalized=synonym_norm,
                canonical_text=out[canonical_norm].canonical_text,
                concept_group=out[canonical_norm].concept_group,
            )
    return out
