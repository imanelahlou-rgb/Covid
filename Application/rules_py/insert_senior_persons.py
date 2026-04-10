"""
insert_senior_persons.py
========================
Inserts rdf:type covid:SeniorPerson for every person:Person
whose age numerical value >= 65.

Schema followed:
    person:Person
        person:hasAge  --> covid:duration_[Name]   (OM:Duration)
            icity-household:hasValue --> covid:durationAge_[Name]   (OM:Measure)
                iso21972:hasNumericalValue --> <value>^^xsd:decimal

Called from engine.py:
    from insert_senior_persons import insert_senior_persons
    insert_senior_persons(graph)

Or used as a standalone rule file via apply_rule(graph).
"""

from rdflib import Graph, Namespace
from rdflib.namespace import RDF

# ── Namespaces ────────────────────────────────────────────────────────────────
PERSON_NS = Namespace("http://ontology.eil.utoronto.ca/icity/Person/")
COVID     = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ICITY_HH  = Namespace("http://ontology.eil.utoronto.ca/icity/Household/")
ISO       = Namespace("http://ontology.eil.utoronto.ca/ISO21972/iso21972#")

SENIOR_THRESHOLD = 65


def insert_senior_persons(graph: Graph) -> dict:
    """
    Detect all person:Person individuals whose age >= 65
    and assert rdf:type covid:SeniorPerson.
    Returns statistics dict.
    """
    stats = {"scanned": 0, "inserted": 0, "already_existing": 0}

    for person in graph.subjects(RDF.type, PERSON_NS.Person):
        stats["scanned"] += 1

        # person:hasAge --> duration node
        age_node = graph.value(person, PERSON_NS.hasAge)
        if age_node is None:
            continue

        # duration --> measure node
        measure_node = graph.value(age_node, ICITY_HH.hasValue)
        if measure_node is None:
            continue

        # measure --> numerical value
        raw_val = graph.value(measure_node, ISO.hasNumericalValue)
        if raw_val is None:
            continue

        try:
            age_val = float(str(raw_val))
        except (ValueError, TypeError):
            continue

        if age_val >= SENIOR_THRESHOLD:
            if (person, RDF.type, COVID.SeniorPerson) in graph:
                stats["already_existing"] += 1
            else:
                graph.add((person, RDF.type, COVID.SeniorPerson))
                stats["inserted"] += 1

    print(
        f"[SeniorPerson Insert]\n"
        f"Scanned:          {stats['scanned']}\n"
        f"Inserted:         {stats['inserted']}\n"
        f"Already existing: {stats['already_existing']}"
    )
    return stats


def apply_rule(graph: Graph):
    """Entry point for engine.py rule pipeline."""
    insert_senior_persons(graph)
