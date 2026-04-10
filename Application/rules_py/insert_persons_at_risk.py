"""
insert_persons_at_risk.py
=========================
Inserts rdf:type covid:PersonAtRisk for every person:Person
who has at least one contact with an infected person.

Schema followed in the ontology:
    person:Person
        covid:hasContact --> covid:ContactPerson_[A]_to_[B]_[date]
            covid:hasContactWith --> person:Person  (the contacted person = ?p2)

    person:Person (?p2)
        covid:hasState --> covid:HealthState_[Name]
            rdf:type --> covid:InfectedState
                      OR covid:InfectedStateSymptomatic
                      OR covid:InfectedStateAsymptomatic

Definition (from ontology):
    PersonAtRisk ≡ Person AND hasState some ContactWithPositiveCase
    → implemented as: p1 hasContact contactNode,
                       contactNode hasContactWith p2,
                       p2 hasState someState,
                       someState rdf:type InfectedState (or subclass)

Called from engine.py:
    from insert_persons_at_risk import insert_persons_at_risk
    insert_persons_at_risk(graph)

Or used as a standalone rule file via apply_rule(graph).
"""

from rdflib import Graph, Namespace
from rdflib.namespace import RDF

# ── Namespaces ────────────────────────────────────────────────────────────────
PERSON_NS = Namespace("http://ontology.eil.utoronto.ca/icity/Person/")
COVID     = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")

# Infected state classes (all count as "infected")
INFECTED_CLASSES = {
    COVID.InfectedState,
    COVID.InfectedStateSymptomatic,
    COVID.InfectedStateAsymptomatic,
}


def _is_infected(graph: Graph, person) -> bool:
    """
    Return True if person has a health state typed as any InfectedState class.
    Pattern:
        person covid:hasState ?stateNode
        ?stateNode rdf:type covid:InfectedState (or subclass)
    """
    for _, _, state_node in graph.triples((person, COVID.hasState, None)):
        for rdf_type in graph.objects(state_node, RDF.type):
            if rdf_type in INFECTED_CLASSES:
                return True
    return False


def insert_persons_at_risk(graph: Graph) -> dict:
    """
    Detect all person:Person individuals who have at least one contact
    with an infected person, and assert rdf:type covid:PersonAtRisk.
    Returns statistics dict.
    """
    stats = {"scanned": 0, "inserted": 0, "already_existing": 0}

    for p1 in graph.subjects(RDF.type, PERSON_NS.Person):
        stats["scanned"] += 1

        at_risk = False

        # p1 --covid:hasContact--> contact_node --covid:hasContactWith--> p2
        for _, _, contact_node in graph.triples((p1, COVID.hasContact, None)):
            for _, _, p2 in graph.triples((contact_node, COVID.hasContactWith, None)):
                if _is_infected(graph, p2):
                    at_risk = True
                    break
            if at_risk:
                break

        if at_risk:
            if (p1, RDF.type, COVID.PersonAtRisk) in graph:
                stats["already_existing"] += 1
            else:
                graph.add((p1, RDF.type, COVID.PersonAtRisk))
                stats["inserted"] += 1

    print(
        f"[PersonAtRisk Insert]\n"
        f"Scanned:          {stats['scanned']}\n"
        f"Inserted:         {stats['inserted']}\n"
        f"Already existing: {stats['already_existing']}"
    )
    return stats


def apply_rule(graph: Graph):
    """Entry point for engine.py rule pipeline."""
    insert_persons_at_risk(graph)
