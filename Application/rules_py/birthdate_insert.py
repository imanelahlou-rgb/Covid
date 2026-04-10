"""
age_inference.py
================
Infers age for every person:Person individual in the COVID ontology
and writes the result following the exact schema observed:

    person:Person
        person:hasAge  covid:duration_[LocalName]        (OM:Duration)

    covid:duration_[LocalName]
        icity-household:hasValue  covid:durationAge_[LocalName]   (OM:Measure)

    covid:durationAge_[LocalName]
        iso21972:hasNumericalValue  <age_in_years>^^xsd:decimal

The birth date is read from:
    person:Person / PersonPD
        schema1:birthDate  covid:birthDate_[LocalName]   (time:Instant)
            time:inXSDDate / time:inXSDDateTimeStamp  "YYYY-MM-DD"^^xsd:date

Age is calculated as: floor((reference_date - birth_date).days / 365.25)
Reference date defaults to today but can be passed as argument.

Usage
-----
    python birthdate_insert.py                          # updates covidapplication.ttl in-place
    python birthdate_insert.py input.ttl output.ttl    # custom paths
    python birthdate_insert.py input.ttl output.ttl --ref-date 2025-06-01
"""

import re
import sys
import math
from datetime import date, datetime
from pathlib import Path

from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import RDF, XSD, OWL

# ── Namespaces ────────────────────────────────────────────────────────────────
SCHEMA   = Namespace("http://schema.org/")
PERSON   = Namespace("http://ontology.eil.utoronto.ca/icity/Person/")
COVID    = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
TIME     = Namespace("http://www.w3.org/2006/time#")
OM       = Namespace("http://ontology.eil.utoronto.ca/icity/OM/")
ISO      = Namespace("http://ontology.eil.utoronto.ca/ISO21972/iso21972#")
ISO_ALT  = Namespace("http://ontology.eil.utoronto.ca/icity/ISO21972/iso21972#")
ICITY_HH = Namespace("http://ontology.eil.utoronto.ca/icity/Household/")

# Both predicates used for the date literal across individuals
DATE_PREDICATES = [TIME.inXSDDate, TIME.inXSDDateTimeStamp]


# ── Helpers ───────────────────────────────────────────────────────────────────

def local_name(uri: URIRef) -> str:
    """Return the local part of a URI (after # or last /)."""
    s = str(uri)
    return s.split("#")[-1] if "#" in s else s.rsplit("/", 1)[-1]


def parse_xsd_date(literal_str: str):
    """Parse 'YYYY-MM-DD' or 'YYYY-MM-DDT…' into a date object."""
    try:
        return datetime.fromisoformat(str(literal_str).strip()[:10]).date()
    except Exception:
        return None


def compute_age(birth: date, ref: date) -> int:
    """Exact age in full years (floor of fractional years)."""
    return math.floor((ref - birth).days / 365.25)


def get_birth_date(graph: Graph, person_uri: URIRef):
    """
    Follow  person_uri --schema1:birthDate--> birthDate_node
                       --time:inXSDDate / inXSDDateTimeStamp--> literal
    and return a date object, or None if not found.
    """
    bd_node = graph.value(person_uri, SCHEMA.birthDate)
    if bd_node is None:
        return None
    for pred in DATE_PREDICATES:
        lit = graph.value(bd_node, pred)
        if lit is not None:
            return parse_xsd_date(str(lit))
    return None


# ── Main inference ─────────────────────────────────────────────────────────────

def infer_ages(graph: Graph, ref_date: date) -> dict:
    """
    For each person:Person individual that has a schema1:birthDate:
    - Compute age
    - Create or update  duration_[LocalName]  and  durationAge_[LocalName]  nodes
    - Link them with  person:hasAge  /  icity-household:hasValue  /  iso21972:hasNumericalValue

    Returns stats dict.
    """
    stats = {
        "scanned": 0,
        "inferred": 0,
        "updated": 0,
        "no_birthdate": 0,
        "bad_date": 0,
    }

    for person_uri in graph.subjects(RDF.type, PERSON.Person):
        stats["scanned"] += 1
        lname = local_name(person_uri)

        # ── 1. Get birth date ──────────────────────────────────────────────
        birth = get_birth_date(graph, person_uri)
        if birth is None:
            stats["no_birthdate"] += 1
            continue
        if birth > ref_date:
            stats["bad_date"] += 1
            continue

        age = compute_age(birth, ref_date)

        # ── 2. Build node URIs ─────────────────────────────────────────────
        duration_uri     = COVID[f"duration_{lname}"]
        duration_age_uri = COVID[f"durationAge_{lname}"]

        # ── 3. Ensure Duration node exists ────────────────────────────────
        existing_age_link = graph.value(person_uri, PERSON.hasAge)
        is_new = existing_age_link is None

        graph.add((person_uri,   PERSON.hasAge,     duration_uri))
        graph.add((duration_uri, RDF.type,           OM.Duration))
        graph.add((duration_uri, RDF.type,           OWL.NamedIndividual))
        graph.add((duration_uri, ICITY_HH.hasValue,  duration_age_uri))

        # ── 4. Ensure Measure node; update numerical value ─────────────────
        graph.add((duration_age_uri, RDF.type, OM.Measure))
        graph.add((duration_age_uri, RDF.type, OWL.NamedIndividual))

        # Remove old value if present (update mode)
        old_val = graph.value(duration_age_uri, ISO.hasNumericalValue)
        if old_val is not None and float(old_val) != float(age):
            graph.remove((duration_age_uri, ISO.hasNumericalValue, old_val))
            stats["updated"] += 1

        # Also remove duplicate from alternate namespace (ns1 fix)
        old_val_alt = graph.value(duration_age_uri, ISO_ALT.hasNumericalValue)
        if old_val_alt is not None:
            graph.remove((duration_age_uri, ISO_ALT.hasNumericalValue, old_val_alt))

        graph.set((duration_age_uri, ISO.hasNumericalValue,
                   Literal(float(age), datatype=XSD.decimal)))

        if is_new:
            stats["inferred"] += 1

    return stats


# ── apply_rule: entry point for engine.py pipeline ────────────────────────────

def apply_rule(graph: Graph):
    """Called by engine.py via apply_python_rule()."""
    from datetime import date as _date
    stats = infer_ages(graph, _date.today())
    print(
        f"[Age Inference]\n"
        f"Scanned:      {stats['scanned']}\n"
        f"Inserted:     {stats['inferred']}\n"
        f"Updated:      {stats['updated']}\n"
        f"No birthdate: {stats['no_birthdate']}"
    )


# ── Standalone CLI entry point ─────────────────────────────────────────────────

def main():
    args = sys.argv[1:]
    ref_date = date.today()

    if "--ref-date" in args:
        idx = args.index("--ref-date")
        ref_date = date.fromisoformat(args[idx + 1])
        args = [a for i, a in enumerate(args) if i not in (idx, idx + 1)]

    default_ttl = Path(__file__).parent / "covidapplication.ttl"
    input_path  = Path(args[0]) if len(args) >= 1 else default_ttl
    output_path = Path(args[1]) if len(args) >= 2 else input_path

    print(f"Loading  : {input_path}")
    g = Graph()
    g.parse(str(input_path), format="turtle")

    # Bind namespaces for clean serialization
    g.bind("person",          PERSON)
    g.bind("covid",           COVID)
    g.bind("schema1",         SCHEMA)
    g.bind("time",            TIME)
    g.bind("OM",              OM)
    g.bind("iso21972",        ISO,      override=True)
    g.bind("icity-household", ICITY_HH)

    print(f"Ref date : {ref_date}")
    stats = infer_ages(g, ref_date)

    print(f"\n[Age Inference Results]")
    print(f"  Persons scanned   : {stats['scanned']}")
    print(f"  Ages inferred     : {stats['inferred']}")
    print(f"  Ages updated      : {stats['updated']}")
    print(f"  No birth date     : {stats['no_birthdate']}")
    print(f"  Bad date (future) : {stats['bad_date']}")

    print(f"\nSaving   : {output_path}")
    g.serialize(destination=str(output_path), format="turtle")
    print("Done.")


if __name__ == "__main__":
    main()
