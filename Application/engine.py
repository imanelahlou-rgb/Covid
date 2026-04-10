import os
from rdflib import Graph

RULES_PY_DIR = "rules_py"
RULES_SPARQL_DIR = "rules_sparql"
# Use covidapplication.ttl for ontology + instance data; use covid.ttl if you have ontology-only.
ONTOLOGY_FILE = "ontology/covidapplication.ttl"
OUTPUT_FILE = "ontology/covid_inferred.ttl"


def apply_python_rule(g: Graph, filename: str):
    """Import and run a Python rule module exposing apply_rule(g)."""
    print(f"Running Python rule: {filename}")
    module_name = f"{RULES_PY_DIR}.{filename[:-3]}"  # remove .py
    module = __import__(module_name, fromlist=["apply_rule"])
    if not hasattr(module, "apply_rule"):
        raise AttributeError(f"{filename} does not define apply_rule(g)")
    module.apply_rule(g)


def apply_sparql_file(g: Graph, filename: str):
    """Run a SPARQL UPDATE file."""
    print(f"Running SPARQL rule: {filename}")
    path = os.path.join(RULES_SPARQL_DIR, filename)
    with open(path, "r", encoding="utf8") as f:
        query = f.read()
    g.update(query)


def run_all():
    print("Loading ontology...")
    g = Graph()
    g.parse(ONTOLOGY_FILE, format="turtle")

    # 0) Seed ABox (BreakThrough/Resistant minimal individuals)
    try:
        from abox_seed import seed_abox
        n_seed = seed_abox(g)
        print("ABox seed: added", n_seed, "triples")
    except Exception as e:
        print("ABox seed skipped:", e)

    # 1) Base SPARQL rules
    print("Running base SPARQL rules...")
    base_sparql = [
        "01-NonInfectedState.sparql",
        "02-InfectedStateAsymptomatic.sparql",
        "03-InfectedStateSymptomatic.sparql",
        "04-RecoveredStateSymptomaticWithTest.sparql",
        "05-RecoveredStateAsymptomaticWithTest.sparql",
    ]
    for r in base_sparql:
        apply_sparql_file(g, r)

    # 2) Python rules that create subclass typings (WithoutTest, etc.)
    print("Running Python rules (WithoutTest)...")
    apply_python_rule(g, "6-RecoveredStateAsymptomaticWithoutTest.py")
    apply_python_rule(g, "7-RecoveredStateSymptomaticWithoutTest.py")

    # 3) Propagate subclass types -> superclasses (must be BEFORE SuperSpreader)
    #    Run multiple passes to cover multi-level hierarchies if your 07 is 1-hop only.
    print("Running superclass propagation (07) BEFORE SuperSpreader...")
    for i in range(3):
        print(f"  Propagation pass {i+1}/3")
        apply_sparql_file(g, "07-Insert.sparql")

    # 4) SuperSpreader LAST (depends on superclasses)
    print("Running SuperSpreader LAST...")
    apply_python_rule(g, "14-SuperSpreader.py")

    # 5) BreakThroughInfectionPerson & ResistantPerson (pure Python materialization)
    apply_python_rule(g, "derive_breakthrough_resistant.py")

    # 6) BirthDate insertion (adds birthDate nodes for PersonPD from URI year)
    print("Running BirthDate insertion...")
    apply_python_rule(g, "birthdate_insert.py")

    # 7) Age inference (computes age from birthDate, inserts duration + measure nodes)
    print("Running Age inference...")
    try:
        from rules_py.age_inference import infer_ages
        from datetime import date
        stats = infer_ages(g, date.today())
        print(
            f"[Age Inference]\n"
            f"Scanned:          {stats['scanned']}\n"
            f"Inserted:         {stats['inferred']}\n"
            f"Updated:          {stats['updated']}\n"
            f"No birthdate:     {stats['no_birthdate']}"
        )
    except Exception as e:
        print(f"Age inference skipped: {e}")

    # 8) SeniorPerson insertion (age >= 65)
    print("Running SeniorPerson insertion...")
    apply_python_rule(g, "insert_senior_persons.py")

    # 9) PersonAtRisk insertion (contact with infected person)
    print("Running PersonAtRisk insertion...")
    apply_python_rule(g, "insert_persons_at_risk.py")

    # 10) Save final inferred ontology
    print("Saving final ontology...")
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    g.serialize(OUTPUT_FILE, format="turtle")
    print("Ontology updated:", OUTPUT_FILE)


if __name__ == "__main__":
    run_all()
