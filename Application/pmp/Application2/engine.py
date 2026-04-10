import os
from rdflib import Graph

RULES_PY_DIR = "rules_py"
RULES_SPARQL_DIR = "rules_sparql"
ONTOLOGY_FILE = "ontology/covid.ttl"
OUTPUT_FILE = "ontology/covid_inferred.ttl"


def run_rules_py(g: Graph):
    # Ordre strict des règles PYTHON — SuperSpreader en dernier
    ordered_py = [
        "6-RecoveredStateAsymptomaticWithoutTest.py",
        "7-RecoveredStateSymptomaticWithoutTest.py",
        "14-SuperSpreader.py"   # <--- en dernier
    ]

    for file in ordered_py:
        print(f"Running Python rule: {file}")
        module = __import__(f"{RULES_PY_DIR}.{file[:-3]}", fromlist=["apply_rule"])
        if hasattr(module, "apply_rule"):
            module.apply_rule(g)


def run_rules_sparql(g: Graph):
    # Ordre strict des règles SPARQL
    ordered_rules = [
        "01-NonInfectedState.sparql",
        "02-InfectedStateAsymptomatic.sparql",
        "03-InfectedStateSymptomatic.sparql",
        "04-RecoveredStateSymptomaticWithTest.sparql",
        "05-RecoveredStateAsymptomaticWithTest.sparql",
        # règles postérieures
        "07-Insert.sparql",
        "08-Insert.sparql",
        "09-Insert.sparql",
        "10-Insert.sparql",
        "11-Insert.sparql",
        "12-Insert.sparql",
        "13-Insert.sparql"
    ]

    for file in ordered_rules:
        print(f"Running SPARQL rule: {file}")
        path = f"{RULES_SPARQL_DIR}/{file}"
        query = open(path, "r", encoding="utf8").read()
        g.update(query)


def run_all():
    print("Loading ontology...")
    g = Graph()
    g.parse(ONTOLOGY_FILE, format="turtle")

    print("Running Python rules...")
    run_rules_py(g)

    print("Running SPARQL rules...")
    run_rules_sparql(g)

    print("Saving final ontology...")
    g.serialize(OUTPUT_FILE, format="turtle")
    print("✔ Ontology updated:", OUTPUT_FILE)


if __name__ == "__main__":
    run_all()
