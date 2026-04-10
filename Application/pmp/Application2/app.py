import streamlit as st
import pandas as pd
from rdflib import ConjunctiveGraph as Graph
import os, re

# ----------------------------------------------------------
# PATHS
# ----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONTOLOGY_FILE   = os.path.join(BASE_DIR, "ontology", "covidapplication.ttl")
INFERRED_FILE   = os.path.join(BASE_DIR, "ontology", "covid_inferred.ttl")
RULES_SPARQL_DIR= os.path.join(BASE_DIR, "rules_sparql")
RULES_PY_DIR    = os.path.join(BASE_DIR, "rules_py")

# ----------------------------------------------------------
# LOAD GRAPH
# ----------------------------------------------------------
def load_graph():
    g = Graph()
    g.parse(ONTOLOGY_FILE, format="turtle")
    return g

# ----------------------------------------------------------
# SPARQL RULES
# ----------------------------------------------------------
def run_sparql_rules(g, log):
    files = sorted(os.listdir(RULES_SPARQL_DIR))
    for file in files:
        if file.endswith(".sparql"):
            rule_path = os.path.join(RULES_SPARQL_DIR, file)
            try:
                with open(rule_path, "r", encoding="utf-8") as f:
                    query = f.read()
                g.update(query)
                log.append(f"✔ SPARQL executed: {file}")
            except Exception as e:
                log.append(f"❌ SPARQL ERROR in {file}: {e}")

# ----------------------------------------------------------
# PYTHON RULES
# ----------------------------------------------------------
def run_python_rules(g, log):
    files = sorted(os.listdir(RULES_PY_DIR))
    for file in files:
        if file.endswith(".py"):
            path = os.path.join(RULES_PY_DIR, file)
            namespace = {}
            try:
                exec(open(path, "r", encoding="utf-8").read(), namespace)
                if "apply_rule" in namespace:
                    namespace["apply_rule"](g)
                    log.append(f"✔ Python rule executed: {file}")
                else:
                    log.append(f"⚠ No apply_rule() in {file}")
            except Exception as e:
                log.append(f"❌ Python error in {file}: {e}")

# ----------------------------------------------------------
# COMPETENCY QUESTIONS (sans URI + fallback label)
# ----------------------------------------------------------
CQS = {
    # 1) État courant (dernière manifestation par Person — pas PersonPD)
    "1. Current Health State": """
    PREFIX covid:  <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX change: <http://ontology.eil.utoronto.ca/icity/Change/>
    PREFIX time:   <http://www.w3.org/2006/time#>
    PREFIX rdf:    <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

    SELECT ?Person ?State ?Date
    WHERE {
      {
        SELECT ?person (MAX(?d) AS ?Date)
        WHERE {
          ?m a covid:PersonHealthStateCovid ;
             change:manifestationOf ?person ;
             change:existsAt ?ti .
          { ?ti time:inXSDDate ?d } UNION { ?ti time:inXSDDateTime ?d }
          FILTER(!CONTAINS(STR(?person), "PersonPD"))   # ⛔ masque PersonPD
        }
        GROUP BY ?person
      }

      ?m a covid:PersonHealthStateCovid ;
         change:manifestationOf ?person ;
         covid:hasState ?state ;
         change:existsAt ?ti .
      { ?ti time:inXSDDate ?Date } UNION { ?ti time:inXSDDateTime ?Date }

      ?state rdf:type ?tgt .

      # libellés propres
      BIND(
        IF(CONTAINS(STR(?person), "Person_"),
           STRAFTER(STR(?person), "Person_"),
           REPLACE(STR(?person), "^.*[#/]", "")
        ) AS ?Person
      )
      BIND(REPLACE(STR(?tgt), "^.*[#/]", "") AS ?State)

      VALUES ?tgt {
        covid:NonInfectedState
        covid:InfectedStateAsymptomatic
        covid:InfectedStateSymptomatic
        covid:RecoveredStateAsymptomaticWithTest
        covid:RecoveredStateSymptomaticWithTest
        covid:RecoveredStateAsymptomaticWithoutTest
        covid:RecoveredStateSymptomaticWithoutTest
      }
    }
    ORDER BY ?Person
    """,

    # 2) Historique complet par Manifestation (avec Date) — pas PersonPD
    "2. Full Health State History (Manifestations + Dates)": """
    PREFIX covid:  <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX change: <http://ontology.eil.utoronto.ca/icity/Change/>
    PREFIX time:   <http://www.w3.org/2006/time#>
    PREFIX rdf:    <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

    SELECT ?Manifestation ?Person ?State ?Date
    WHERE {
      ?m a covid:PersonHealthStateCovid ;
         change:manifestationOf ?person ;
         covid:hasState ?state ;
         change:existsAt ?ti .
      FILTER(!CONTAINS(STR(?person), "PersonPD"))       # ⛔ masque PersonPD

      { ?ti time:inXSDDate ?Date } UNION { ?ti time:inXSDDateTime ?Date }
      ?state rdf:type ?tgt .

      # libellés propres
      BIND(REPLACE(STR(?m), "^.*[#/]", "") AS ?Manifestation)
      BIND(
        IF(CONTAINS(STR(?person), "Person_"),
           STRAFTER(STR(?person), "Person_"),
           REPLACE(STR(?person), "^.*[#/]", "")
        ) AS ?Person
      )
      BIND(REPLACE(STR(?tgt), "^.*[#/]", "") AS ?State)

      VALUES ?tgt {
        covid:NonInfectedState
        covid:InfectedStateAsymptomatic
        covid:InfectedStateSymptomatic
        covid:RecoveredStateAsymptomaticWithTest
        covid:RecoveredStateSymptomaticWithTest
        covid:RecoveredStateAsymptomaticWithoutTest
        covid:RecoveredStateSymptomaticWithoutTest
      }
    }
    ORDER BY ?Person ?Date
    """
}


# ----------------------------------------------------------
# HELPERS UI
# ----------------------------------------------------------
def results_to_df(results) -> pd.DataFrame:
    cols = [str(v) for v in results.vars] or [f"col{i}" for i in range(len(results.bindings[0]))]
    rows = [[(c.toPython() if hasattr(c, "toPython") else str(c)) for c in row] for row in results]
    df = pd.DataFrame(rows, columns=cols)
    # En-têtes jolis
    rename = {c: c.replace("_", " ").title() for c in cols}
    df = df.rename(columns=rename)
    return df

def pretty_state(s: str) -> str:
    # "RecoveredStateSymptomaticWithoutTest" -> "Recovered State Symptomatic (Without Test)"
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)
    s = s.replace("With Test", "(With Test)").replace("Without Test", "(Without Test)")
    return s.strip()

# ----------------------------------------------------------
# STREAMLIT UI
# ----------------------------------------------------------
st.set_page_config(page_title="COVID Ontology Reasoning Tool", layout="wide")
st.title("COVID Ontology Reasoning Tool")

menu = st.sidebar.radio(
    "Menu",
    ["Run Inferences", "Competency Questions", "Inspect Ontology"]
)

# ----------------------------------------------------------
# RUN INFERENCES
# ----------------------------------------------------------
if menu == "Run Inferences":
    if st.button("Run Now"):
        log = []
        st.info("Loading ontology…")
        g = load_graph()

        st.info("Running SPARQL rules…")
        run_sparql_rules(g, log)
        g.serialize(INFERRED_FILE, format="turtle")
        log.append("✔ SPARQL output saved.")

        st.info("Reloading updated graph…")
        g = Graph()
        g.parse(INFERRED_FILE, format="turtle")

        st.info("Running Python rules…")
        run_python_rules(g, log)
        g.serialize(INFERRED_FILE, format="turtle")
        log.append("✔ Final inferred ontology saved.")

        st.success("Inference completed!")
        st.write("Saved as:", INFERRED_FILE)

        st.subheader("Execution Log")
        for line in log:
            st.write(line)

# ----------------------------------------------------------
# COMPETENCY QUESTIONS
# ----------------------------------------------------------
elif menu == "Competency Questions":
    st.subheader("Execute Competency Questions")

    g = Graph()
    try:
        g.parse(INFERRED_FILE, format="turtle")
    except Exception:
        st.error("❌ Run inferences first!")
        st.stop()

    choice = st.selectbox("Choose query:", list(CQS.keys()))
    query = CQS[choice]

    if st.button("Execute"):
        try:
            results = g.query(query)
            df = results_to_df(results)

            # Harmonisation Person/State
            if "Person" in df.columns:
                df["Person"] = df["Person"].str.replace("_", " ", regex=False)
            if "State" in df.columns:
                df["State"] = df["State"].apply(pretty_state)

            # Forcer l'ordre des colonnes
            desired = [c for c in ["Person", "State", "Date"] if c in df.columns]
            df = df[desired + [c for c in df.columns if c not in desired]]

            if df.empty:
                st.warning("Aucun résultat.")
            else:
                st.success("Query executed!")
                st.dataframe(df, use_container_width=True, hide_index=True)

                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Télécharger en CSV",
                    data=csv,
                    file_name=f"{choice.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )

        except Exception as e:
            st.error(f"❌ SPARQL ERROR: {e}")

# ----------------------------------------------------------
# INSPECT ORIGINAL ONTOLOGY
# ----------------------------------------------------------
elif menu == "Inspect Ontology":
    st.subheader("Ontology Preview")
    try:
        with open(ONTOLOGY_FILE, "r", encoding="utf-8") as f:
            st.code(f.read(), language="turtle")
    except Exception as e:
        st.error(f"❌ Cannot open ontology file: {e}")
