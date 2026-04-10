import streamlit as st
import pandas as pd
from rdflib import ConjunctiveGraph as Graph, Namespace, Literal, URIRef
from rdflib.namespace import XSD
from datetime import date
from typing import Optional
import os, re

# Namespaces for age/birthDate lookups (match ontology).
SCHEMA = Namespace("http://schema.org/")
PERSON_NS = Namespace("http://ontology.eil.utoronto.ca/icity/Person/")

# ----------------------------------------------------------
# PATHS
# ----------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ONTOLOGY_FILE    = os.path.join(BASE_DIR, "ontology", "covidapplication.ttl")
INFERRED_FILE    = os.path.join(BASE_DIR, "ontology", "covid_inferred.ttl")
RULES_SPARQL_DIR = os.path.join(BASE_DIR, "rules_sparql")
RULES_PY_DIR     = os.path.join(BASE_DIR, "rules_py")

# ----------------------------------------------------------
# LOAD GRAPH
# ----------------------------------------------------------
def load_graph():
    g = Graph()
    g.parse(ONTOLOGY_FILE, format="turtle")
    return g

# ----------------------------------------------------------
# RUN ONE SPARQL FILE (ORDERED)
# ----------------------------------------------------------
def run_sparql_file(g, log, filename: str):
    rule_path = os.path.join(RULES_SPARQL_DIR, filename)
    try:
        with open(rule_path, "r", encoding="utf-8") as f:
            query = f.read()
        g.update(query)
        log.append(f"✔ SPARQL executed: {filename}")
    except Exception as e:
        log.append(f"❌ SPARQL ERROR in {filename}: {e}")

# ----------------------------------------------------------
# RUN ONE PYTHON RULE FILE (ORDERED)
# ----------------------------------------------------------
def run_python_file(g, log, filename: str):
    path = os.path.join(RULES_PY_DIR, filename)
    namespace = {}
    try:
        exec(open(path, "r", encoding="utf-8").read(), namespace)
        if "apply_rule" in namespace:
            namespace["apply_rule"](g)
            log.append(f"✔ Python rule executed: {filename}")
        else:
            log.append(f"⚠ No apply_rule() in {filename}")
    except Exception as e:
        log.append(f"❌ Python error in {filename}: {e}")

# ----------------------------------------------------------
# COMPETENCY QUESTIONS
# ----------------------------------------------------------
CQS = {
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
      FILTER(!CONTAINS(STR(?person), "PersonPD"))
    }
    GROUP BY ?person
  }

  ?m a covid:PersonHealthStateCovid ;
     change:manifestationOf ?person ;
     covid:hasState ?state ;
     change:existsAt ?ti .
  { ?ti time:inXSDDate ?Date } UNION { ?ti time:inXSDDateTime ?Date }

  ?state rdf:type ?tgt .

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
    "2. Full Health State History (Manifestations + Dates)": """
PREFIX covid:  <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX change: <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX time:   <http://www.w3.org/2006/time#>
PREFIX rdf:    <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT
  (REPLACE(STR(?FinalPerson), "^.*[#/]", "") AS ?Person)
  ?State
  ?Date
  (REPLACE(STR(?m), "^.*[#/]", "") AS ?Manifestation)
WHERE {

  ?m rdf:type covid:PersonHealthStateCovid ;
     covid:hasState ?state ;
     change:manifestationOf ?who ;
     change:existsAt ?instant .

  OPTIONAL {
    ?p2 change:manifestationOf ?who .
    FILTER(CONTAINS(STR(?p2), "Person_"))
  }

  BIND(COALESCE(?p2, ?who) AS ?FinalPerson)

  OPTIONAL { ?instant time:inXSDDate ?Date }

  BIND( REPLACE(STR(?m), "^.*Manifestation_[^_]+_", "") AS ?raw )
  BIND( REPLACE(?raw, "_[0-9]+$", "") AS ?State )
}
ORDER BY ?Person ?Date
""",
    "3. What is the Address of a Tracking Person?": """
PREFIX change:   <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX person:   <http://ontology.eil.utoronto.ca/icity/Person/>
PREFIX icity-household:<http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX icontact-owl: <http://ontology.eil.utoronto.ca/icontact.owl#>

SELECT
   (REPLACE(STR(?Person), "^.*[#/]", "") AS ?Person)
   (REPLACE(STR(?PersonID), "^.*[#/]", "") AS ?PersonID)
   (REPLACE(STR(?Country), "^.*[#/]", "") AS ?Country)
   (REPLACE(STR(?City), "^.*[#/]", "") AS ?City)
   (STR(?Street) AS ?Street)
   (STR(?Building) AS ?Building)
   (STR(?UnitNumber) AS ?UnitNumber)
WHERE {

  ?Person change:manifestationOf ?PersonPD .
  ?PersonPD person:hasPersonID ?PersonID .
  ?Person icity-household:isMemberOfHousehold ?Household .
  ?Household icontact-owl:hasAddress ?Address .
  ?Address icontact-owl:hasCountry ?Country ;
           icontact-owl:hasCity ?City ;
           icontact-owl:hasStreet ?Street ;
           icontact-owl:hasBuilding ?Building ;
           icontact-owl:hasUnitNumber ?UnitNumber .
}
ORDER BY ?Person
""",
    "4. What is the Age of a Tracking Person?": """
PREFIX change:        <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX person:        <http://ontology.eil.utoronto.ca/icity/Person/>
PREFIX schema:        <http://schema.org/>
PREFIX time:          <http://www.w3.org/2006/time#>
PREFIX icity-household: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX iso21972:      <http://ontology.eil.utoronto.ca/ISO21972/iso21972#>

SELECT
  (REPLACE(STR(?Person), "^.*[#/]", "") AS ?Person)
  (REPLACE(STR(?PersonID), "^.*[#/]", "") AS ?PersonID)
  (COALESCE(STR(?BirthDate), STR(?BirthDateTS), "") AS ?Birth_Date)
  (STR(?AgeValue) AS ?Age)
WHERE {
  ?Person change:manifestationOf ?PersonPD .
  ?PersonPD person:hasPersonID ?PersonID .

  ?Person person:hasAge ?AgeNode .
  ?AgeNode icity-household:hasValue ?AgeValueNode .
  ?AgeValueNode iso21972:hasNumericalValue ?AgeValue .

  OPTIONAL {
    ?Person schema:birthDate ?birthNode .
    ?birthNode time:inXSDDate ?BirthDate .
  }
  OPTIONAL {
    ?Person schema:birthDate ?birthNode2 .
    ?birthNode2 time:inXSDDateTimeStamp ?BirthDateTS .
  }
}
ORDER BY ?Person
""",
    "5. What is the Vaccination Status of a Tracking Person?": """
PREFIX covid:  <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX codo:   <https://w3id.org/codo#>
PREFIX time:   <http://www.w3.org/2006/time#>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>

SELECT
  (REPLACE(STR(?Person), "^.*[#/]", "") AS ?Person)
  (REPLACE(STR(?Vaccination), "^.*[#/]", "") AS ?VaccinationEvent)
  (REPLACE(STR(?Vaccine), "^.*[#/]", "") AS ?VaccineType)
  (REPLACE(STR(?Status), "^.*[#/]", "") AS ?DoseStatus)
  ?Date
WHERE {
  ?Person covid:hasBeenVaccinated ?Vaccination .
  ?Person codo:isVaccinatedWith ?Vaccine .
  ?Person codo:vaccinationStatus ?Status .
  ?Vaccination activity:beginOf ?t .
  ?t time:inXSDDate ?Date .
}
ORDER BY ?Person ?Date
""",
    "6. Who Are the SuperSpreaders?": """
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT
  (REPLACE(STR(?Person), "^.*[#/]", "") AS ?SuperSpreader)
WHERE {
  ?Person rdf:type covid:SuperSpreader .
}
ORDER BY ?SuperSpreader
""",
    "7. Who are the breakthrough infection persons?": """
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs:  <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT
  (COALESCE(STR(?label), REPLACE(STR(?person), "^.*[#/]", "")) AS ?Person)
WHERE {
  ?person rdf:type covid:BreakThroughInfectionPerson .
  OPTIONAL { ?person rdfs:label ?label . }
}
ORDER BY ?Person
""",
    "8. Who are the persons at risk?": """
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs:  <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT
  (COALESCE(STR(?label), REPLACE(STR(?person), "^.*[#/]", "")) AS ?Person)
WHERE {
  ?person rdf:type covid:PersonAtRisk .
  OPTIONAL { ?person rdfs:label ?label . }
}
ORDER BY ?Person
""",
    "9. Who are the resistant persons?": """
PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs:  <http://www.w3.org/2000/01/rdf-schema#>

SELECT DISTINCT
  (COALESCE(STR(?label), REPLACE(STR(?person), "^.*[#/]", "")) AS ?Person)
WHERE {
  ?person rdf:type covid:ResistantPerson .
  OPTIONAL { ?person rdfs:label ?label . }
}
ORDER BY ?Person
""",
    "10. What are the sex for the tracker person?": """
PREFIX change: <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX person: <http://ontology.eil.utoronto.ca/icity/Person/>

SELECT
  (REPLACE(STR(?Person), "^.*[#/]", "") AS ?Person)
  ?sex
WHERE {
  ?Person change:manifestationOf ?PersonPD .
  ?Person person:hasSex ?sex .
}
ORDER BY ?Person
""",
    "11. Who are the Senior Persons (age >= 65)?": """
PREFIX covid:         <http://ontology.eil.utoronto.ca/icity/COVID#>
PREFIX person:        <http://ontology.eil.utoronto.ca/icity/Person/>
PREFIX change:        <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX schema:        <http://schema.org/>
PREFIX time:          <http://www.w3.org/2006/time#>
PREFIX icity-household: <http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX iso21972:      <http://ontology.eil.utoronto.ca/ISO21972/iso21972#>
PREFIX rdf:           <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT
  (REPLACE(STR(?Person), "^.*[#/]", "") AS ?Person)
  (REPLACE(STR(?PersonID), "^.*[#/]", "") AS ?PersonID)
  (COALESCE(STR(?BirthDate), STR(?BirthDateTS), "") AS ?Birth_Date)
  (STR(?AgeValue) AS ?Age)
WHERE {
  ?Person rdf:type covid:SeniorPerson .
  ?Person change:manifestationOf ?PersonPD .
  ?PersonPD person:hasPersonID ?PersonID .

  ?Person person:hasAge ?AgeNode .
  ?AgeNode icity-household:hasValue ?AgeValueNode .
  ?AgeValueNode iso21972:hasNumericalValue ?AgeValue .

  OPTIONAL {
    ?Person schema:birthDate ?birthNode .
    ?birthNode time:inXSDDate ?BirthDate .
  }
  OPTIONAL {
    ?Person schema:birthDate ?birthNode2 .
    ?birthNode2 time:inXSDDateTimeStamp ?BirthDateTS .
  }
}
ORDER BY DESC(?AgeValue)
"""
}

# ----------------------------------------------------------
# HELPERS UI
# ----------------------------------------------------------
def results_to_df(results) -> pd.DataFrame:
    cols = [str(v) for v in results.vars] or [f"col{i}" for i in range(len(results.bindings[0]))]
    rows = [[(c.toPython() if hasattr(c, "toPython") else str(c)) for c in row] for row in results]
    df = pd.DataFrame(rows, columns=cols)
    rename = {c: c.replace("_", " ").title() for c in cols}
    df = df.rename(columns=rename)
    return df

def pretty_state(s: str) -> str:
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)
    s = s.replace("With Test", "(With Test)").replace("Without Test", "(Without Test)")
    return s.strip()

def strip_uri_to_label(value) -> str:
    """If value looks like a URI, return the fragment after # or the last /; else return as-is."""
    if value is None or (not isinstance(value, str) and not hasattr(value, "__str__")):
        return value
    s = str(value).strip()
    if "#" in s:
        return s.split("#")[-1]
    if "/" in s:
        return s.split("/")[-1]
    return s


def get_birthdate_from_graph(g: Graph, person_uri) -> str:
    """
    Get birth date from KG: person -schema:birthDate-> birthNode -time:inXSDDate-> xsd:date literal.
    Returns "YYYY-MM-DD" or "" if missing.
    """
    if person_uri is None:
        return ""
    try:
        node = person_uri if hasattr(person_uri, "n3") else URIRef(str(person_uri))
    except Exception:
        return ""
    # schema:birthDate from graph namespace or local
    schema_birthDate = getattr(SCHEMA, "birthDate", None)
    if schema_birthDate is None:
        schema_birthDate = SCHEMA.birthDate
    bd_node = g.value(node, schema_birthDate)
    if bd_node is None:
        return ""
    # time:inXSDDate from graph namespace_manager or bind locally if prefix missing
    time_inXSDDate = None
    if hasattr(g, "namespace_manager") and g.namespace_manager is not None:
        try:
            expanded = g.namespace_manager.expand_curie("time:inXSDDate")
            if expanded:
                time_inXSDDate = URIRef(expanded)
        except Exception:
            pass
    if time_inXSDDate is None:
        time_inXSDDate = URIRef("http://www.w3.org/2006/time#inXSDDate")
    birth_date_lit = g.value(bd_node, time_inXSDDate)
    if birth_date_lit is None:
        return ""
    if hasattr(birth_date_lit, "datatype") and birth_date_lit.datatype is not None and str(birth_date_lit.datatype) == str(XSD.date):
        try:
            v = birth_date_lit.toPython() if hasattr(birth_date_lit, "toPython") else getattr(birth_date_lit, "value", birth_date_lit)
            if hasattr(v, "strftime"):
                return v.strftime("%Y-%m-%d")
            s = str(v).strip()
            if len(s) >= 10 and s[4] == "-" and s[7] == "-":
                return s[:10]
        except Exception:
            pass
    return ""


def compute_age_from_birthdate(birth_date_str: str, ref_date: date) -> Optional[int]:
    """Compute full years; subtract 1 if birthday not yet occurred in ref year. Returns None if birth_date_str invalid."""
    if not birth_date_str or not re.match(r"^\d{4}-\d{2}-\d{2}$", birth_date_str.strip()):
        return None
    try:
        y, m, d = int(birth_date_str[:4]), int(birth_date_str[5:7]), int(birth_date_str[8:10])
        birth = date(y, m, d)
    except (ValueError, TypeError):
        return None
    age = ref_date.year - birth.year
    if (ref_date.month, ref_date.day) < (birth.month, birth.day):
        age -= 1
    return max(0, age)

# ----------------------------------------------------------
# STREAMLIT UI
# ----------------------------------------------------------
st.set_page_config(page_title="COVID Ontology Reasoning Tool", layout="wide")
st.title("COVID Ontology Reasoning Tool")

menu = st.sidebar.radio("Menu", ["Run Inferences", "Competency Questions", "Inspect Ontology"])

# ----------------------------------------------------------
# RUN INFERENCES
# ----------------------------------------------------------
if menu == "Run Inferences":
    if st.button("Run Now"):
        st.info("Running pipeline: Load → ABox enrichment → Inference → Age fix → SeniorPerson → Serialize…")
        try:
            from engine import run_all
            run_all()
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            import traceback
            st.code(traceback.format_exc())
            st.stop()

        st.success("Pipeline completed. Inferred graph saved.")
        st.write("Saved as:", INFERRED_FILE)

        # Reload inferred graph (no stale graph): CQs will also load from this file.
        g = Graph()
        try:
            g.parse(INFERRED_FILE, format="turtle")
        except Exception as e:
            st.warning(f"Could not reload inferred file: {e}")

        st.subheader("Derived class counts")
        try:
            count_bt = g.query("""
                PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
                PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
                SELECT (COUNT(DISTINCT ?p) AS ?c) WHERE { ?p rdf:type covid:BreakThroughInfectionPerson . }
            """)
            count_rp = g.query("""
                PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
                PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
                SELECT (COUNT(DISTINCT ?p) AS ?c) WHERE { ?p rdf:type covid:ResistantPerson . }
            """)
            row_bt = list(count_bt)
            row_rp = list(count_rp)
            n_bt = row_bt[0][0].toPython() if row_bt and hasattr(row_bt[0][0], "toPython") else (row_bt[0][0] if row_bt else 0)
            n_rp = row_rp[0][0].toPython() if row_rp and hasattr(row_rp[0][0], "toPython") else (row_rp[0][0] if row_rp else 0)
            if not isinstance(n_bt, (int, float)):
                n_bt = int(n_bt) if n_bt is not None else 0
            if not isinstance(n_rp, (int, float)):
                n_rp = int(n_rp) if n_rp is not None else 0
            cols = st.columns(2)
            cols[0].metric("BreakThroughInfectionPerson", n_bt)
            cols[1].metric("ResistantPersonCovid (ResistantPerson)", n_rp)
        except Exception as e:
            st.warning(f"Could not compute counts: {e}")

        st.caption("Competency Questions load from the same inferred file; no stale graph.")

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

            if df.empty:
                st.warning("Aucun résultat.")
            else:
                if "Person" in df.columns:
                    df["Person"] = df["Person"].astype(str).str.replace("_", " ", regex=False)
                if "State" in df.columns:
                    df["State"] = df["State"].astype(str).apply(pretty_state)
                # Display sex as clean labels (male/female) without URIs
                if "Sex" in df.columns:
                    df["Sex"] = df["Sex"].astype(str).apply(
                        lambda v: strip_uri_to_label(v).lower() if v else v
                    )

                # Age-of-tracking-person CQ: use BirthDate from query, add AgeComputed and AgeMismatch (validation only; no KG write)
                if choice == "4. What is the Age of a Tracking Person?" and "Age" in df.columns:
                    ref_date = date.today()
                    st.caption(f"**Age reference date: {ref_date.isoformat()}**")
                    # BirthDate comes from SPARQL; show as-is or "N/A" if empty
                    if "Birth Date" not in df.columns:
                        df["Birth Date"] = ""
                    df["Birth Date"] = df["Birth Date"].astype(str).str.strip().replace("", "N/A")
                    df.loc[df["Birth Date"] == "nan", "Birth Date"] = "N/A"
                    df["Age Stored"] = pd.to_numeric(df["Age"], errors="coerce")
                    df["Age Computed"] = df["Birth Date"].apply(
                        lambda bd: compute_age_from_birthdate(bd, ref_date) if bd and bd != "N/A" else None
                    )
                    df["Age Mismatch"] = (
                        df["Age Stored"].notna() & df["Age Computed"].notna()
                        & (df["Age Stored"].astype(float) != df["Age Computed"].astype(float))
                    )
                    total_with_bd = (df["Birth Date"].notna() & (df["Birth Date"] != "N/A") & (df["Birth Date"] != "")).sum()
                    mismatches = df["Age Mismatch"].sum()
                    display_cols = [c for c in ["Person", "Person Id", "Birth Date", "Age Stored", "Age Computed", "Age Mismatch"] if c in df.columns]
                    df_display = df[display_cols].copy()
                    st.success("Query executed!")
                    st.dataframe(df_display, use_container_width=True, hide_index=True)
                    st.caption(f"**Mismatches: {int(mismatches)} / Total persons with birthDate: {int(total_with_bd)}**")
                else:
                    df_display = df
                    display_cols = None

                desired = [c for c in ["Person", "State", "Date", "Sex"] if c in df.columns]
                if display_cols is None:
                    df_display = df[desired + [c for c in df.columns if c not in desired]]
                    st.success("Query executed!")
                    st.dataframe(df_display, use_container_width=True, hide_index=True)
                # Age CQ: already showed success, dataframe, and mismatch caption above

                csv = df_display.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "DOWNLOAD CSV",
                    data=csv,
                    file_name=f"{choice.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )

        except Exception as e:
            st.error(f"❌ Error: {e}")
            import traceback
            st.code(traceback.format_exc())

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
