# sparql/queries.py

# ---------------------------------------------------------------------
# Prefixes — cleaned, corrected, consistent with Fuseki
# ---------------------------------------------------------------------

PREFIXES = """
PREFIX rdf:      <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX owl:      <http://www.w3.org/2002/07/owl#>
PREFIX rdfs:     <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd:      <http://www.w3.org/2001/XMLSchema#>

PREFIX change:   <http://ontology.eil.utoronto.ca/icity/Change/>
PREFIX person:   <http://ontology.eil.utoronto.ca/icity/Person/>
PREFIX household:<http://ontology.eil.utoronto.ca/icity/Household/>
PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
PREFIX time:     <http://www.w3.org/2006/time#>

PREFIX icontact-owl: <http://ontology.eil.utoronto.ca/icontact.owl#>
PREFIX iso21972:     <http://ontology.eil.utoronto.ca/ISO21972/iso21972#>
PREFIX codo:         <https://w3id.org/codo#>

# COVID prefix corrected
PREFIX covid:   <http://ontology.eil.utoronto.ca/icity/COVID#>
"""

# ---------------------------------------------------------------------
# CQs dictionary mapping → each key is a natural language question
# ---------------------------------------------------------------------

CQS = {

    # -------------------------------------------------------------
    "What is the history of a Person's COVID Health States? (via PersonID)": 
    PREFIXES + """
    SELECT ?stateLabel ?time
    WHERE {

        # Find PersonPD from PersonID
        ?personPD person:hasPersonID ?personID .

        # Manifestation history
        ?m rdf:type covid:PersonHealthStateCovid ;
           change:manifestationOf ?personPD ;
           covid:hasState ?state ;
           change:existsAt ?time .

        FILTER(STR(?personID) = "%%PERSONID%%")

        BIND( STRAFTER(STR(?state), "#") AS ?stateLabel )
    }
    ORDER BY ?time
    """,

    # -------------------------------------------------------------
    "Is the person symptomatic or not? (count symptoms)":
    PREFIXES + """
    SELECT ?person (COUNT(?symptom) AS ?nbSymptoms)
           (IF(COUNT(?symptom) >= 3, "symptomatic", "not symptomatic") AS ?status)
    WHERE {
        ?person codo:hasSymptom ?symptom .
    }
    GROUP BY ?person
    """,

    # -------------------------------------------------------------
    "Is the person infected or not? (using test outcome)":
    PREFIXES + """
    SELECT ?person
           (IF(?outcome = "Positive", "Infected", "Not infected") AS ?status)
    WHERE {
        ?person covid:hasState ?state .
        ?state covid:hasOutcomeTest ?outcome .
    }
    """,

    # -------------------------------------------------------------
    "Get the dates of COVID tests of a Person":
    PREFIXES + """
    SELECT ?person ?date
    WHERE {
        ?person covid:hasCovidTest ?test .
        ?test activity:beginOf ?timeInstant .
        ?timeInstant time:inXSDDate ?date .
    }
    ORDER BY ?date
    """,

    # -------------------------------------------------------------
    "Get Person's Address (Household & Contact Ontology)":
    PREFIXES + """
    SELECT ?Person ?PersonID ?Address ?Country ?City
           (STR(?Street) AS ?StreetClean)
           (STR(?Building) AS ?BuildingClean)
           (STR(?UnitNumber) AS ?UnitNumberClean)
    WHERE {

      ?Person change:manifestationOf ?PersonPD .
      ?PersonPD person:hasPersonID ?PersonID .

      ?Person household:isMemberOfHousehold ?Household .

      ?Household icontact-owl:hasAddress ?Address .

      ?Address icontact-owl:hasCountry ?Country ;
               icontact-owl:hasCity ?City ;
               icontact-owl:hasStreet ?Street ;
               icontact-owl:hasBuilding ?Building ;
               icontact-owl:hasUnitNumber ?UnitNumber .
    }
    """,

    # -------------------------------------------------------------
    "Get Sex and Age of a Person (via PersonID)":
    PREFIXES + """
    SELECT ?Person ?PersonID (STR(?Age) AS ?AgeClean)
    WHERE {

      ?Person change:manifestationOf ?PersonPD ;
             person:hasAge ?Ageperson .

      ?PersonPD person:hasPersonID ?PersonID .

      ?Ageperson household:hasValue ?AgeValue .
      ?AgeValue iso21972:hasNumericalValue ?Age .
    }
    """,

    # -------------------------------------------------------------
    "List all current SuperSpreaders":
    PREFIXES + """
    SELECT ?p
    WHERE {
        ?p rdf:type covid:SuperSpreader .
    }
    """
}
