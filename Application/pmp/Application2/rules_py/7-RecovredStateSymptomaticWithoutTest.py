from rdflib import Namespace, RDF, Literal, XSD, URIRef
from datetime import datetime, timedelta

COVID  = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ACT    = Namespace("http://ontology.eil.utoronto.ca/icity/Activity/")
TIME   = Namespace("http://www.w3.org/2006/time#")
CODO   = Namespace("https://w3id.org/codo#")
CHANGE = Namespace("http://ontology.eil.utoronto.ca/icity/Change/")

def apply_rule(g):
    # =========================
    #  A) ASYMPTOMATIC (inchangé)
    # =========================
    q_inf_asym = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?person ?state
    WHERE {
        ?person covid:hasState ?state .
        ?state  rdf:type        covid:InfectedStateAsymptomatic .
    }
    """
    for person, infected_state in g.query(q_inf_asym):
        q_last_test = f"""
        PREFIX covid:    <http://ontology.eil.utoronto.ca/icity/COVID#>
        PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
        PREFIX time:     <http://www.w3.org/2006/time#>
        SELECT (MAX(?d) AS ?lastDate)
        WHERE {{
            <{person}> covid:hasCovidTest ?t .
            ?t activity:beginOf ?ti .
            ?ti time:inXSDDate ?d .
        }}
        """
        rows = list(g.query(q_last_test))
        if not rows or rows[0].lastDate is None:
            continue

        try:
            last_date = datetime.fromisoformat(str(rows[0].lastDate))
        except Exception:
            continue

        recovered_date = last_date + timedelta(days=14)
        if datetime.now() < recovered_date:
            continue

        # Absence de symptômes chez l'asymptomatique (comme ta version)
        q_sym = f"""
        PREFIX codo: <https://w3id.org/codo#>
        ASK {{ <{person}> codo:hasSymptom ?s . }}
        """
        if g.query(q_sym).askAnswer:
            continue

        # Update de l'état
        g.remove((infected_state, RDF.type, COVID.InfectedStateAsymptomatic))
        g.add((infected_state, RDF.type, COVID.RecoveredStateAsymptomaticWithoutTest))

        # Instant (YYYY-MM-DD)
        date_only  = recovered_date.strftime("%Y-%m-%d")
        ts_numeric = recovered_date.strftime("%Y%m%d")
        instant = URIRef(f"{COVID}Instant_{ts_numeric}")
        g.add((instant, RDF.type, TIME.Instant))
        g.add((instant, TIME.inXSDDate, Literal(date_only, datatype=XSD.date)))

        # Manifestation
        person_id = str(person).split("Person_")[-1]
        man = URIRef(f"{COVID}Manifestation_{person_id}_RecoveredStateAsymptomaticWithoutTest_{ts_numeric}")
        g.add((man, RDF.type, COVID.PersonHealthStateCovid))
        g.add((man, CHANGE.manifestationOf, person))
        g.add((man, COVID.hasState, infected_state))
        g.add((man, CHANGE.existsAt, instant))

    # =========================
    #  B) SYMPTOMATIC (nouveau)
    # =========================
    q_inf_sym = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?person ?state
    WHERE {
        ?person covid:hasState ?state .
        ?state  rdf:type        covid:InfectedStateSymptomatic .
    }
    """
    for person, infected_state in g.query(q_inf_sym):
        # Dernier test (mêmes propriétés que ta règle qui marche)
        q_last_test = f"""
        PREFIX covid:    <http://ontology.eil.utoronto.ca/icity/COVID#>
        PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
        PREFIX time:     <http://www.w3.org/2006/time#>
        SELECT (MAX(?d) AS ?lastDate)
        WHERE {{
            <{person}> covid:hasCovidTest ?t .
            ?t activity:beginOf ?ti .
            ?ti time:inXSDDate ?d .
        }}
        """
        rows = list(g.query(q_last_test))
        if not rows or rows[0].lastDate is None:
            continue

        try:
            last_date = datetime.fromisoformat(str(rows[0].lastDate))
        except Exception:
            continue

        recovered_date = last_date + timedelta(days=14)
        if datetime.now() < recovered_date:
            continue

        # Condition spécifique SYMPTOMATIC :
        # 1) isFreeSymptom == true
        q_free = f"""
        PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
        SELECT ?v WHERE {{ <{person}> covid:isFreeSymptom ?v }}
        """
        is_free = False
        for r in g.query(q_free):
            v = str(r.v).strip().lower()
            if v in ("true", "1"):
                is_free = True
                break
        if not is_free:
            continue

        # 2) On supprime les symptômes restants (cohérent avec recovered)
        q_sym_all = f"""
        PREFIX codo: <https://w3id.org/codo#>
        SELECT ?s WHERE {{ <{person}> codo:hasSymptom ?s . }}
        """
        for r in g.query(q_sym_all):
            g.remove((person, CODO.hasSymptom, r.s))

        # Update de l'état
        g.remove((infected_state, RDF.type, COVID.InfectedStateSymptomatic))
        g.add((infected_state, RDF.type, COVID.RecoveredStateSymptomaticWithoutTest))

        # Instant (date test + 14 jours) — même style que ta règle
        date_only  = recovered_date.strftime("%Y-%m-%d")
        ts_numeric = recovered_date.strftime("%Y%m%d")
        instant = URIRef(f"{COVID}Instant_{ts_numeric}")
        g.add((instant, RDF.type, TIME.Instant))
        g.add((instant, TIME.inXSDDate, Literal(date_only, datatype=XSD.date)))

        # Manifestation (même patron d'IRI)
        person_id = str(person).split("Person_")[-1]
        man = URIRef(f"{COVID}Manifestation_{person_id}_RecoveredStateSymptomaticWithoutTest_{ts_numeric}")
        g.add((man, RDF.type, COVID.PersonHealthStateCovid))
        g.add((man, CHANGE.manifestationOf, person))
        g.add((man, COVID.hasState, infected_state))
        g.add((man, CHANGE.existsAt, instant))

    return g
