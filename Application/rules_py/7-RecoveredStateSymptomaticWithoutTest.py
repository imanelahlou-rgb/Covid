from rdflib import Namespace, RDF, Literal, XSD, URIRef
from datetime import datetime, timedelta

COVID  = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ACT    = Namespace("http://ontology.eil.utoronto.ca/icity/Activity/")
TIME   = Namespace("http://www.w3.org/2006/time#")
CODO   = Namespace("https://w3id.org/codo#")
CHANGE = Namespace("http://ontology.eil.utoronto.ca/icity/Change/")

# Si tu veux effacer les symptômes restants au passage en Recovered (cas symptomatic)
DELETE_SYMPTOMS_ON_RECOVERY = True

def apply_rule(g):
    # =========================
    #  Helpers
    # =========================
    def last_test_date(person):
        q = f"""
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
        rows = list(g.query(q))
        if not rows or rows[0].lastDate is None:
            return None
        try:
            return datetime.fromisoformat(str(rows[0].lastDate))
        except Exception:
            return None

    def ensure_instant(ts_numeric, date_only):
        inst = URIRef(f"{COVID}Instant_{ts_numeric}")
        if (inst, None, None) not in g:
            g.add((inst, RDF.type, TIME.Instant))
            g.add((inst, TIME.inXSDDate, Literal(date_only, datatype=XSD.date)))
        return inst

    def create_recovered_snapshot(person, recovered_cls_iri, recovered_date, label_suffix):
        """Crée new_state + manifestation + instant, et attache la personne au new_state."""
        date_only  = recovered_date.strftime("%Y-%m-%d")
        ts_numeric = recovered_date.strftime("%Y%m%d")
        person_id  = str(person).split("Person_")[-1]

        instant = ensure_instant(ts_numeric, date_only)

        new_state = URIRef(f"{COVID}State_{person_id}_{label_suffix}_{ts_numeric}")
        if (new_state, None, None) not in g:
            g.add((new_state, RDF.type, URIRef(recovered_cls_iri)))

        # état courant supplémentaire (on garde les anciens liens pour l'historique)
        g.add((person, COVID.hasState, new_state))

        man = URIRef(f"{COVID}Manifestation_{person_id}_{label_suffix}_{ts_numeric}")
        if (man, None, None) not in g:
            g.add((man, RDF.type, COVID.PersonHealthStateCovid))
            # Si tu utilises PersonPD à la place de Person ici, remplace 'person' par la ressource PD.
            g.add((man, CHANGE.manifestationOf, person))
            g.add((man, COVID.hasState, new_state))
            g.add((man, CHANGE.existsAt, instant))

        return new_state, man, instant

    now = datetime.now()

    # =========================
    #  A) ASYMPTOMATIC
    # =========================
    q_inf_asym = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?person ?state
    WHERE {
        ?person covid:hasState ?state .
        ?state  rdf:type       covid:InfectedStateAsymptomatic .
    }
    """
    for person, infected_state in g.query(q_inf_asym):
        lt = last_test_date(person)
        if lt is None:
            continue
        recovered_date = lt + timedelta(days=14)
        if now < recovered_date:
            continue

        # Absence de symptômes
        q_sym = f"ASK {{ <{person}> <https://w3id.org/codo#hasSymptom> ?s }}"
        if g.query(q_sym).askAnswer:
            continue

        # >>> NOUVEL état + NOUVELLE manifestation (pas de retype de infected_state)
        create_recovered_snapshot(
            person,
            str(COVID.RecoveredStateAsymptomaticWithoutTest),
            recovered_date,
            "RecoveredStateAsymptomaticWithoutTest"
        )

        # Option si tu veux un seul hasState courant (décommente la ligne suivante) :
        # g.remove((person, COVID.hasState, infected_state))

    # =========================
    #  B) SYMPTOMATIC
    # =========================
    q_inf_sym = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?person ?state
    WHERE {
        ?person covid:hasState ?state .
        ?state  rdf:type       covid:InfectedStateSymptomatic .
    }
    """
    for person, infected_state in g.query(q_inf_sym):
        lt = last_test_date(person)
        if lt is None:
            continue
        recovered_date = lt + timedelta(days=14)
        if now < recovered_date:
            continue

        # isFreeSymptom == true
        q_free = f"SELECT ?v WHERE {{ <{person}> <{COVID}isFreeSymptom> ?v }}"
        is_free = False
        for r in g.query(q_free):
            if str(r.v).strip().lower() in ("true", "1"):
                is_free = True
                break
        if not is_free:
            continue

        # Option : supprimer tous les symptômes résiduels
        if DELETE_SYMPTOMS_ON_RECOVERY:
            q_all = f"SELECT ?s WHERE {{ <{person}> <https://w3id.org/codo#hasSymptom> ?s }}"
            for r in g.query(q_all):
                g.remove((person, CODO.hasSymptom, r.s))

        # >>> NOUVEL état + NOUVELLE manifestation (pas de retype de infected_state)
        create_recovered_snapshot(
            person,
            str(COVID.RecoveredStateSymptomaticWithoutTest),
            recovered_date,
            "RecoveredStateSymptomaticWithoutTest"
        )

        # Option si tu veux un seul hasState courant :
        # g.remove((person, COVID.hasState, infected_state))

    return g
