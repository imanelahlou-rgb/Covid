from rdflib import Namespace, RDF, Literal, XSD, URIRef
from datetime import datetime, timedelta

COVID = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ACT = Namespace("http://ontology.eil.utoronto.ca/icity/Activity/")
TIME = Namespace("http://www.w3.org/2006/time#")
CODO = Namespace("https://w3id.org/codo#")
CHANGE = Namespace("http://ontology.eil.utoronto.ca/icity/Change/")

def apply_rule(g):

    # 1) Récupérer toutes les personnes ayant un état asymptomatique
    q_inf = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

    SELECT ?person ?state
    WHERE {
        ?person covid:hasState ?state .
        ?state rdf:type covid:InfectedStateAsymptomatic .
    }
    """

    for person, infected_state in g.query(q_inf):

        # 2) Vérifier le dernier test
        q_last_test = f"""
        PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
        PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
        PREFIX time: <http://www.w3.org/2006/time#>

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
        except:
            continue

        # 3) Vérifier les 14 jours écoulés
        recovered_date = last_date + timedelta(days=14)
        if datetime.now() < recovered_date:
            continue

        # 4) Vérifier absence de symptômes
        q_sym = f"""
        PREFIX codo: <https://w3id.org/codo#>
        ASK {{ <{person}> codo:hasSymptom ?s . }}
        """
        if g.query(q_sym).askAnswer:
            continue

        # ----------------------------------------------------
        # 5) UPDATE + Manifestation datée = dernier test + 14j
        # ----------------------------------------------------

        # Supprimer l'ancien type
        g.remove((infected_state, RDF.type, COVID.InfectedStateAsymptomatic))
        # Ajouter le nouveau type
        g.add((infected_state, RDF.type, COVID.RecoveredStateAsymptomaticWithoutTest))

        # ---- Instant = recovered_date ----
        date_only = recovered_date.strftime("%Y-%m-%d")
        ts_numeric = recovered_date.strftime("%Y%m%d")

        instant = URIRef(f"{COVID}Instant_{ts_numeric}")
        g.add((instant, RDF.type, TIME.Instant))
        g.add((instant, TIME.inXSDDate, Literal(date_only, datatype=XSD.date)))

        # ---- Manifestation ----
        person_id = str(person).split("Person_")[-1]
        man = URIRef(
            f"{COVID}Manifestation_{person_id}_RecoveredStateAsymptomaticWithoutTest_{ts_numeric}"
        )

        g.add((man, RDF.type, COVID.PersonHealthStateCovid))
        g.add((man, CHANGE.manifestationOf, person))
        g.add((man, COVID.hasState, infected_state))
        g.add((man, CHANGE.existsAt, instant))

    return g
