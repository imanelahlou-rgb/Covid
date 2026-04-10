from rdflib import Namespace, RDF, Literal, XSD, URIRef
from datetime import datetime, timedelta

COVID  = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ACT    = Namespace("http://ontology.eil.utoronto.ca/icity/Activity/")
TIME   = Namespace("http://www.w3.org/2006/time#")
CODO   = Namespace("https://w3id.org/codo#")
CHANGE = Namespace("http://ontology.eil.utoronto.ca/icity/Change/")

def apply_rule(g):
    """
    Immute: ne JAMAIS retyper l'état infecté existant.
    -> Crée un NOUVEL état RecoveredStateAsymptomaticWithoutTest
       et une NOUVELLE manifestation qui pointe vers ce nouvel état,
       datée (dernier test + 14 jours), seulement si :
         - dernière date de test existe
         - 14 jours écoulés
         - aucun symptôme
    """

    q_inf = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX rdf:   <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?person ?state
    WHERE {
      ?person covid:hasState ?state .
      ?state  rdf:type       covid:InfectedStateAsymptomatic .
    }
    """

    for person, infected_state in g.query(q_inf):

        # --- Dernière date de test (time:inXSDDate) ---
        q_last_test = f"""
        PREFIX covid:   <http://ontology.eil.utoronto.ca/icity/COVID#>
        PREFIX activity:<http://ontology.eil.utoronto.ca/icity/Activity/>
        PREFIX time:    <http://www.w3.org/2006/time#>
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

        # --- Absence de symptômes ---
        q_sym = f"ASK {{ <{person}> <https://w3id.org/codo#hasSymptom> ?s }}"
        if g.query(q_sym).askAnswer:
            continue

        # ============================
        # Création snapshot "Recovered"
        # ============================

        # IDs stables
        date_only  = recovered_date.strftime("%Y-%m-%d")
        ts_numeric = recovered_date.strftime("%Y%m%d")
        person_id  = str(person).split("Person_")[-1]

        instant = URIRef(f"{COVID}Instant_{ts_numeric}")
        new_state = URIRef(f"{COVID}State_{person_id}_RecoveredStateAsymptomaticWithoutTest_{ts_numeric}")
        man = URIRef(f"{COVID}Manifestation_{person_id}_RecoveredStateAsymptomaticWithoutTest_{ts_numeric}")

        # Instant (idempotent)
        if (instant, None, None) not in g:
            g.add((instant, RDF.type, TIME.Instant))
            g.add((instant, TIME.inXSDDate, Literal(date_only, datatype=XSD.date)))

        # NOUVEL état (ne pas retyper l'ancien !)
        if (new_state, None, None) not in g:
            g.add((new_state, RDF.type, COVID.RecoveredStateAsymptomaticWithoutTest))

        # Lier la personne à ce NOUVEL état (on garde l'historique)
        g.add((person, COVID.hasState, new_state))

        # Nouvelle manifestation cohérente avec le NOUVEL état
        if (man, None, None) not in g:
            g.add((man, RDF.type, COVID.PersonHealthStateCovid))
            # Si tu utilises PersonPD : remplace 'person' par la ressource PersonPD correspondante
            g.add((man, CHANGE.manifestationOf, person))
            g.add((man, COVID.hasState, new_state))
            g.add((man, CHANGE.existsAt, instant))

    return g
