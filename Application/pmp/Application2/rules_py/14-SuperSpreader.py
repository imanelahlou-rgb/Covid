from rdflib import Namespace, RDF
from datetime import datetime

# Définition des namespaces
COVID = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ACT = Namespace("http://ontology.eil.utoronto.ca/icity/Activity/")
TIME = Namespace("http://www.w3.org/2006/time#")
CODO = Namespace("https://w3id.org/codo#")

def apply_rule(g):

    # Requête SPARQL super spreader
    query = """
    PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
    PREFIX time: <http://www.w3.org/2006/time#>
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX codo: <https://w3id.org/codo#>

    SELECT ?p1 ?dInf ?dContact (COUNT(DISTINCT ?p2) AS ?nbTransmissions)
    WHERE {

      ?p1 covid:hasContact ?c .
      ?c covid:hasContactWith ?p2 .
      ?c activity:beginOf ?tContact .

      ?p2 covid:hasState ?s2 ;
          covid:hasCovidTest ?test .

      ?s2 a covid:InfectedState .
      ?test activity:beginOf ?tInf .

      ?tContact time:inXSDDate ?dContact .
      ?tInf     time:inXSDDate ?dInf .

      ?p1 covid:isMemberOfHousehold ?h1 .
      ?p2 covid:isMemberOfHousehold ?h2 .
      FILTER (?h1 != ?h2)
    }
    GROUP BY ?p1 ?dInf ?dContact
    HAVING (COUNT(DISTINCT ?p2) >= 5)
    """

    results = g.query(query)

    superSpreaderClass = COVID.SuperSpreader

    # Pour chaque résultat trouvé
    for row in results:
        p1 = row.p1
        dateinf_str = str(row.dInf)
        datecontact_str = str(row.dContact)

        # Convertir en datetime
        try:
            test_date = datetime.fromisoformat(dateinf_str)
            contact_date = datetime.fromisoformat(datecontact_str)
        except:
            continue  # si les dates ne sont pas valides, on ignore

        # Vérifier différence <= 14 jours
        diff_days = (test_date - contact_date).days

        if diff_days <= 14:
            g.add((p1, RDF.type, superSpreaderClass))
