from rdflib import Namespace, RDF
from datetime import datetime
from collections import defaultdict

# Namespaces
COVID = Namespace("http://ontology.eil.utoronto.ca/icity/COVID#")
ACT = Namespace("http://ontology.eil.utoronto.ca/icity/Activity/")
TIME = Namespace("http://www.w3.org/2006/time#")
CODO = Namespace("https://w3id.org/codo#")

# SuperSpreader: at least 5 people in different households who subsequently developed Covid within 14 days of contact
MIN_TRANSMISSIONS = 5
MAX_DAYS_CONTACT_TO_TEST = 14


def apply_rule(g):
    # Find all (hub p1, contacted p2, contact date, p2's positive test date) with different households
    query = """
    PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
    PREFIX time: <http://www.w3.org/2006/time#>
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX icity-household: <http://ontology.eil.utoronto.ca/icity/Household/>

    SELECT ?p1 ?p2 ?dContact ?dInf
    WHERE {
      ?p1 covid:hasContact ?c .
      ?c covid:hasContactWith ?p2 .
      ?c activity:beginOf ?tContact .
      ?tContact time:inXSDDate ?dContact .

      ?p2 covid:hasState ?s2 ;
          covid:hasCovidTest ?test .
      ?s2 a covid:InfectedState .
      ?test activity:beginOf ?tInf .
      ?tInf time:inXSDDate ?dInf .

      ?p1 icity-household:isMemberOfHousehold ?h1 .
      ?p2 icity-household:isMemberOfHousehold ?h2 .
      FILTER (?h1 != ?h2)
      FILTER (?dInf >= ?dContact)
    }
    """

    results = g.query(query)
    # p1 -> set of p2 such that (contact, test) within 14 days
    transmissions_per_person = defaultdict(set)

    for row in results:
        try:
            d_contact = datetime.fromisoformat(str(row.dContact).strip())
            d_inf = datetime.fromisoformat(str(row.dInf).strip())
        except Exception:
            continue
        diff_days = (d_inf - d_contact).days
        if diff_days < 0 or diff_days > MAX_DAYS_CONTACT_TO_TEST:
            continue
        transmissions_per_person[row.p1].add(row.p2)

    superSpreaderClass = COVID.SuperSpreader
    for p1, contacted_set in transmissions_per_person.items():
        if len(contacted_set) >= MIN_TRANSMISSIONS:
            g.add((p1, RDF.type, superSpreaderClass))
