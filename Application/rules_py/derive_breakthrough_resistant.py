# -*- coding: utf-8 -*-
"""
Materialize derived classes BreakThroughInfectionPerson and ResistantPerson (COVID)
using pure Python + RDFLib (no SWRL engine). Adds only new rdf:type triples.
"""
from datetime import datetime
from rdflib import Graph, RDF, Literal
from rdflib.namespace import RDFS, XSD

# ---------------------------------------------------------------------------
# Namespaces (use exactly as specified; adjust URIs here if ontology differs)
# ---------------------------------------------------------------------------
COVID_NS = "http://ontology.eil.utoronto.ca/icity/COVID#"
PERSON_NS = "http://ontology.eil.utoronto.ca/icity/Person/"
ACTIVITY_NS = "http://ontology.eil.utoronto.ca/icity/Activity/"
TIME_NS = "http://www.w3.org/2006/time#"
XSD_NS = "http://www.w3.org/2001/XMLSchema#"

# Predicate URIs - prefer covid/activity namespaces; fallback by localname if needed
PRED_BEGIN_OF = ACTIVITY_NS + "beginOf"
PRED_HAS_CONTACT = COVID_NS + "hasContact"
PRED_HAS_CONTACT_WITH = COVID_NS + "hasContactWith"
PRED_HAS_STATE = COVID_NS + "hasState"
PRED_HAS_NEXT_STATE = COVID_NS + "hasNextState"
PRED_HAS_COVID_TEST = COVID_NS + "hasCovidTest"
PRED_HAS_BEEN_VACCINATED = COVID_NS + "hasBeenVaccinated"
PRED_HAS_BEGINNING_INFECTION = COVID_NS + "hasBeginningInfection"
TIME_HAS_TIME = TIME_NS + "hasTime"
TIME_IN_XSD_DATETIME = TIME_NS + "inXSDDateTime"
TIME_IN_XSD_DATE = TIME_NS + "inXSDDate"

# Class URIs
CLS_INFECTED_STATE = COVID_NS + "InfectedState"
CLS_COVID_DEATH = COVID_NS + "CovidDeath"
CLS_BREAKTHROUGH = COVID_NS + "BreakThroughInfectionPerson"
# Ontology defines ResistantPerson (not ResistantPersonCovid); use ResistantPerson
CLS_RESISTANT = COVID_NS + "ResistantPerson"

# Sliding window parameters for ResistantPerson
RESISTANT_WINDOW_DAYS = 5
RESISTANT_MIN_CONTACTS = 10


def parse_date(literal) -> datetime | None:
    """
    Robust parsing for xsd:dateTime and xsd:date. Returns datetime or None.
    """
    if literal is None:
        return None
    s = str(literal).strip()
    if not s:
        return None
    # Strip language/datatype suffix if present (e.g. "2025-11-12"^^xsd:date)
    if "^^" in s:
        s = s.split("^^")[0].strip().strip('"')
    # Try fromisoformat first (handles date and datetime)
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:26].rstrip("Z"), fmt)
        except (ValueError, TypeError):
            continue
    return None


def get_begin_date(g: Graph, event_node) -> datetime | None:
    """
    Get the begin date of an event (vaccination, covid test, contact activity)
    or of an infection period (state with time:hasTime -> hasBeginningInfection).
    - For activities: event activity:beginOf -> instant -> time:inXSDDate/inXSDDateTime.
    - For states (infection begin): state time:hasTime -> ?dt -> covid:hasBeginningInfection
      -> instant -> time:inXSDDate/inXSDDateTime (ontology pattern from TTL).
    If multiple dates exist, returns the earliest (min).
    """
    from rdflib import URIRef
    if event_node is None:
        return None
    event_str = str(event_node)
    if event_str.startswith("?"):
        return None
    dates = []
    # 1) activity:beginOf pattern (vaccination, test, contact)
    instants = list(g.objects(event_node, URIRef(PRED_BEGIN_OF)))
    if not instants:
        for p in g.predicates(subject=event_node):
            pstr = str(p)
            ln = pstr.split("#")[-1].split("/")[-1]
            if ln == "beginOf":
                instants = list(g.objects(event_node, p))
                break
    for inst in instants:
        for p in g.predicates(subject=inst):
            for o in g.objects(inst, p):
                if isinstance(o, Literal):
                    pstr = str(p)
                    if "inXSDDateTime" in pstr or "inXSDDate" in pstr:
                        dt = parse_date(o)
                        if dt is not None:
                            dates.append(dt)
    # 2) Ontology infection-begin pattern: state time:hasTime -> ?dt -> hasBeginningInfection -> instant
    if not dates:
        for dt_interval in g.objects(event_node, URIRef(TIME_HAS_TIME)):
            for inst in g.objects(dt_interval, URIRef(PRED_HAS_BEGINNING_INFECTION)):
                for p in g.predicates(subject=inst):
                    for o in g.objects(inst, p):
                        if isinstance(o, Literal):
                            pstr = str(p)
                            if "inXSDDateTime" in pstr or "inXSDDate" in pstr:
                                dt = parse_date(o)
                                if dt is not None:
                                    dates.append(dt)
    if not dates:
        return None
    return min(dates)


def is_instance_of(g: Graph, node, class_uri: str) -> bool:
    """
    Return True iff node is an instance of class_uri (including subclass closure).
    Uses SPARQL ASK: node rdf:type ?t and ?t rdfs:subClassOf* class_uri.
    """
    from rdflib import URIRef
    node_uri = node if isinstance(node, URIRef) else URIRef(str(node))
    class_ref = URIRef(class_uri)
    # Inject URIs (from our constants / graph, safe)
    node_str = str(node_uri)
    class_str = str(class_ref)
    ask = f"""
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    ASK {{
      <{node_str}> rdf:type ?t .
      ?t rdfs:subClassOf* <{class_str}> .
    }}
    """
    try:
        res = g.query(ask)
        return bool(res)
    except Exception:
        pass
    # Fallback: direct type and one-hop subclass
    for t in g.objects(node, RDF.type):
        if str(t) == class_uri:
            return True
        if (t, RDFS.subClassOf, class_ref) in g:
            return True
    return False


def infer_breakthrough_infection(g: Graph) -> int:
    """
    Materialize ?p rdf:type covid:BreakThroughInfectionPerson when:
    - ?p hasBeenVaccinated ?v (v has begin date Dt1)
    - ?p hasCovidTest ?x (x has begin date Dt2), (Dt2 - Dt1) >= 14 days
    - ?p hasState ?s, ?s instance of InfectedState
    - ?s hasNextState ?next, ?next instance of CovidDeath
    Returns number of new type triples added.
    """
    from rdflib import URIRef
    added = 0
    breakthrough_class = URIRef(CLS_BREAKTHROUGH)

    # SPARQL: collect candidates (p, v, x, s, next)
    select = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    PREFIX activity: <http://ontology.eil.utoronto.ca/icity/Activity/>
    PREFIX time: <http://www.w3.org/2006/time#>
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?p ?v ?x ?s ?next
    WHERE {
      ?p covid:hasBeenVaccinated ?v .
      ?p covid:hasCovidTest ?x .
      ?p covid:hasState ?s .
      ?s covid:hasNextState ?next .
    }
    """
    try:
        rows = list(g.query(select))
    except Exception:
        rows = []

    for row in rows:
        p, v, x, s, next_state = row.p, row.v, row.x, row.s, row.next
        if p is None:
            continue
        # Skip if already typed
        if (p, RDF.type, breakthrough_class) in g:
            continue
        Dt1 = get_begin_date(g, v)
        Dt2 = get_begin_date(g, x)
        if Dt1 is None or Dt2 is None:
            continue
        if (Dt2 - Dt1).days < 14:
            continue
        if not is_instance_of(g, s, CLS_INFECTED_STATE):
            continue
        if not is_instance_of(g, next_state, CLS_COVID_DEATH):
            continue
        g.add((p, RDF.type, breakthrough_class))
        added += 1
    return added


def _get_contacts_with_infected_dates(g: Graph, p1) -> list[tuple[datetime, object]]:
    """
    For candidate person p1, return list of (contactDate, p2) where p2 had COVID
    at the time of contact.

    Logic:
    - p1 covid:hasContact c; c covid:hasContactWith p2; c has begin date contactDate.
    - "p2 had COVID at time of contact" is verified via:
      p2 covid:hasState s2, s2 instanceOf InfectedState (subclass-aware), s2 has
      begin date infectedBegin, and infectedBegin <= contactDate.
    - If infectedBegin is missing for s2, skip that contact. If p2 has multiple
      infected states, accept if any satisfies infectedBegin <= contactDate.
    - Do NOT check p2 (Person) for InfectedState; only states s2 are checked.
    """
    from rdflib import URIRef
    results = []
    for c in g.objects(p1, URIRef(PRED_HAS_CONTACT)):
        p2 = g.value(c, URIRef(PRED_HAS_CONTACT_WITH))
        if p2 is None:
            continue
        contact_date = get_begin_date(g, c)
        if contact_date is None:
            continue
        # Verify p2 had COVID at time of contact: p2 hasState s2, s2 instanceOf
        # InfectedState, s2 has begin date <= contactDate (skip if missing).
        qualified = False
        for s2 in g.objects(p2, URIRef(PRED_HAS_STATE)):
            if not is_instance_of(g, s2, CLS_INFECTED_STATE):
                continue
            infected_begin = get_begin_date(g, s2)
            if infected_begin is None:
                continue
            if infected_begin <= contact_date:
                qualified = True
                break
        if qualified:
            results.append((contact_date, p2))
    return results


def infer_resistant_person(g: Graph) -> int:
    """
    Materialize ?p1 rdf:type covid:ResistantPerson when there exists any 5-day
    window in which p1 had contact with >= 10 DISTINCT persons who had COVID at
    the time of contact (verified via hasState -> InfectedState, infection begin
    <= contact date). Uses two-pointer sliding window. Does not duplicate type.
    Returns number of new typings added.
    """
    from datetime import timedelta
    from rdflib import URIRef
    added = 0
    resistant_class = URIRef(CLS_RESISTANT)

    q = """
    PREFIX covid: <http://ontology.eil.utoronto.ca/icity/COVID#>
    SELECT DISTINCT ?p1 WHERE { ?p1 covid:hasContact ?c . }
    """
    try:
        persons = [row.p1 for row in g.query(q) if row.p1]
    except Exception:
        persons = []

    for p1 in persons:
        if (p1, RDF.type, resistant_class) in g:
            continue
        pairs = _get_contacts_with_infected_dates(g, p1)
        if len(pairs) < RESISTANT_MIN_CONTACTS:
            continue
        pairs.sort(key=lambda x: x[0])
        n = len(pairs)
        # Two-pointer sliding window: for each left, extend right so [left, right)
        # is within 5 days; count distinct p2 in that window.
        right = 0
        for left in range(n):
            window_end = pairs[left][0] + timedelta(days=RESISTANT_WINDOW_DAYS)
            while right < n and pairs[right][0] < window_end:
                right += 1
            distinct_p2 = set(str(pairs[i][1]) for i in range(left, right))
            if len(distinct_p2) >= RESISTANT_MIN_CONTACTS:
                g.add((p1, RDF.type, resistant_class))
                added += 1
                break
    return added


def apply_all(g: Graph) -> dict:
    """
    Run both inference rules and return counts.
    Keys: "BreakThroughInfectionPerson", "ResistantPerson"
    """
    n_bt = infer_breakthrough_infection(g)
    n_rp = infer_resistant_person(g)
    return {"BreakThroughInfectionPerson": n_bt, "ResistantPerson": n_rp}


# Optional: compatibility with engine's apply_rule(g) pattern
def apply_rule(g: Graph):
    """Single entry point for engine: run both derivations."""
    counts = apply_all(g)
    for k, v in counts.items():
        print(f"  Derived {k}: {v} new type(s)")
