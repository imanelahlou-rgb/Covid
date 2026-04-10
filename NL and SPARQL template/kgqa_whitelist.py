"""
Strict whitelist for KGQA generator: only allowed classes and properties may appear
in SPARQL and NL. CamelCase splitting for surface forms.
"""

from __future__ import annotations

import re
from typing import Any

# -----------------------------------------------------------------------------
# ALLOWED CLASSES (local names only; match URI by suffix #LocalName or /LocalName)
# -----------------------------------------------------------------------------
ALLOWED_CLASS_LOCALNAMES = frozenset({
    "Person", "PersonPD", "Sex", "Household", "Address", "ContactPerson", "FirstContactPerson",
    "LastContactPerson", "ContactWithPositiveCase", "CovidTest", "OutcomeTest",
    "Vaccination", "VaccineShot", "COVID19-Vaccine", "Symptom", "HealthStateCovid",
    "InfectedState", "InfectedStateAsymptomatic", "InfectedStateSymptomatic",
    "NonInfectedState", "RecoveredState", "RecoveredStateAsymptomatic",
    "RecoveredStateAsymptomaticWithTest", "RecoveredStateAsymptomaticWithoutTest",
    "RecoveredStateSymptomatic", "RecoveredStateSymptomaticWithTest",
    "RecoveredStateSymptomaticWithoutTest", "SymptomaticState", "CovidDeath",
    "ResistantPerson", "SeniorPerson", "SuperSpreader", "VaccinatedPerson",
    "VaccinatedSuperSpreader", "BreakThroughInfectionPerson", "PersonAtRisk",
    # OM duration + time instant + measure (covidapplication.ttl)
    "Duration",   # OM:Duration (e.g. durationImane)
    "Measure",    # OM:Measure (e.g. durationAge_Imane)
    "Instant",    # time:Instant (e.g. birthDate nodes, time instants)
})

# MUST NEVER appear (meta / abstract)
EXCLUDED_CLASS_LOCALNAMES = frozenset({
    "State", "NonTerminalState", "TerminalState", "ConjunctiveState", "DisjunctiveState",
    "Activity", "NamedIndividual", "Class", "Thing", "Individual",
})

# -----------------------------------------------------------------------------
# ALLOWED PROPERTIES (local names)
# -----------------------------------------------------------------------------
ALLOWED_PROPERTY_LOCALNAMES = frozenset({
    "hasAge", "hasContact", "hasCovidTest", "hasState", "hasSex", "hasSymptom", "isFreeSymptom",
    "isMemberOfHousehold", "hasAddress", "manifestationOf", "hasBeenVaccinated",
    "isVaccinatedWith", "vaccinationStatus", "beginOf", "hasOutcomeTest",
    "hasCountry", "hasCity", "hasPostalCode", "hasStreet", "hasUnitNumber", "hasBuilding",
    # Time/quantity (covidapplication.ttl: schema1:birthDate, time:inXSDDate, icity-household:hasValue, iso21972:hasNumericalValue)
    "birthDate",           # schema1:birthDate (Person/PersonPD -> time:Instant)
    "inXSDDate",           # time:inXSDDate (Instant -> xsd:date literal)
    "hasValue",            # icity-household:hasValue (OM:Duration -> OM:Measure); iso21972:hasValue if used
    "hasNumericalValue",   # iso21972:hasNumericalValue (OM:Measure -> number)
})

# -----------------------------------------------------------------------------
# LABELS for NL surface forms (local name -> label)
# Override CamelCase split when present. Used for class/property in questions.
# -----------------------------------------------------------------------------
CLASS_LABELS = {
    "Person": "person",
    "PersonPD": "person PD",
    "Sex": "sex",
    "Household": "household",
    "Address": "address",
    "ContactPerson": "contact person",
    "FirstContactPerson": "first contact person",
    "LastContactPerson": "last contact person",
    "ContactWithPositiveCase": "contact with positive case",
    "CovidTest": "COVID-19 test",
    "OutcomeTest": "test outcome",
    "Vaccination": "vaccination",
    "VaccineShot": "vaccine shot",
    "COVID19-Vaccine": "COVID-19 vaccine",
    "Symptom": "symptom",
    "HealthStateCovid": "COVID health state",
    "InfectedState": "infected state",
    "InfectedStateAsymptomatic": "asymptomatic infected state",
    "InfectedStateSymptomatic": "symptomatic infected state",
    "NonInfectedState": "non-infected state",
    "RecoveredState": "recovered state",
    "RecoveredStateAsymptomatic": "asymptomatic recovered state",
    "RecoveredStateAsymptomaticWithTest": "asymptomatic recovered state with test",
    "RecoveredStateAsymptomaticWithoutTest": "asymptomatic recovered state without test",
    "RecoveredStateSymptomatic": "symptomatic recovered state",
    "RecoveredStateSymptomaticWithTest": "symptomatic recovered state with test",
    "RecoveredStateSymptomaticWithoutTest": "symptomatic recovered state without test",
    "SymptomaticState": "symptomatic state",
    "CovidDeath": "COVID death",
    "ResistantPerson": "resistant person",
    "SeniorPerson": "senior person",
    "SuperSpreader": "super spreader",
    "VaccinatedPerson": "vaccinated person",
    "VaccinatedSuperSpreader": "vaccinated super spreader",
    "BreakThroughInfectionPerson": "breakthrough infection person",
    "PersonAtRisk": "person at risk",
    "Duration": "duration",
    "Measure": "measure",
    "Instant": "time instant",
}

PROPERTY_LABELS = {
    "hasAge": "age",
    "hasContact": "contact",
    "hasCovidTest": "COVID-19 test",
    "hasState": "state",
    "hasSex": "sex",
    "hasSymptom": "symptom",
    "isFreeSymptom": "free of symptom",
    "isMemberOfHousehold": "household membership",
    "hasAddress": "address",
    "manifestationOf": "manifestation of",
    "hasBeenVaccinated": "vaccination",
    "isVaccinatedWith": "vaccinated with",
    "vaccinationStatus": "vaccination status",
    "beginOf": "begin of",
    "hasOutcomeTest": "test outcome",
    "hasCountry": "country",
    "hasCity": "city",
    "hasPostalCode": "postal code",
    "hasStreet": "street",
    "hasUnitNumber": "unit number",
    "hasBuilding": "building",
    "birthDate": "birth date",
    "inXSDDate": "date",
    "hasValue": "value",
    "hasNumericalValue": "numerical value",
}

# Optional: labels for individuals used as values (e.g. person:male, person:female)
INDIVIDUAL_LABELS = {
    "male": "male",
    "female": "female",
}

# -----------------------------------------------------------------------------
# URI -> local name
# -----------------------------------------------------------------------------
def uri_local_name(uri: str) -> str:
    """Last segment after # or /."""
    if not uri:
        return ""
    if "#" in uri:
        return uri[uri.rindex("#") + 1 :]
    if "/" in uri:
        return uri[uri.rindex("/") + 1 :]
    return uri


def is_allowed_class(uri: str) -> bool:
    local = uri_local_name(uri)
    if local in EXCLUDED_CLASS_LOCALNAMES:
        return False
    return local in ALLOWED_CLASS_LOCALNAMES


def is_allowed_property(uri: str) -> bool:
    return uri_local_name(uri) in ALLOWED_PROPERTY_LOCALNAMES


def is_excluded_class(uri: str) -> bool:
    return uri_local_name(uri) in EXCLUDED_CLASS_LOCALNAMES


# -----------------------------------------------------------------------------
# CamelCase / word splitting for NL surface forms
# -----------------------------------------------------------------------------
def _split_camel(s: str) -> str:
    """Split CamelCase and underscores; collapse spaces. E.g. InfectedState -> Infected State."""
    if not s:
        return ""
    s = s.replace("_", " ")
    out: list[str] = []
    for i, c in enumerate(s):
        if c == " ":
            out.append(" ")
            continue
        if i > 0 and c.isupper() and s[i - 1].isalpha() and not s[i - 1].isupper():
            out.append(" ")
        out.append(c)
    return re.sub(r"\s+", " ", "".join(out).strip())


def camelcase_surface(uri: str) -> str:
    """
    Surface form for NL: use local name with CamelCase split and underscores as spaces.
    InfectedState -> "Infected State", hasState -> "has State", CovidTestImane -> "Covid Test Imane".
    """
    local = uri_local_name(uri)
    return _split_camel(local).strip() or local


def get_surface_for_uri(uri: str, kind: str) -> str:
    """
    Surface form for NL: use CLASS_LABELS / PROPERTY_LABELS / INDIVIDUAL_LABELS when defined,
    otherwise fall back to camelcase_surface(uri).
    kind is "class", "property", or "entity" (entity: only INDIVIDUAL_LABELS for known individuals).
    """
    local = uri_local_name(uri)
    if kind == "class" and local in CLASS_LABELS:
        return CLASS_LABELS[local]
    if kind == "property" and local in PROPERTY_LABELS:
        return PROPERTY_LABELS[local]
    if kind == "entity" and local in INDIVIDUAL_LABELS:
        return INDIVIDUAL_LABELS[local]
    return camelcase_surface(uri)
