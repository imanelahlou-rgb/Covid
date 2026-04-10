# Instance Creation Plan (ABox only)

**Source:** TTL at `/mnt/data/covidapplication.ttl` (or project `ontology/covidapplication.ttl`).  
**Namespaces:** Read from the TTL; COVID namespace is `http://ontology.eil.utoronto.ca/icity/COVID#` (prefix `covid:`). Vaccination property in TTL is **covid:hasBeenVaccinated** (capital B).

**Existing data (from TTL):**
- **Person_Imane:** `covid:hasCovidTest covid:CovidTestImane`, `covid:hasState covid:HealthStateImane`. No `covid:hasBeenVaccinated`. CovidTestImane has `covid:hasResult covid:Positive` and `activity:beginOf covid:TimeInstantCovidTest_Imane` (2025-11-11). HealthStateImane has `time:hasTime covid:DateTimeInfectionImane`, `covid:hasOutcomeTest "Positive"`; DateTimeInfectionImane has `covid:hasBeginningInfection covid:TimeInstantCovidTest_Imane`.
- **Person_Eavan:** `covid:hasBeenVaccinated covid:Vaccination_Eavan`, `covid:hasCovidTest covid:CovidTest_Eavan`, `covid:hasState covid:HealthState_Eavan`. **No** `covid:hasContact` triples.

---

## Rule 1 — BreakThroughInfectionPerson (Person_Imane)

**Semantics:** Died from COVID and was vaccinated at least 14 days before (last) positive test. Inference uses: vaccination begin date D1, positive test begin date D2 (from test that anchors InfectedState), D2 − D1 ≥ 14, and person’s InfectedState has `covid:hasNextState` → a `covid:CovidDeath` state.

- **NEW individuals to create**
  - `covid:Vaccination_Imane` (type `covid:Vaccination`)
  - `covid:TimeInstantVaccination_Imane` (type `time:Instant`) with `time:inXSDDate` e.g. `"2025-10-25"^^xsd:date` (≥14 days before 2025-11-11)
  - `covid:State_Imane_CovidDeath` (type `covid:CovidDeath`)
- **NEW triples to add**
  - `covid:Person_Imane covid:hasBeenVaccinated covid:Vaccination_Imane`
  - `covid:Vaccination_Imane activity:beginOf covid:TimeInstantVaccination_Imane`
  - `covid:HealthStateImane covid:hasNextState covid:State_Imane_CovidDeath`
  - Type triples for the three new individuals as above (no new classes/properties).

---

## Rule 2 — ResistantPerson (Person_Eavan)

**Semantics:** At least 10 **distinct** persons who “had COVID at the time of contact” within **any** 5-day window. “Had COVID at time of contact” = that person has an InfectedState whose **infection begin date** ≤ contact date. Infection begin in TTL: state `time:hasTime` → `covid:DateTimeInfection` (or similar) → `covid:hasBeginningInfection` → `time:Instant` with `time:inXSDDate` (or `time:inXSDDateTime`).

- **NEW individuals to create**
  - **Shared infection instant:** one `time:Instant` with `time:inXSDDate "2025-11-01"^^xsd:date` (e.g. `covid:TimeInstantInfection_Early`) so infection_begin ≤ any contact date in the window.
  - **6 existing states** (Jules, Robin, Salma, Zineb, Julie, Imane) need an infection-begin chain: each state gets `time:hasTime` → a new `covid:DateTimeInfection_XXX` and that gets `covid:hasBeginningInfection` → the shared instant (or a per-state instant). So: 6× `covid:DateTimeInfection_*` individuals (or 1 shared) + 1 shared `time:Instant`.
  - **4 extra persons** (e.g. Gabrielle, Sophie, Lucas, Emma): each `person:Person` with `covid:hasState` → a new HealthState, and minimal household if needed. **4× HealthState** individuals with `covid:hasOutcomeTest "Positive"` and `time:hasTime` → `covid:DateTimeInfection_*` → `covid:hasBeginningInfection` → shared instant.
  - **10 contact events** for Eavan: each type `covid:ContactPerson`, `activity:beginOf` → a `time:Instant` with date in one 5-day window (e.g. 2025-11-10 to 2025-11-14), `covid:hasContactWith` → the contacted person (Jules, Robin, Salma, Zineb, Julie, Imane, Gabrielle, Sophie, Lucas, Emma).
  - **10 time instants** for those contact begin dates.
- **NEW triples to add**
  - `covid:Person_Eavan covid:hasContact` → each of the 10 ContactPerson individuals.
  - For each of the 6 existing states: `time:hasTime` → DateTimeInfection, and that DateTimeInfection `covid:hasBeginningInfection` → shared instant (so inference can get infection_begin via existing pattern).
  - All type and property triples for the new individuals as above; no new classes or properties.

---

## Minimal checklist (no duplicates)

1. **BreakThrough**
   - Add Vaccination_Imane, TimeInstantVaccination_Imane (date 2025-10-25), State_Imane_CovidDeath.
   - Link Person_Imane → hasBeenVaccinated → Vaccination_Imane; Vaccination_Imane → beginOf → TimeInstantVaccination_Imane; HealthStateImane → hasNextState → State_Imane_CovidDeath.
2. **Resistant**
   - Add TimeInstantInfection_Early (2025-11-01).
   - For HealthState_Jules, HealthState_Robin, HealthState_Salma, HealthState_Zineb, HealthState_Julie, HealthStateImane: add time:hasTime → DateTimeInfection_* and hasBeginningInfection → TimeInstantInfection_Early (create DateTimeInfection_* if not present).
   - Add Person_Gabrielle, Person_Sophie, Person_Lucas, Person_Emma with hasState → HealthState_Gabrielle etc.; add HealthState_Gabrielle/Sophie/Lucas/Emma with hasOutcomeTest "Positive" and time:hasTime → DateTimeInfection_* → hasBeginningInfection → TimeInstantInfection_Early.
   - Add 10 ContactPerson individuals (Eavan_Jules, Eavan_Robin, … Eavan_Emma) with activity:beginOf → instant (dates in 2025-11-10..2025-11-14) and hasContactWith → the corresponding Person.
   - Add Person_Eavan covid:hasContact → those 10 contacts.
3. **Idempotency:** Before adding any triple, check it is not already in the graph (do not duplicate).
