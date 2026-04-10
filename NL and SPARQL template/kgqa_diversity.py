"""
Diversity controls for KGQA dataset generation.
- Structural anti-duplication (signature cap)
- Intra-template diversity (anti-popularity sampling, recent reuse caps)
- Coverage buckets (balanced distribution by property path / main property)
Templates and SPARQL structure are NOT modified.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any

# -----------------------------------------------------------------------------
# Config (override in generator or via run_generator kwargs)
# -----------------------------------------------------------------------------
CAP_PER_SIGNATURE = 15  # max questions sharing same structural signature
WINDOW_SIZE_RECENT = 200
MAX_ENTITY_REUSE_RECENT = 3
MAX_PROPERTY_REUSE_RECENT = 5
MAX_ATTEMPTS_PER_QUESTION = 50
ENABLE_ANTI_POPULARITY = True

# Priority weighting for specific classes (by local name).
# Values >1.0 increase sampling probability, values <1.0 decrease it.
PRIORITY_CLASS_WEIGHTS: dict[str, float] = {
    "InfectedState": 2.0,
    "InfectedStateAsymptomatic": 2.0,
    "InfectedStateSymptomatic": 2.0,
    "SeniorPerson": 2.5,
    "PersonAtRisk": 2.5,
    "Sex": 2.0,
    "RecoveredState": 2.0,
    "RecoveredStateAsymptomaticWithTest": 2.0,
    "RecoveredStateAsymptomaticWithoutTest": 2.0,
    "RecoveredStateSymptomaticWithTest": 2.0,
    "RecoveredStateSymptomaticWithoutTest": 2.0,
}

# Coverage targets by main property (local name). "other" is fallback. Reduced to avoid over-constraining generation.
COVERAGE_TARGETS: dict[str, int] = {
    "hasCovidTest": 80,
    "hasBeenVaccinated": 80,
    "hasState": 80,
    "hasHousehold": 60,
    "hasAge": 40,
    "manifestationOf": 40,
    "other": 200,
}

REJECT_SIGNATURE_CAP = "diversity_signature_cap"
REJECT_ENTITY_REUSE = "diversity_entity_reuse"
REJECT_PROPERTY_REUSE = "diversity_property_reuse"
REJECT_BUCKET_FULL = "diversity_bucket_full"


def _local_name(uri: str) -> str:
    if not uri:
        return ""
    return uri.split("/")[-1].split("#")[-1]


def extract_property_path_from_sparql(sparql: str) -> str:
    """Ordered predicate local names from SPARQL, joined by '>' (excludes rdf:type)."""
    # Predicate position: ?var <URI> ... but not ?var a <Class>
    preds = re.findall(r"\?\w+\s+(?!a\s)<([^>]+)>", sparql)
    # Remove duplicates but preserve order
    seen = set()
    ordered = []
    for p in preds:
        if p not in seen:
            seen.add(p)
            ordered.append(_local_name(p))
    return ">".join(ordered) if ordered else "none"


def extract_main_class_from_sparql(sparql: str) -> str:
    """First class URI from ' a <...> ' pattern; return local name."""
    m = re.search(r"\s+a\s+<([^>]+)>", sparql)
    if not m:
        return ""
    return _local_name(m.group(1))


def extract_uris_from_sparql(sparql: str) -> tuple[list[str], list[str]]:
    """Return (entity_or_class_uris, predicate_uris) for usage tracking."""
    all_uris = re.findall(r"<([^>]+)>", sparql)
    classes = re.findall(r"\s+a\s+<([^>]+)>", sparql)
    # Predicates: ?var <P> ... (exclude ?var a <C>)
    preds = re.findall(r"\?\w+\s+(?!a\s)<([^>]+)>", sparql)
    pred_set = set(preds)
    # Remaining URIs are typically entities/classes used as objects
    others = [u for u in all_uris if u not in pred_set]
    entity_class_uris = list(dict.fromkeys(others))  # unique, order preserved
    return entity_class_uris, list(pred_set)


def compute_signature(rec: dict, type_name: str) -> str:
    """
    Structural signature: type|property_path|main_class.
    Used for cap_per_signature.
    """
    sparql = rec.get("sparql", "")
    path = extract_property_path_from_sparql(sparql)
    main_class = extract_main_class_from_sparql(sparql)
    templates = rec.get("templates_used", {})
    asking = templates.get("asking", "")
    locating = templates.get("locating") or []
    loc = locating[0] if locating else ""
    template_part = f"{type_name}|{asking}|{loc}"
    return f"{template_part}|{path}|{main_class}"


def get_bucket_key(rec: dict, known_buckets: dict | None = None) -> str:
    """Bucket for coverage: main property (first predicate local name) or 'other'.
    known_buckets: if provided, use it to decide if first_pred is a valid bucket; else use COVERAGE_TARGETS."""
    sparql = rec.get("sparql", "")
    path = extract_property_path_from_sparql(sparql)
    if not path:
        return "other"
    first_pred = path.split(">")[0] if path else "other"
    buckets = known_buckets if known_buckets is not None else COVERAGE_TARGETS
    return first_pred if first_pred in buckets else "other"


def extract_class_localnames_from_sparql(sparql: str) -> set[str]:
    """Set of class local names appearing in ' a <URI> ' in sparql."""
    return {_local_name(m.group(1)) for m in re.finditer(r"\s+a\s+<([^>]+)>", sparql)}


def extract_property_localnames_from_sparql(sparql: str) -> set[str]:
    """Set of predicate local names appearing in SPARQL (excluding rdf:type)."""
    preds = re.findall(r"\?\w+\s+(?!a\s)<([^>]+)>", sparql)
    return {_local_name(p) for p in preds}


class DiversityController:
    """
    Tracks usage, recent window, signature counts, and bucket counts.
    would_accept(rec, type_name) -> (bool, reason); record_accept(rec, type_name) to update.
    weighted_choice(rng, candidates, key_type) for anti-popularity sampling.
    """

    def __init__(
        self,
        *,
        cap_per_signature: int = CAP_PER_SIGNATURE,
        window_size_recent: int = WINDOW_SIZE_RECENT,
        max_entity_reuse_recent: int = MAX_ENTITY_REUSE_RECENT,
        max_property_reuse_recent: int = MAX_PROPERTY_REUSE_RECENT,
        coverage_targets: dict[str, int] | None = None,
        enable_anti_popularity: bool = ENABLE_ANTI_POPULARITY,
        required_classes: set[str] | None = None,
        required_properties: set[str] | None = None,
        class_weight_map: dict[str, float] | None = None,
    ):
        self.cap_per_signature = cap_per_signature
        self.window_size_recent = window_size_recent
        self.max_entity_reuse_recent = max_entity_reuse_recent
        self.max_property_reuse_recent = max_property_reuse_recent
        self.coverage_targets = coverage_targets or dict(COVERAGE_TARGETS)
        self.enable_anti_popularity = enable_anti_popularity
        self.required_classes = required_classes
        self.required_properties = required_properties
        self.class_weight_map = class_weight_map or dict(PRIORITY_CLASS_WEIGHTS)

        self.signature_counts: dict[str, int] = defaultdict(int)
        self.entity_usage: dict[str, int] = defaultdict(int)
        self.property_usage: dict[str, int] = defaultdict(int)
        self.class_usage: dict[str, int] = defaultdict(int)
        self.template_usage: dict[str, int] = defaultdict(int)

        self.recent_entities: deque = deque(maxlen=window_size_recent)
        self.recent_properties: deque = deque(maxlen=window_size_recent)
        self.bucket_counts: dict[str, int] = defaultdict(int)

    def compute_signature(self, rec: dict, type_name: str) -> str:
        return compute_signature(rec, type_name)

    def would_accept(
        self,
        rec: dict,
        type_name: str,
        cap_override: int | None = None,
        property_reuse_override: int | None = None,
        entity_reuse_override: int | None = None,
    ) -> tuple[bool, str | None]:
        """Return (True, None) if accepted; (False, reason) if rejected.
        cap_override: if set, use instead of cap_per_signature (e.g. higher for multi_hop).
        property_reuse_override / entity_reuse_override: if set, use instead of instance limits (e.g. for multi_hop)."""
        sig = self.compute_signature(rec, type_name)
        cap = cap_override if cap_override is not None else self.cap_per_signature
        if self.signature_counts.get(sig, 0) >= cap:
            return False, REJECT_SIGNATURE_CAP

        entity_uris, predicate_uris = extract_uris_from_sparql(rec.get("sparql", ""))
        main_class = extract_main_class_from_sparql(rec.get("sparql", ""))

        max_entity = entity_reuse_override if entity_reuse_override is not None else self.max_entity_reuse_recent
        max_prop = property_reuse_override if property_reuse_override is not None else self.max_property_reuse_recent
        for e in entity_uris:
            count_recent = sum(1 for window in self.recent_entities if e in window)
            if count_recent >= max_entity:
                return False, REJECT_ENTITY_REUSE
        for p in predicate_uris:
            count_recent = sum(1 for window in self.recent_properties if p in window)
            if count_recent >= max_prop:
                return False, REJECT_PROPERTY_REUSE

        bucket = get_bucket_key(rec, self.coverage_targets)
        cap = self.coverage_targets.get(bucket, self.coverage_targets.get("other", 999))
        if self.bucket_counts.get(bucket, 0) >= cap:
            return False, REJECT_BUCKET_FULL

        return True, None

    def record_accept(self, rec: dict, type_name: str) -> None:
        """Update all usage counts and recent windows."""
        sig = self.compute_signature(rec, type_name)
        self.signature_counts[sig] += 1

        templates = rec.get("templates_used", {})
        self.template_usage[f"{type_name}|{templates.get('asking','')}|{templates.get('locating',[''])[0] if templates.get('locating') else ''}"] += 1

        entity_uris, predicate_uris = extract_uris_from_sparql(rec.get("sparql", ""))
        main_class = extract_main_class_from_sparql(rec.get("sparql", ""))
        for e in entity_uris:
            self.entity_usage[e] += 1
        for p in predicate_uris:
            self.property_usage[p] += 1
        if main_class:
            self.class_usage[main_class] += 1

        self.recent_entities.append(entity_uris)
        self.recent_properties.append(predicate_uris)

        bucket = get_bucket_key(rec, self.coverage_targets)
        self.bucket_counts[bucket] += 1

    def weighted_choice(
        self,
        rng: Any,
        candidates: list[str],
        key_type: str,
    ) -> str | None:
        """
        Anti-popularity: pick one candidate with probability proportional to 1/(1+usage).
        key_type in ('entity', 'property', 'class').
        """
        if not candidates:
            return None
        if not self.enable_anti_popularity:
            # Even when anti-popularity is disabled, still apply class weights if provided.
            if key_type == "class" and self.class_weight_map:
                base_weights = [self.class_weight_map.get(_local_name(c), 1.0) for c in candidates]
                total = sum(base_weights)
                if total <= 0:
                    return rng.choice(candidates)
                r = rng.random() * total
                for c, w in zip(candidates, base_weights):
                    r -= w
                    if r <= 0:
                        return c
                return candidates[-1]
            return rng.choice(candidates)

        usage_map = {"entity": self.entity_usage, "property": self.property_usage, "class": self.class_usage}
        usage = usage_map.get(key_type, self.entity_usage)
        weights: list[float] = []
        for c in candidates:
            base = 1.0 / (1.0 + usage.get(c, 0))
            if key_type == "class" and self.class_weight_map:
                base *= self.class_weight_map.get(_local_name(c), 1.0)
            weights.append(base)
        total = sum(weights)
        if total <= 0:
            return rng.choice(candidates)
        r = rng.random() * total
        for c, w in zip(candidates, weights):
            r -= w
            if r <= 0:
                return c
        return candidates[-1]

    def weighted_choice_pairs(
        self,
        rng: Any,
        pairs: list[tuple[str, str]],
        key_type: str = "entity",
    ) -> tuple[str, str] | None:
        """Like weighted_choice but for list of (s, p) or (c1, c2) - score by sum of inverse usage."""
        if not pairs:
            return None
        if not self.enable_anti_popularity:
            # Still respect class weights when sampling class pairs.
            if key_type == "class" and self.class_weight_map:
                weights = []
                for a, b in pairs:
                    wa = self.class_weight_map.get(_local_name(a), 1.0)
                    wb = self.class_weight_map.get(_local_name(b), 1.0)
                    weights.append(wa + wb)
            else:
                return rng.choice(pairs)
        else:
            usage_map = {"entity": self.entity_usage, "property": self.property_usage, "class": self.class_usage}
            usage = usage_map.get(key_type, self.entity_usage)
            weights = []
            for a, b in pairs:
                wa = 1.0 / (1.0 + usage.get(a, 0))
                wb = 1.0 / (1.0 + usage.get(b, 0))
                if key_type == "class" and self.class_weight_map:
                    wa *= self.class_weight_map.get(_local_name(a), 1.0)
                    wb *= self.class_weight_map.get(_local_name(b), 1.0)
                weights.append(wa + wb)
        total = sum(weights)
        if total <= 0:
            return rng.choice(pairs)
        r = rng.random() * total
        for pair, w in zip(pairs, weights):
            r -= w
            if r <= 0:
                return pair
        return pairs[-1]

    def get_stats(self) -> dict[str, Any]:
        """For reporting."""
        return {
            "signature_counts": dict(self.signature_counts),
            "bucket_counts": dict(self.bucket_counts),
            "total_entities_tracked": len(self.entity_usage),
            "total_properties_tracked": len(self.property_usage),
        }
