#!/usr/bin/env python3
"""
Synthetic KGQA dataset generator.
Two-stage architecture: Locating (binds ?e) + Asking (consumes ?e).
SPARQL 1.1 only, OWL-compatible, no Wikidata qualifiers/reification/n-ary.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from kgqa_candidate_filter import (
    MAX_RESAMPLE_TRIES,
    MIN_CLASS_INSTANCES,
    MIN_PROP_USAGE,
    filter_classes as get_filtered_classes,
    is_technical_uri,
    is_valid_entity_candidate,
    is_valid_property_candidate,
    uri_to_surface,
    validate_final,
    validate_nl_no_technical,
)
from kgqa_whitelist import (
    ALLOWED_CLASS_LOCALNAMES,
    ALLOWED_PROPERTY_LOCALNAMES,
    camelcase_surface,
    get_surface_for_uri,
    is_allowed_class,
    is_allowed_property,
    is_excluded_class,
    uri_local_name,
)
from kgqa_answer_format import correct_answer_format
from kgqa_diversity import (
    DiversityController,
    COVERAGE_TARGETS,
    CAP_PER_SIGNATURE,
    WINDOW_SIZE_RECENT,
    MAX_ENTITY_REUSE_RECENT,
    MAX_PROPERTY_REUSE_RECENT,
    ENABLE_ANTI_POPULARITY,
    extract_class_localnames_from_sparql,
    extract_property_localnames_from_sparql,
)
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

# Rejection reasons (extend filter's)
REJECT_RAW_URI_IN_NL = "raw_uri_in_nl"
REJECT_INTERSECTION_MISSING_TYPE = "intersection_missing_type"
REJECT_NON_WHITELIST_CLASS = "rejected_non_whitelist_class"
REJECT_NON_WHITELIST_PROPERTY = "rejected_non_whitelist_property"
REJECT_META_CLASS = "rejected_meta_class"
REJECT_SUPERCLASS_INTERSECTION = "rejected_superclass_intersection"
REJECT_UNANSWERABLE = "rejected_unanswerable"
REJECT_EMPTY_ANSWER = "rejected_empty_answer"
REJECT_INVALID_INSTANTIATION = "invalid_instantiation"

# Streaming output
PROGRESS_EVERY_N = 10
FSYNC_EVERY_N = 50

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
APPLICATION_ROOT = PROJECT_ROOT.parent / "Application"
TEMPLATES_PATH = PROJECT_ROOT / "templates" / "nl_sparql_templates.yaml"
RDF_PATH = APPLICATION_ROOT / "ontology" / "covid_inferred.ttl"

# Balanced target: PERCENTAGES so 500 or 2000 work without script change.
# Verify disabled (0%); no new ASK/Verify questions generated.
# Target: multi_hop 20%, aggregation 20%, comparison 20%, qualifier 25%, logical 15%.
BALANCED_TYPE_PERCENTAGES = {
    "verify": 0.0,                       # disabled — do not generate verify
    "multi_hop": 0.20,
    "aggregation": 0.20,
    "comparison": 0.20,
    "qualifier": 0.25,
    "logical": 0.15,
    "constrained_attribute": 0.0,        # folded into qualifier for this distribution
}
MULTIHOP_PCT = 0.20  # 20% multi-hop

# Default target distribution (Table4-style).
# zero_shot removed: proper zero-shot evaluation should be handled at dataset split time (train/test), not as a question type.
DEFAULT_TARGET_DISTRIBUTION = {
    "multi_hop": 0.261,
    "qualifier": 0.160,
    "logical": 0.123,
    "count": 0.111,
    "verify": 0.124,
    "comparison": 0.221,
}

# Type -> (asking, locating) compatibility
TYPE_ASKING = {
    "multi_hop": ["QueryAttribute", "QueryName", "Verify", "Relation"],
    "logical": ["QueryName", "QueryAttribute", "Relation", "Count", "Verify"],
    "count": ["Count"],
    "verify": ["Verify"],
    "comparison": ["SelectAmong", "SelectBetween"],
    "qualifier": ["QualifierLiteral", "QualifierRelational"],
}

TYPE_LOCATING_REQUIREMENT = {
    "multi_hop": ["MultiHop2", "MultiHop3"],
    "logical": ["Intersection", "Union"],
    "count": None,  # any locating that yields set
    "verify": None,
    "comparison": None,
    "qualifier": None,
}

# Supported locating combinations for logical (AND/OR)
LOCATING_COMBINATIONS = [
    ("ConceptAttribute", "ConceptRelation"),
    ("ConceptName", "ConceptAttribute"),
    ("MultiHop2", "ConceptAttribute"),
    ("ConceptRelation", "ConceptRelation"),
    ("MultiHop2", "ConceptRelation"),
    ("ConceptName", "ConceptRelation"),
    ("ConceptAttribute", "ConceptAttribute"),
]

MAX_ATTEMPTS_PER_TYPE = 20
# Quota-first: max attempts per question slot for a given type (bounded runtime per type)
MAX_ATTEMPTS_PER_QUESTION = 30
# Queries taking longer than this are skipped and counted as failure (avoid hours-long runs)
SLOW_QUERY_SECONDS = 5.0
# Redistribution priority for filling missing slots (verify excluded; easier types first)
# Use names that exist in balanced quotas: aggregation, qualifier, comparison, logical, multi_hop
REDISTRIBUTION_PRIORITY = ["aggregation", "qualifier", "comparison", "logical", "multi_hop"]
# If False, reject Count questions whose answer is "0". True allows zero as valid factual answer.
ALLOW_ZERO_COUNT = True
LABEL_PROPERTIES = [str(RDFS.label), "http://schema.org/name"]

# Placeholder tokens that must be replaced before execution; if any remain, treat as failure
_PLACEHOLDER_TOKENS = ("<C>", "<C2>", "<E>", "<E2>", "<K>", "<P>", "<P1>", "<P2>", "<P3>", "<V>", "<V2>", "<OP>", "<K1>", "<K2>", "<K1_value>")


def has_unreplaced_placeholders(sparql: str) -> bool:
    """Return True if any template placeholder is still present (composition incomplete)."""
    return any(p in sparql for p in _PLACEHOLDER_TOKENS)


# NL surface-pattern diversity cap (prevents a few phrasing patterns from dominating)
NL_SIGNATURE_CAP = 10

_nl_camel_re = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9_]*\b")
_nl_num_re = re.compile(r"\b\d+(?:[\.,]\d+)?\b")
_nl_ws_re = re.compile(r"\s+")

def nl_signature(nl: str) -> str:
    """Normalize a question into a coarse 'surface pattern' signature."""
    s = (nl or "").strip().lower()
    # normalize numbers and quoted spans
    s = re.sub(r'"[^"]+"', '<str>', s)
    s = re.sub(r"'[^']+'", '<str>', s)
    s = _nl_num_re.sub('<num>', s)
    # collapse CamelCase / identifiers to <ent>
    s = _nl_camel_re.sub('<ent>', s)
    s = _nl_ws_re.sub(' ', s)
    return s


# -----------------------------------------------------------------------------
# Whitelist: only allowed classes/properties; CamelCase surface forms
# -----------------------------------------------------------------------------
_whitelisted_classes_cache: dict[int, list[str]] = {}


def get_whitelisted_classes(index: Any) -> list[str]:
    """Filter to classes that are in ALLOWED_CLASSES and not in EXCLUDED_CLASSES. Cached per index."""
    idx = id(index)
    if idx not in _whitelisted_classes_cache:
        all_classes = get_filtered_classes(
            index, min_instances=MIN_CLASS_INSTANCES, min_prop_usage=MIN_PROP_USAGE, require_props=True
        )
        _whitelisted_classes_cache[idx] = [c for c in all_classes if is_allowed_class(c) and not is_excluded_class(c)]
    return _whitelisted_classes_cache[idx]


def whitelist_uri_to_surface(index: Any, uri: str, kind: str = "entity") -> str:
    """Surface form for NL: whitelist labels for class/property/individual; else label or CamelCase for entity. Cached per index."""
    if not uri:
        return ""
    cache = getattr(index, "_surface_cache", None)
    if cache is None:
        cache = {}
        setattr(index, "_surface_cache", cache)
    key = (uri, kind)
    if key not in cache:
        if kind == "class" or kind == "property":
            cache[key] = get_surface_for_uri(uri, kind)
        else:
            # entity: try whitelist individual labels (e.g. Male -> male), then graph label, then CamelCase
            by_whitelist = get_surface_for_uri(uri, "entity")
            if by_whitelist != camelcase_surface(uri):
                cache[key] = by_whitelist
            else:
                label = index.get_label(uri) if hasattr(index, "get_label") else None
                if label and str(label).strip():
                    cache[key] = re.sub(r"\s+", " ", str(label).strip())
                else:
                    cache[key] = camelcase_surface(uri)
    return cache[key]


def build_subclass_closure(g: Graph) -> dict[str, set[str]]:
    """For each class URI, set of all ancestors (transitive rdfs:subClassOf)."""
    closure: dict[str, set[str]] = defaultdict(set)
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            sub, sup = str(s), str(o)
            closure[sub].add(sup)
    changed = True
    while changed:
        changed = False
        for c in list(closure):
            for anc in list(closure[c]):
                for a2 in closure.get(anc, set()):
                    if a2 not in closure[c]:
                        closure[c].add(a2)
                        changed = True
    return dict(closure)


def is_valid_intersection(c1: str, c2: str, subclass_closure: dict[str, set[str]]) -> bool:
    """Reject if C1==C2 or one is super/subclass of the other."""
    if c1 == c2:
        return False
    anc1 = subclass_closure.get(c1, set())
    anc2 = subclass_closure.get(c2, set())
    if c1 in anc2 or c2 in anc1:
        return False
    return True


# rdf:type (full URI and SPARQL keyword "a" both denote type)
RDF_TYPE_URIS = frozenset({
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "https://www.w3.org/1999/02/22-rdf-syntax-ns#type",
})


def _parse_sparql_triple_tokens(sparql: str) -> list[tuple[str, str, str]]:
    """
    Parse SPARQL into (subject, predicate, object) tokens per triple.
    Only the middle token (predicate) is validated as property; object only when predicate is rdf:type.
    """
    triples: list[tuple[str, str, str]] = []
    # Three tokens: subject predicate object — capture each ( ?var | <uri> ) ( ?var | <uri> | a ) ( ?var | <uri> | "literal" )
    pattern = re.compile(
        r"(\?\w+|<[^>]+>)\s+"
        r"(\?\w+|<[^>]+>|\ba\b)\s+"
        r'(\?\w+|<[^>]+>|"[^"]*")'
    )
    for m in pattern.finditer(sparql):
        subj, pred, obj = m.group(1), m.group(2), m.group(3)
        triples.append((subj, pred, obj))
    return triples


def validate_whitelist_final(
    rec: dict,
    index: Any,
    subclass_closure: dict[str, set[str]],
    rejection_stats: dict[str, int],
) -> tuple[bool, str | None]:
    """
    Final whitelist validator: SPARQL only allowed classes/properties; NL no technical URIs; answer not empty.
    Parses triple patterns: only predicate is validated against allowed_properties; when predicate is rdf:type,
    object is validated against allowed_classes. Subject and object (non-type) are never validated as properties.
    Returns (True, None) if valid; (False, reason) otherwise. Updates rejection_stats.
    """
    sparql = (rec.get("sparql") or rec.get("sparql_query") or "").strip()
    if "SELECT" not in sparql.upper() and "ASK" not in sparql.upper():
        rejection_stats[REJECT_NON_WHITELIST_PROPERTY] += 1
        return False, "sparql_no_select_ask"
    nl = rec.get("question") or ""
    if any(x in nl for x in ("http://", "https://", "owl:", "rdfs:", "rdf:", "NamedIndividual", "owl:Thing")):
        rejection_stats[REJECT_META_CLASS] += 1
        return False, REJECT_RAW_URI_IN_NL
    answer = rec.get("answer") or rec.get("natural_language_answer") or ""
    if not str(answer).strip():
        rejection_stats[REJECT_UNANSWERABLE] += 1
        return False, REJECT_UNANSWERABLE

    triples = _parse_sparql_triple_tokens(sparql)
    allowed_props = getattr(index, "allowed_properties", None)
    wl_len = len(allowed_props) if allowed_props is not None else 0
    type_uris_for_intersection: list[str] = []

    for subj, pred, obj in triples:
        is_type_triple = pred.strip().lower() == "a" or (pred.startswith("<") and pred.endswith(">") and pred[1:-1] in RDF_TYPE_URIS)
        if is_type_triple:
            if obj.startswith("<") and obj.endswith(">"):
                class_uri = obj[1:-1]
                if is_excluded_class(class_uri):
                    rejection_stats[REJECT_META_CLASS] += 1
                    return False, REJECT_META_CLASS
                if not is_allowed_class(class_uri):
                    rejection_stats[REJECT_NON_WHITELIST_CLASS] += 1
                    return False, REJECT_NON_WHITELIST_CLASS
                if subj.strip() == "?e":
                    type_uris_for_intersection.append(class_uri)
        else:
            if pred.startswith("<") and pred.endswith(">"):
                pred_uri = pred[1:-1]
                if not is_allowed_property(pred_uri):
                    rejection_stats[REJECT_NON_WHITELIST_PROPERTY] += 1
                    print(f"[whitelist reject] non_whitelist_property_uri={pred_uri!r} | whitelist_properties_count={wl_len}", flush=True)
                    return False, REJECT_NON_WHITELIST_PROPERTY

    if len(type_uris_for_intersection) >= 2:
        for i, c1 in enumerate(type_uris_for_intersection):
            for c2 in type_uris_for_intersection[i + 1 :]:
                if not is_valid_intersection(c1, c2, subclass_closure):
                    rejection_stats[REJECT_SUPERCLASS_INTERSECTION] += 1
                    return False, REJECT_SUPERCLASS_INTERSECTION
    return True, None


def load_templates(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_rdf(path: Path) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


def print_time_duration_whitelist_validation(g: Graph) -> None:
    """
    Validate OM:Duration + time:Instant + measure whitelist: print instance counts
    and example paths (PersonPD -> birthDate -> Instant -> inXSDDate;
    duration -> hasValue -> measure -> hasNumericalValue).
    """
    # Collect all class URIs seen as rdf:type object, grouped by local name
    classes_by_local: dict[str, list[str]] = defaultdict(list)
    for s, p, o in g.triples((None, RDF.type, None)):
        if isinstance(o, URIRef):
            c_uri = str(o)
            local = uri_local_name(c_uri)
            if c_uri not in classes_by_local[local]:
                classes_by_local[local].append(c_uri)
    # Count instances for Duration, Instant, Measure (all class URIs with that local name)
    for local in ("Duration", "Instant", "Measure"):
        uris = classes_by_local.get(local, [])
        count = sum(sum(1 for _ in g.subjects(RDF.type, URIRef(c))) for c in uris)
        print(f"[whitelist validation] class {local!r}: {count} instances", flush=True)
    # One representative class URI per local name (for path examples)
    class_uri_by_local = {k: (v[0] if v else None) for k, v in classes_by_local.items()}
    # Example paths: Person/PersonPD -> birthDate -> Instant -> inXSDDate
    birthdate_pred = next((p for p in g.predicates(None, None) if isinstance(p, URIRef) and uri_local_name(str(p)) == "birthDate"), None)
    in_xsd_date_pred = next((p for p in g.predicates(None, None) if isinstance(p, URIRef) and uri_local_name(str(p)) == "inXSDDate"), None)
    instant_uri = class_uri_by_local.get("Instant")
    path1_count = 0
    if birthdate_pred and in_xsd_date_pred and instant_uri:
        for person in g.subjects(birthdate_pred, None):
            date_node = g.value(person, birthdate_pred)
            if date_node and (date_node, RDF.type, URIRef(instant_uri)) in g:
                lit = g.value(date_node, in_xsd_date_pred)
                if lit is not None and path1_count < 3:
                    path1_count += 1
                    print(f"[whitelist validation] path1 example: {uri_local_name(str(person))} -> birthDate -> {uri_local_name(str(date_node))} -> inXSDDate -> {lit}", flush=True)
    if path1_count == 0:
        print("[whitelist validation] path1 (Person/PersonPD -> birthDate -> Instant -> inXSDDate): no example found", flush=True)
    # Example paths: duration -> hasValue -> measure -> hasNumericalValue
    has_value_pred = next((p for p in g.predicates(None, None) if isinstance(p, URIRef) and uri_local_name(str(p)) == "hasValue"), None)
    has_num_pred = next((p for p in g.predicates(None, None) if isinstance(p, URIRef) and uri_local_name(str(p)) == "hasNumericalValue"), None)
    duration_uri = class_uri_by_local.get("Duration")
    measure_uri = class_uri_by_local.get("Measure")
    path2_count = 0
    if has_value_pred and has_num_pred and duration_uri and measure_uri:
        for dur in g.subjects(RDF.type, URIRef(duration_uri)):
            measure_node = g.value(dur, has_value_pred)
            if measure_node and (measure_node, RDF.type, URIRef(measure_uri)) in g:
                num_val = g.value(measure_node, has_num_pred)
                if num_val is not None and path2_count < 3:
                    path2_count += 1
                    print(f"[whitelist validation] path2 example: {uri_local_name(str(dur))} -> hasValue -> {uri_local_name(str(measure_node))} -> hasNumericalValue -> {num_val}", flush=True)
    if path2_count == 0:
        print("[whitelist validation] path2 (duration -> hasValue -> measure -> hasNumericalValue): no example found", flush=True)


# -----------------------------------------------------------------------------
# STEP 1 — Preprocess KG
# -----------------------------------------------------------------------------
class KGIndex:
    def __init__(self, graph: Graph, fast: bool = False):
        self.g = graph
        self.fast = fast
        self.instances_by_class: dict[str, list[str]] = defaultdict(list)
        self.out_object_props: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.out_datatype_props: dict[str, list[tuple[str, Any]]] = defaultdict(list)
        self.datatype_per_attr: dict[str, str] = {}
        self.one_hop: dict[str, set[str]] = defaultdict(set)
        self.two_hop_patterns: list[tuple[str, str, str, str, str]] = []
        self.three_hop_patterns: list[tuple[str, str, str, str, str, str, str]] = []
        self.label_prop: str | None = None
        self.entities_with_props: set[str] = set()
        self.prop_usage: dict[str, int] = {}
        self.out_object_props_allowed: dict[str, list[tuple[str, str]]] = {}
        self.allowed_properties: set[str] = set()
        self.allowed_classes: set[str] = set()
        self._build()

    def _build(self):
        # Find label property
        for s, p, o in self.g.triples((None, RDFS.label, None)):
            if isinstance(o, Literal):
                self.label_prop = str(RDFS.label)
                break
        if not self.label_prop:
            self.label_prop = str(RDFS.label)

        # Instances by class
        for s, p, o in self.g.triples((None, RDF.type, None)):
            if isinstance(s, URIRef) and isinstance(o, URIRef):
                c = str(o)
                self.instances_by_class[c].append(str(s))

        # Property usage: only for allowed properties (whitelist at index build time)
        prop_usage: dict[str, int] = defaultdict(int)

        # Outgoing object and datatype properties per entity
        for s, p, o in self.g.triples((None, None, None)):
            if not isinstance(s, URIRef):
                continue
            subj = str(s)
            pred = str(p)
            if isinstance(o, URIRef):
                self.out_object_props[subj].append((pred, str(o)))
                self.one_hop[subj].add(str(o))
                if is_allowed_property(pred):
                    prop_usage[pred] += 1
            elif isinstance(o, Literal):
                self.out_datatype_props[subj].append((pred, o))
                if is_allowed_property(pred):
                    prop_usage[pred] += 1
                if pred not in self.datatype_per_attr:
                    dt = o.datatype
                    self.datatype_per_attr[pred] = str(dt) if dt else "http://www.w3.org/2001/XMLSchema#string"
        self.prop_usage = dict(prop_usage)
        self.allowed_properties = set(self.prop_usage.keys())
        self.allowed_classes = {
            c for c in self.instances_by_class
            if is_allowed_class(c) and not is_excluded_class(c)
        }

        # Adjacency only with allowed properties (for multi-hop sampling); no unfiltered pool for sampling
        self.out_object_props_allowed = {
            s: [(p, o) for p, o in self.out_object_props[s] if p in self.prop_usage]
            for s in self.out_object_props
        }

        # Entities with at least one object or datatype property
        for e in set(self.out_object_props) | set(self.out_datatype_props):
            if self.out_object_props[e] or self.out_datatype_props[e]:
                self.entities_with_props.add(e)

        # 2-hop: (e, P1, mid, P2, target) — only allowed properties (from adj_allowed)
        max_entities = 300 if self.fast else 1500
        max_patterns = 800 if self.fast else 6000
        entities_sample = list(self.entities_with_props)
        if len(entities_sample) > max_entities:
            import random
            random.Random(42).shuffle(entities_sample)
            entities_sample = entities_sample[:max_entities]
        for s in entities_sample:
            for p1, mid in self.out_object_props_allowed.get(s, []):
                if mid not in self.entities_with_props:
                    continue
                for p2, t in self.out_object_props_allowed.get(mid, []):
                    self.two_hop_patterns.append((s, p1, mid, p2, t))
                    if len(self.two_hop_patterns) >= max_patterns:
                        break
                if len(self.two_hop_patterns) >= max_patterns:
                    break
            if len(self.two_hop_patterns) >= max_patterns:
                break

        # 3-hop: (s, P1, m1, P2, m2, P3, t) — only allowed properties (from adj_allowed)
        max_three_hop = 200 if self.fast else 1200
        for s in entities_sample:
            for p1, m1 in self.out_object_props_allowed.get(s, []):
                if m1 not in self.entities_with_props:
                    continue
                for p2, m2 in self.out_object_props_allowed.get(m1, []):
                    if m2 not in self.entities_with_props:
                        continue
                    for p3, t in self.out_object_props_allowed.get(m2, []):
                        self.three_hop_patterns.append((s, p1, m1, p2, m2, p3, t))
                        if len(self.three_hop_patterns) >= max_three_hop:
                            break
                    if len(self.three_hop_patterns) >= max_three_hop:
                        break
                if len(self.three_hop_patterns) >= max_three_hop:
                    break
            if len(self.three_hop_patterns) >= max_three_hop:
                break

        # Debug: whitelist as single source of truth
        _wl_count = len(self.allowed_properties)
        _first5 = list(self.allowed_properties)[:5]
        print(f"[whitelist] whitelist_properties_count={_wl_count} | first_5={_first5!r}", flush=True)

    def get_classes(self) -> list[str]:
        return [
            c for c in self.instances_by_class
            if any(e in self.entities_with_props for e in self.instances_by_class[c])
        ]

    def get_nonempty_classes(
        self,
        min_instances: int = 1,
        require_props: bool = True,
    ) -> list[str]:
        """Return classes with at least min_instances. If require_props=True, only count
        instances that are in entities_with_props (have at least one object or datatype property)."""
        if require_props:
            return [
                c for c in self.instances_by_class
                if len(self.get_entities_for_class(c)) >= min_instances
            ]
        return [
            c for c in self.instances_by_class
            if len(self.instances_by_class[c]) >= min_instances
        ]

    def get_entities_for_class(self, c: str) -> list[str]:
        cache = getattr(self, "_entities_for_class_cache", None)
        if cache is None:
            cache = {}
            setattr(self, "_entities_for_class_cache", cache)
        if c not in cache:
            cache[c] = [e for e in self.instances_by_class.get(c, []) if e in self.entities_with_props]
        return cache[c]

    def get_object_properties_for_entity(self, e: str) -> list[str]:
        return [p for p in {p for p, _ in self.out_object_props.get(e, [])} if p in self.allowed_properties]

    def get_datatype_properties_for_entity(self, e: str) -> list[str]:
        return [p for p in {p for p, _ in self.out_datatype_props.get(e, [])} if p in self.allowed_properties]

    def get_label(self, e: str) -> str | None:
        for p, o in self.out_datatype_props.get(e, []):
            if p == self.label_prop and isinstance(o, Literal):
                return str(o)
        for s, p, o in self.g.triples((URIRef(e), RDFS.label, None)):
            return str(o) if isinstance(o, Literal) else None
        return None

    def get_value_for_attr(self, e: str, attr: str):
        for p, o in self.out_datatype_props.get(e, []):
            if p == attr:
                return o
        return None

    def is_numeric_or_date_attr(self, attr: str) -> bool:
        dt = self.datatype_per_attr.get(attr, "")
        return "decimal" in dt or "integer" in dt or "double" in dt or "float" in dt or "date" in dt


# -----------------------------------------------------------------------------
# STEP 2 — Template loader and compose_locating
# -----------------------------------------------------------------------------
class TemplateStore:
    """YAML-backed store for asking/locating templates. Caches resolved query/snippet strings."""

    def __init__(self, raw: dict):
        self.asking = raw.get("asking", {})
        self.locating = raw.get("locating", {})
        self._ask_cache: dict[tuple[str, int], str | None] = {}
        self._loc_cache: dict[tuple[str, int], str | None] = {}

    def get_asking_query(self, name: str, variant: int = 0) -> str | None:
        key = (name, variant)
        if key not in self._ask_cache:
            if name not in self.asking:
                self._ask_cache[key] = None
            else:
                entries = self.asking[name]
                if not entries:
                    self._ask_cache[key] = None
                else:
                    entry = entries[variant % len(entries)]
                    self._ask_cache[key] = entry.get("sparql", {}).get("query")
        return self._ask_cache[key]

    def get_asking_nl(self, name: str, variant: int = 0) -> str | None:
        if name not in self.asking:
            return None
        entries = self.asking[name]
        if not entries:
            return None
        entry = entries[variant % len(entries)]
        return entry.get("nl")

    def get_locating_where(self, name: str, variant: int = 0) -> str | None:
        key = (name, variant)
        if key not in self._loc_cache:
            if name not in self.locating:
                self._loc_cache[key] = None
            else:
                entries = self.locating[name]
                if not entries:
                    self._loc_cache[key] = None
                else:
                    entry = entries[variant % len(entries)]
                    snip = entry.get("sparql_snippet", {})
                    self._loc_cache[key] = snip.get("where")
        return self._loc_cache[key]

    def get_locating_nl(self, name: str, variant: int = 0) -> str | None:
        if name not in self.locating:
            return None
        entries = self.locating[name]
        if not entries:
            return None
        entry = entries[variant % len(entries)]
        return entry.get("nl")

    def get_asking_query_random(self, name: str, rng: random.Random) -> tuple[str | None, int]:
        """Return (query_string, variant_index). Uses random variant if multiple entries."""
        if name not in self.asking:
            return None, 0
        entries = self.asking[name]
        if not entries:
            return None, 0
        variant = rng.randint(0, len(entries) - 1)
        q = self.get_asking_query(name, variant)
        return q, variant

    def get_locating_where_random(self, name: str, rng: random.Random) -> tuple[str | None, int]:
        """Return (where_snippet, variant_index). Uses random variant if multiple entries."""
        if name not in self.locating:
            return None, 0
        entries = self.locating[name]
        if not entries:
            return None, 0
        variant = rng.randint(0, len(entries) - 1)
        w = self.get_locating_where(name, variant)
        return w, variant


def _uri_kind_for_placeholder(key: str) -> str:
    """Return 'class', 'property', or 'entity' for placeholder key (for surface form)."""
    if key in ("C", "C2"):
        return "class"
    if key in ("K", "K1", "K2", "P", "P1", "P2", "P3"):
        return "property"
    return "entity"


def render_nl(
    store: TemplateStore,
    rng: random.Random,
    template_key: str,
    bindings: dict,
    index: KGIndex,
    verbalize_kind: str | None = None,
    fallback: str | None = None,
    use_asking: bool = True,
    variant: int | None = None,
    debug_stats: dict | None = None,
) -> tuple[str, int, bool]:
    """
    Render NL from YAML templates with random variant sampling. Never returns empty string.
    Returns (nl_string, variant_index_used, used_fallback).
    If verbalize_kind is provided, URIs in bindings are surfaced via verbalize semantics (we build display bindings and replace placeholders).
    """
    entries = store.asking.get(template_key, []) if use_asking else store.locating.get(template_key, [])
    used_fallback = False
    if not entries:
        raw = ""
        if isinstance(fallback, list):
            raw = (rng.choice(fallback) if fallback else "").strip()
        else:
            raw = (fallback or "").strip()
        if not raw:
            raw = f"[{template_key}]"
        # Surface URIs in fallback: build display bindings and replace <K> etc. in fallback
        display = {}
        for k, v in bindings.items():
            if isinstance(v, str) and (v.startswith("http://") or v.startswith("https://")):
                display[k] = whitelist_uri_to_surface(index, v, _uri_kind_for_placeholder(k))
            else:
                display[k] = str(v) if v is not None else ""
        out = replace_placeholders(raw, display)
        if debug_stats is not None:
            debug_stats.setdefault(template_key, {"by_variant": defaultdict(int), "fallback": 0})
            debug_stats[template_key]["fallback"] += 1
        return (out, 0, True)

    variant_index = variant if variant is not None else rng.randint(0, len(entries) - 1)
    variant_index = variant_index % len(entries)
    entry = entries[variant_index]
    template_nl = entry.get("nl") or ""
    if not template_nl.strip():
        raw = ""
        if isinstance(fallback, list):
            raw = (rng.choice(fallback) if fallback else "").strip()
        else:
            raw = (fallback or "").strip() or f"[{template_key}]"
        display = {}
        for k, v in bindings.items():
            if isinstance(v, str) and (v.startswith("http://") or v.startswith("https://")):
                display[k] = whitelist_uri_to_surface(index, v, _uri_kind_for_placeholder(k))
            else:
                display[k] = str(v) if v is not None else ""
        out = replace_placeholders(raw, display)
        if debug_stats is not None:
            debug_stats.setdefault(template_key, {"by_variant": defaultdict(int), "fallback": 0})
            debug_stats[template_key]["fallback"] += 1
        return (out, variant_index, True)

    display_bindings = {}
    for k, v in bindings.items():
        if isinstance(v, str) and (v.startswith("http://") or v.startswith("https://")):
            display_bindings[k] = whitelist_uri_to_surface(index, v, _uri_kind_for_placeholder(k))
        else:
            display_bindings[k] = str(v) if v is not None else ""
    nl_raw = replace_placeholders(template_nl, display_bindings)
    if verbalize_kind:
        nl_raw = verbalize(verbalize_kind, nl_raw, [], "", bindings, index)
    if debug_stats is not None:
        debug_stats.setdefault(template_key, {"by_variant": defaultdict(int), "fallback": 0})
        debug_stats[template_key]["by_variant"][variant_index] += 1
    return (nl_raw, variant_index, False)


def compose_locating(loc_a: str, loc_b: str, mode: str, store: TemplateStore, rng: random.Random | None = None) -> str | None:
    """Combine two locating snippets. mode = AND | OR. Variable ?e must be consistent. Randomize variants if available."""
    rng = rng or random.Random(0)
    wa, _ = store.get_locating_where_random(loc_a, rng)
    wb, _ = store.get_locating_where_random(loc_b, rng)
    if not wa or not wb:
        return None
    wa = wa.strip()
    wb = wb.strip()
    if mode.upper() == "AND":
        return wa + "\n          " + wb
    if mode.upper() == "OR":
        return " { " + wa + " } UNION { " + wb + " } "
    return None


# -----------------------------------------------------------------------------
# Placeholder grounding and SPARQL build
# -----------------------------------------------------------------------------
def literal_to_sparql(val) -> str:
    """Render a value as a SPARQL literal (typed when possible). Avoid untyped literals in filters."""
    if isinstance(val, Literal):
        lex = str(val).replace("\\", "\\\\").replace('"', '\\"')
        if val.datatype:
            return f'"{lex}"^^<{val.datatype}>'
        if val.language:
            return f'"{lex}"@{val.language}'
        # Untyped string from KG: use xsd:string for consistent filter comparison
        return f'"{lex}"^^<{XSD.string}>'
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    return json.dumps(str(val))


def _literal_datatype_uri(lit: Literal) -> str | None:
    if not isinstance(lit, Literal) or not getattr(lit, "datatype", None):
        return None
    return str(lit.datatype)


def build_verify_filter(var: str, expected_literal: Literal | bool | int | float | str, op: str = "=") -> str:
    """
    Build a SPARQL FILTER for Verify (and equality filters) that is datatype-aware.
    - xsd:date -> FILTER(?val = "YYYY-MM-DD"^^xsd:date)
    - xsd:dateTime -> FILTER(?val = "..."^^xsd:dateTime)
    - xsd:boolean -> FILTER(?val = "true"^^xsd:boolean)
    - xsd:decimal/integer/float/double -> FILTER(xsd:decimal(?val) = xsd:decimal("..."))
    - Otherwise (string/untyped): FILTER(str(?val) = "...")
    """
    dt_uri = None
    lex = None
    if isinstance(expected_literal, Literal):
        dt_uri = _literal_datatype_uri(expected_literal)
        lex = str(expected_literal).replace("\\", "\\\\").replace('"', '\\"')
    elif isinstance(expected_literal, bool):
        dt_uri = str(XSD.boolean)
        lex = "true" if expected_literal else "false"
    elif isinstance(expected_literal, (int, float)):
        dt_uri = str(XSD.decimal)
        lex = str(expected_literal)
    else:
        lex = json.dumps(str(expected_literal))
    if not lex:
        lex = '""'
    # Normalize datatype URI for comparison
    if dt_uri:
        dt_lower = dt_uri.lower()
        if "date" in dt_lower and "datetime" not in dt_lower:
            return f'FILTER({var} = "{lex}"^^<{dt_uri}>)'
        if "datetime" in dt_lower:
            return f'FILTER({var} = "{lex}"^^<{dt_uri}>)'
        if "boolean" in dt_lower:
            return f'FILTER({var} = "{lex}"^^<{dt_uri}>)'
        if "decimal" in dt_lower or "integer" in dt_lower or "float" in dt_lower or "double" in dt_lower:
            if op == "=":
                return f'FILTER(xsd:decimal({var}) = xsd:decimal("{lex}"))'
            return f'FILTER(xsd:decimal({var}) {op} xsd:decimal("{lex}"))'
    # String or untyped
    if op == "=":
        return f"FILTER(str({var}) = {json.dumps(str(expected_literal) if not isinstance(expected_literal, Literal) else str(expected_literal))})"
    return f"FILTER(str({var}) {op} {json.dumps(str(expected_literal) if not isinstance(expected_literal, Literal) else str(expected_literal))})"


def replace_placeholders(text: str, bindings: dict[str, str]) -> str:
    out = text
    for k, v in bindings.items():
        out = out.replace(f"<{k}>", v)
    return out


def postprocess_question(text: str) -> tuple[str | None, str | None]:
    """
    Minimal NL cleanup: collapse whitespace, remove adjacent duplicate tokens (case-insensitive).
    Returns (cleaned_text, None) if ok; (None, reason) if reject (e.g. raw URI in NL).
    """
    if not text or not isinstance(text, str):
        return None, REJECT_RAW_URI_IN_NL
    if "http://" in text or "https://" in text:
        return None, REJECT_RAW_URI_IN_NL
    out = re.sub(r"\s+", " ", text).strip()
    tokens = out.split()
    if not tokens:
        return out, None
    deduped = [tokens[0]]
    for i in range(1, len(tokens)):
        if tokens[i].lower() != tokens[i - 1].lower():
            deduped.append(tokens[i])
    return " ".join(deduped), None


def _sparql_where_body(sparql: str) -> str | None:
    """Return innermost WHERE { ... } body, or None if no WHERE block."""
    m = re.search(r"\bWHERE\s*\{", sparql, re.IGNORECASE)
    if not m:
        return None
    start = m.end() - 1
    depth = 0
    i = start
    n = len(sparql)
    while i < n:
        c = sparql[i]
        if c == '"':
            i += 1
            while i < n:
                if sparql[i] == "\\":
                    i += 2
                    continue
                if sparql[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return sparql[start + 1 : i]
        i += 1
    return sparql[start + 1 :]


def _sparql_has_uri_suffix(sparql: str, suffix_local: str) -> bool:
    """True if sparql contains a URI token ending with #suffix_local> or /suffix_local>."""
    return bool(re.search(rf"(?:#|/){re.escape(suffix_local)}>", sparql))


def _sparql_has_hascontact_not_with(sparql: str) -> bool:
    """Predicate hasContact but not hasContactWith (URI suffix)."""
    return bool(re.search(r"(?:#|/)hasContact(?!With)>", sparql))


_ANCHOR_ALLOWED_OUTGOING: dict[str, frozenset[str]] = {
    "PersonAtRisk": frozenset({"hasContact", "hasState", "isMemberOfHousehold"}),
    "SeniorPerson": frozenset({"hasBeenVaccinated", "hasCovidTest", "hasAge", "isMemberOfHousehold"}),
    "BreakThroughInfectionPerson": frozenset({"hasBeenVaccinated", "hasCovidTest", "hasState", "hasSex"}),
    "SuperSpreader": frozenset({"hasContact", "hasBeenVaccinated"}),
    "ContactPerson": frozenset({"hasContactWith", "beginOf"}),
}

_FORBIDDEN_NL_SUBSTRINGS = (
    "datetimecontact",
    "timeinstant",
    "beginof",
    "hasbeenvaccinated",
    "inxsddate",
    "hascontact",
    "hasstate",
    "manifestationof",
    "personatrisk",
    "seniorperson",
    "breakthroughinfection",
    "superspreader",
    "contactperson",
    "ismemberofhousehold",
)

_NL_CAMEL_TOKEN_RE = re.compile(r"[a-z][A-Z]")
_NL_UNDERSCORE_TECH_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def is_valid_instantiation(sparql: str, question: str) -> bool:
    """
    Validate one (SPARQL, NL) pair from template instantiation.
    Returns False if any structural / NL hygiene rule is violated.
    """
    s = sparql or ""
    q = question or ""

    # --- Rule A: forbidden class / property combinations ---
    if _sparql_has_uri_suffix(s, "PersonAtRisk") and _sparql_has_uri_suffix(s, "hasBeenVaccinated"):
        return False
    if _sparql_has_uri_suffix(s, "ContactPerson") and (
        _sparql_has_uri_suffix(s, "hasAddress") or _sparql_has_uri_suffix(s, "isMemberOfHousehold")
    ):
        return False
    if _sparql_has_uri_suffix(s, "ContactPerson") and _sparql_has_uri_suffix(s, "hasBeenVaccinated"):
        return False
    if (
        _sparql_has_uri_suffix(s, "SeniorPerson")
        and _sparql_has_uri_suffix(s, "ContactPerson")
        and _sparql_has_uri_suffix(s, "inXSDDate")
    ):
        return False
    if _sparql_has_uri_suffix(s, "Household") and (
        _sparql_has_uri_suffix(s, "hasCovidTest")
        or _sparql_has_uri_suffix(s, "hasBeenVaccinated")
        or _sparql_has_hascontact_not_with(s)
    ):
        return False
    if _sparql_has_uri_suffix(s, "BreakThroughInfectionPerson") and (
        _sparql_has_hascontact_not_with(s) or _sparql_has_uri_suffix(s, "hasAddress")
    ):
        return False
    if _sparql_has_uri_suffix(s, "BreakThroughInfectionPerson") and _sparql_has_uri_suffix(
        s, "ResistantPerson"
    ):
        return False

    # --- Rule B: allowed outgoing properties per anchor class ---
    where = _sparql_where_body(s) or s
    anchor_info = None
    for subj, pred, obj in _parse_sparql_triple_tokens(where):
        is_type = pred.strip().lower() == "a" or (
            pred.startswith("<") and pred.endswith(">") and pred[1:-1] in RDF_TYPE_URIS
        )
        if not is_type or not (obj.startswith("<") and obj.endswith(">")):
            continue
        cls_ln = uri_local_name(obj[1:-1])
        anchor_info = (subj.strip(), cls_ln)
        break
    if anchor_info:
        anchor_var, cls_ln = anchor_info
        allowed = _ANCHOR_ALLOWED_OUTGOING.get(cls_ln)
        if allowed is not None:
            for subj, pred, obj in _parse_sparql_triple_tokens(where):
                if subj.strip() != anchor_var:
                    continue
                pl = pred.strip()
                if pl.lower() == "a" or (
                    pl.startswith("<") and pl.endswith(">") and pl[1:-1] in RDF_TYPE_URIS
                ):
                    continue
                if pl.startswith("<") and pl.endswith(">"):
                    pln = uri_local_name(pl[1:-1])
                    if pln not in allowed:
                        return False

    # --- Rule C: final triple object must not be a named individual (heuristic) ---
    triples_where = _parse_sparql_triple_tokens(where)
    if triples_where:
        _, _, obj = triples_where[-1]
        if obj.startswith("<") and obj.endswith(">"):
            ouri = obj[1:-1]
            if re.search(r"\bcovid:[A-Z]", obj) or re.search(r"\bperson:[A-Z]", obj):
                return False
            if "www.w3.org/2001/XMLSchema" in ouri:
                pass
            elif uri_local_name(ouri) not in ALLOWED_CLASS_LOCALNAMES:
                return False

    # --- Rule D: no content word (4+ chars) more than twice ---
    counts: dict[str, int] = defaultdict(int)
    for tok in q.split():
        w = re.sub(r"^[^\w]+|[^\w]+$", "", tok)
        if len(w) < 4 or not re.search(r"[a-zA-Z]", w):
            continue
        counts[w.lower()] += 1
    if any(c > 2 for c in counts.values()):
        return False

    # --- Rule E: ontology leakage / camelCase / technical underscores ---
    ql = q.lower()
    for sub in _FORBIDDEN_NL_SUBSTRINGS:
        if sub in ql:
            return False
    for tok in q.split():
        t = re.sub(r"^[^\w]+|[^\w]+$", "", tok)
        if not t:
            continue
        if _NL_CAMEL_TOKEN_RE.search(t):
            return False
        if "_" in t and not re.search(r"[A-Z]", t) and _NL_UNDERSCORE_TECH_RE.match(t):
            return False

    return True


def build_and_execute(
    g: Graph,
    query_str: str,
    allow_multi_answer: bool = True,
    slow_query_log: list | None = None,
) -> tuple[list[list[str]], bool]:
    """Execute SPARQL; if execution exceeds SLOW_QUERY_SECONDS, treat as failure and log."""
    logger = logging.getLogger(__name__)
    try:
        t0 = time.time()
        q = g.query(query_str)
        duration = time.time() - t0
        if duration > SLOW_QUERY_SECONDS:
            nq = normalize_query(query_str)
            snippet = (nq[:160] + "…") if len(nq) > 160 else nq
            print(f"[SLOW QUERY {duration:.2f}s] {snippet}")
            if slow_query_log is not None:
                slow_query_log.append((duration, nq))
            return [], False
        if query_str.strip().upper().startswith("ASK"):
            result = getattr(q, "askAnswer", False)
            return [["true"] if result else ["false"]], True
        rows = []
        for row in q:
            row_vals = []
            for v in row:
                if v is None:
                    row_vals.append("")
                elif isinstance(v, Literal):
                    row_vals.append(str(v))
                else:
                    row_vals.append(str(v))
            rows.append(row_vals)
        if not rows:
            return [], False
        return rows, allow_multi_answer or len(rows) == 1
    except Exception as e:
        if logger.isEnabledFor(logging.DEBUG):
            nq = normalize_query(query_str)
            snippet = (nq[:200] + "…") if len(nq) > 200 else nq
            logger.debug("SPARQL execution failed: %s | query snippet: %s", e, snippet)
        return [], False


def normalize_query(sparql: str) -> str:
    return re.sub(r"\s+", " ", sparql.strip()).strip()


def _filter_candidates_by_coverage(candidates: list[str], dc: Any, kind: str) -> list[str]:
    """When dc.required_classes or dc.required_properties is set (coverage fill), filter to only those.
    Returns filtered list; may be empty if no candidate matches."""
    if not candidates or not dc:
        return candidates
    req = getattr(dc, "required_classes", None) if kind == "class" else getattr(dc, "required_properties", None)
    if not req:
        return candidates
    return [x for x in candidates if uri_local_name(x) in req]


# -----------------------------------------------------------------------------
# Verbalization (deterministic)
# -----------------------------------------------------------------------------
def verbalize(
    q_type: str,
    asking_nl: str,
    locating_nl_list: list[str],
    mode: str,
    bindings: dict,
    index: KGIndex,
) -> str:
    # Use uri_to_surface so technical URIs never appear in NL
    out = asking_nl
    e = bindings.get("E")
    e2 = bindings.get("E2")
    c = bindings.get("C", "")
    k = bindings.get("K", "")
    if e:
        out = out.replace("<E>", whitelist_uri_to_surface(index, e, "entity"))
    if e2:
        out = out.replace("<E2>", whitelist_uri_to_surface(index, e2, "entity"))
    if c:
        out = out.replace("<C>", whitelist_uri_to_surface(index, c, "class"))
    if k:
        out = out.replace("<K>", whitelist_uri_to_surface(index, k, "property"))
    for key, val in bindings.items():
        if isinstance(val, str) and val.startswith("http"):
            continue
        out = out.replace(f"<{key}>", str(val))
    return out


# -----------------------------------------------------------------------------
# Per-type generators (stubs that try to produce one question)
# -----------------------------------------------------------------------------
def try_generate_count(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
    debug_stats: dict | None = None,
    fail_reason: list | None = None,
) -> dict | None:
    classes = get_whitelisted_classes(index)
    classes = _filter_candidates_by_coverage(classes, dc, "class")
    if not classes:
        if fail_reason is not None:
            fail_reason.append("no_candidate_class")
        return None
    c = dc.weighted_choice(rng, classes, "class") if dc else rng.choice(classes)
    query_tpl, ask_variant = store.get_asking_query_random("Count", rng)
    if not query_tpl:
        if fail_reason is not None:
            fail_reason.append("empty_locating")
        return None
    loc, _loc_var = store.get_locating_where_random("ConceptName", rng)
    if not loc:
        if fail_reason is not None:
            fail_reason.append("empty_locating")
        return None
    loc_filled = replace_placeholders(loc, {"C": f"<{c}>"}).strip()
    sparql = re.sub(
        r"#\s*LOCATING_SNIPPET\s*\n\s*\?e\s+a\s+<C>\s*\.",
        loc_filled,
        query_tpl,
    )
    sparql = replace_placeholders(sparql, {"C": f"<{c}>"})
    if has_unreplaced_placeholders(sparql):
        if fail_reason is not None:
            fail_reason.append("empty_locating")
        return None
    rows, ok = build_and_execute(g, sparql, slow_query_log=slow_query_log)
    if not ok or not rows:
        if fail_reason is not None:
            fail_reason.append("zero_answers")
        return None
    count_val = rows[0][0] if rows else "0"
    if not ALLOW_ZERO_COUNT and count_val == "0":
        if fail_reason is not None:
            fail_reason.append("zero_answers")
        return None
    nl, nl_variant, _ = render_nl(
        store, rng, "Count", {"C": c, "E": c}, index,
        fallback=f"How many {whitelist_uri_to_surface(index, c, 'class')} are there?",
        debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": count_val,
        "answers": [count_val],
        "templates_used": {"asking": "Count", "locating": ["ConceptName"], "mode": None},
        "template_name": f"Count#{nl_variant}",
        "num_hops": 1,
        "difficulty_tags": ["count", "single_hop"],
    }


def try_generate_verify(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
) -> dict | None:
    entities = [e for e in index.entities_with_props if not is_technical_uri(e)]
    if not entities:
        return None
    e = dc.weighted_choice(rng, entities, "entity") if dc else rng.choice(entities)
    dt_props = index.get_datatype_properties_for_entity(e)
    dt_props = [p for p in dt_props if p in index.allowed_properties and is_valid_property_candidate(p, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)]
    dt_props = _filter_candidates_by_coverage(dt_props, dc, "property")
    if not dt_props:
        return None
    k = dc.weighted_choice(rng, dt_props, "property") if dc else rng.choice(dt_props)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    val = index.get_value_for_attr(e, k)
    if val is None:
        return None
    filter_clause = build_verify_filter("?val", val, op="=")
    sparql = f"ASK WHERE {{ <{e}> <{k}> ?val . {filter_clause} }}"
    if has_unreplaced_placeholders(sparql):
        return None
    rows, _ = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
    if not rows:
        return None
    nl = f"For {whitelist_uri_to_surface(index, e, 'entity')}, is its {whitelist_uri_to_surface(index, k, 'property')} equal to {val}?"
    return {
        "question": nl,
        "sparql": sparql,
        "answer": ("yes" if (rows and rows[0] and str(rows[0][0]).lower() == "true") else "no"),
        "answers": ["yes" if (rows and rows[0] and str(rows[0][0]).lower() == "true") else "no"],
        "templates_used": {"asking": "Verify", "locating": ["EntityName"], "mode": None},
        "template_name": "Verify#0",
        "num_hops": 1,
        "difficulty_tags": ["verify"],
    }


def try_generate_qualifier_literal(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
    debug_stats: dict | None = None,
    fail_reason: list | None = None,
) -> dict | None:
    c2_candidates = get_whitelisted_classes(index)
    c2_candidates = _filter_candidates_by_coverage(c2_candidates, dc, "class")
    if not c2_candidates:
        if fail_reason is not None:
            fail_reason.append("no_candidate_class")
        return None
    c2 = dc.weighted_choice(rng, c2_candidates, "class") if dc else rng.choice(c2_candidates)
    entities = index.get_entities_for_class(c2)
    if len(entities) < 2:
        return None
    e_sample = dc.weighted_choice(rng, entities, "entity") if dc else rng.choice(entities)
    dt_props = index.get_datatype_properties_for_entity(e_sample)
    dt_props = [p for p in dt_props if p in index.allowed_properties and is_valid_property_candidate(p, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)]
    dt_props = _filter_candidates_by_coverage(dt_props, dc, "property")
    if len(dt_props) < 2:
        if fail_reason is not None:
            fail_reason.append("no_candidate_property")
        return None
    k1 = dc.weighted_choice(rng, dt_props, "property") if dc else rng.choice(dt_props)
    assert k1 in index.allowed_properties, f"sampled property {k1!r} not in whitelist"
    k2_candidates = [p for p in dt_props if p != k1 and p in index.allowed_properties]
    if not k2_candidates:
        if fail_reason is not None:
            fail_reason.append("no_candidate_property")
        return None
    k2 = dc.weighted_choice(rng, k2_candidates, "property") if dc else rng.choice(k2_candidates)
    assert k2 in index.allowed_properties, f"sampled property {k2!r} not in whitelist"
    v1 = index.get_value_for_attr(e_sample, k1)
    if v1 is None:
        if fail_reason is not None:
            fail_reason.append("zero_answers")
        return None
    v_str = literal_to_sparql(v1)
    query_tpl, ask_variant = store.get_asking_query_random("QualifierLiteral", rng)
    if not query_tpl:
        if fail_reason is not None:
            fail_reason.append("empty_locating")
        return None
    sparql = replace_placeholders(
        query_tpl,
        {"C2": f"<{c2}>", "K1": f"<{k1}>", "K2": f"<{k2}>", "V": v_str},
    )
    if "LIMIT" not in sparql.upper():
        sparql = sparql.rstrip() + "\nLIMIT 1\n"
    if has_unreplaced_placeholders(sparql):
        return None
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
    if not ok or not rows:
        return None
    answer = rows[0][0] if rows else ""
    v1_display = str(v1)
    fallback = f"What is the {whitelist_uri_to_surface(index, k2, 'property')} of the {whitelist_uri_to_surface(index, c2, 'class')} whose {whitelist_uri_to_surface(index, k1, 'property')} is {v1_display}?"
    nl, nl_variant, _ = render_nl(
        store, rng, "QualifierLiteral",
        {"C2": c2, "K1": k1, "K2": k2, "V": v1_display}, index,
        fallback=fallback, debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": answer,
        "answers": [r[0] for r in rows],
        "templates_used": {"asking": "QualifierLiteral", "locating": [], "mode": None},
        "template_name": f"QualifierLiteral#{nl_variant}",
        "num_hops": 1,
        "difficulty_tags": ["qualifier", "constrained_attribute"],
    }


def try_generate_qualifier_relational(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
    debug_stats: dict | None = None,
    fail_reason: list | None = None,
) -> dict | None:
    e2_candidates = [e for e in index.entities_with_props if not is_technical_uri(e)]
    if not e2_candidates:
        if fail_reason is not None:
            fail_reason.append("no_candidate_class")
        return None
    e2 = dc.weighted_choice(rng, e2_candidates, "entity") if dc else rng.choice(e2_candidates)
    # Find (s, p) such that s -p-> e2; require valid property and valid entity e2 for P
    candidates = []
    for s in index.entities_with_props:
        if is_technical_uri(s):
            continue
        for p, o in index.out_object_props_allowed.get(s, []):
            if o != e2:
                continue
            if is_technical_uri(p):
                continue
            if not is_valid_property_candidate(p, None, "object", index, allow_metadata=False, min_usage=MIN_PROP_USAGE):
                continue
            if not is_valid_entity_candidate(e2, p, index):
                continue
            candidates.append((s, p))
            break
    candidates = [(s, p) for s, p in candidates if p in index.allowed_properties]
    if dc and getattr(dc, "required_properties", None):
        candidates = [(s, p) for s, p in candidates if uri_local_name(p) in dc.required_properties]
    if not candidates:
        if fail_reason is not None:
            fail_reason.append("no_candidate_property")
        return None
    pair = dc.weighted_choice_pairs(rng, candidates, "entity") if dc else rng.choice(candidates)
    s, p = pair
    assert p in index.allowed_properties, f"sampled property {p!r} not in whitelist"
    cls_list = [c for c in index.instances_by_class if s in index.instances_by_class.get(c, []) and not is_technical_uri(c) and is_allowed_class(c) and not is_excluded_class(c)]
    cls_list = _filter_candidates_by_coverage(cls_list, dc, "class")
    if not cls_list:
        return None
    c = cls_list[0]
    dt_props = index.get_datatype_properties_for_entity(s)
    dt_props = [pr for pr in dt_props if pr in index.allowed_properties and is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)]
    dt_props = _filter_candidates_by_coverage(dt_props, dc, "property")
    if not dt_props:
        return None
    k = dc.weighted_choice(rng, dt_props, "property") if dc else rng.choice(dt_props)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    query_tpl, _ = store.get_asking_query_random("QualifierRelational", rng)
    if not query_tpl:
        return None
    sparql = replace_placeholders(
        query_tpl,
        {"C": f"<{c}>", "P": f"<{p}>", "E2": f"<{e2}>", "K": f"<{k}>"},
    )
    if "LIMIT" not in sparql.upper():
        sparql = sparql.rstrip() + "\nLIMIT 1\n"
    if has_unreplaced_placeholders(sparql):
        return None
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
    if not ok or not rows:
        return None
    answer = rows[0][0] if rows else ""
    fallback = f"What is the {whitelist_uri_to_surface(index, k, 'property')} of the {whitelist_uri_to_surface(index, c, 'class')} that {whitelist_uri_to_surface(index, p, 'property')} {whitelist_uri_to_surface(index, e2, 'entity')}?"
    nl, nl_variant, _ = render_nl(
        store, rng, "QualifierRelational", {"C": c, "P": p, "E2": e2, "K": k}, index,
        fallback=fallback, debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": answer,
        "answers": [r[0] for r in rows],
        "templates_used": {"asking": "QualifierRelational", "locating": [], "mode": None},
        "template_name": f"QualifierRelational#{nl_variant}",
        "num_hops": 1,
        "difficulty_tags": ["qualifier", "constrained_relation"],
    }


def _try_multi_hop_with_loc(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    loc: str,
    e: str,
    c: str,
    c_local: str,
    target: str,
    target_display: str,
    prop_locals: list[str],
    query_name_tpl: str | None,
    query_attr_tpl: str | None,
    label_prop: str,
    rng: random.Random,
    locating_name: str,
    num_hops: int,
    slow_query_log: list | None,
    dc: DiversityController | None = None,
    debug_stats: dict | None = None,
) -> dict | None:
    """Try QueryAttribute on the TARGET node, then on the source entity ?e.

    FIX: The original code only queried attrs on ?e (the source/start entity), but:
      - Persons in this KG have no rdfs:label => Strategy 1 always failed
      - The loc pattern is: ?e a <C> . ?e <P1> ?mid . ?mid <P2> <target>
        which constrains ?e via a path TO target — asking for ?e's own attrs
        produces the wrong semantics (it's a qualifier, not a true multi-hop question)
      
    The correct multi-hop question asks: "What is <attr> of <target> reachable from <C> via <path>?"
    i.e. SELECT ?val WHERE { ?e a <C> . ?e <P1> ?mid . ?mid <P2> <target_var> . <target_var> <attr> ?val }
    
    Strategy order:
      1. QueryAttribute on target URI directly (most reliable)
      2. QueryAttribute via unbound ?target variable (more general)
      3. QueryAttribute on source ?e (original behaviour, fallback)
    """
    loc = loc.strip()
    path_nl = " that ".join(prop_locals) + " " + target_display

    # -----------------------------------------------------------------------
    # Strategy 1: Ask an attribute of the TARGET node (the key fix)
    # -----------------------------------------------------------------------
    target_attrs = index.get_datatype_properties_for_entity(target)
    target_attrs = [
        pr for pr in target_attrs
        if pr in index.allowed_properties and is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)
    ]
    target_attrs = _filter_candidates_by_coverage(target_attrs, dc, "property")
    if target_attrs:
        k = dc.weighted_choice(rng, target_attrs, "property") if dc else rng.choice(target_attrs)
        assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
        fallback = f"What is the {whitelist_uri_to_surface(index, k, 'property')} of the {whitelist_uri_to_surface(index, target, 'entity')} linked to the {c_local} that {path_nl}?"
        nl, nl_var, _ = render_nl(
            store, rng, "MultiHopQueryAttribute",
            {"K": k, "E": target, "C": c, "PATH": path_nl}, index, fallback=fallback, debug_stats=debug_stats,
        )
        sparql = (
            f"SELECT DISTINCT ?val\n"
            f"WHERE {{\n"
            f"  {loc}\n"
            f"  <{target}> <{k}> ?val .\n"
            f"}}\nLIMIT 1"
        )
        rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
        if ok and rows and rows[0][0]:
            answer = rows[0][0]
            return {
                "question": nl,
                "sparql": sparql,
                "answer": answer,
                "answers": [r[0] for r in rows],
                "templates_used": {"asking": "QueryAttribute", "locating": [locating_name], "mode": None},
                "template_name": f"MultiHopQueryAttribute#{nl_var}",
                "num_hops": num_hops,
                "difficulty_tags": ["multi_hop", f"{num_hops}-hop"],
            }

    # -----------------------------------------------------------------------
    # Strategy 2: Unbound ?target — ask attr on an unbound target variable
    # Replaces: ?mid <P2> <target_URI>  with  ?mid <P2> ?target_var
    # Then queries: ?target_var <attr> ?val
    # This handles cases where target is not individually stored in index
    # -----------------------------------------------------------------------
    loc_unbound = loc.replace(f"<{target}>", "?target_var")
    if "?target_var" in loc_unbound and target_attrs:
        k = dc.weighted_choice(rng, target_attrs, "property") if dc else rng.choice(target_attrs)
        assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
        fallback = f"What is the {whitelist_uri_to_surface(index, k, 'property')} of the {whitelist_uri_to_surface(index, target, 'entity')} that the {c_local} {path_nl}?"
        nl, nl_var, _ = render_nl(
            store, rng, "MultiHopQueryAttribute",
            {"K": k, "E": target, "C": c, "PATH": path_nl}, index, fallback=fallback, debug_stats=debug_stats,
        )
        sparql = (
            f"SELECT DISTINCT ?val\n"
            f"WHERE {{\n"
            f"  {loc_unbound}\n"
            f"  ?target_var <{k}> ?val .\n"
            f"}}\nLIMIT 1"
        )
        rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
        if ok and rows and rows[0][0]:
            answer = rows[0][0]
            return {
                "question": nl,
                "sparql": sparql,
                "answer": answer,
                "answers": [r[0] for r in rows],
                "templates_used": {"asking": "QueryAttribute", "locating": [locating_name], "mode": None},
                "template_name": f"MultiHopQueryAttribute#{nl_var}",
                "num_hops": num_hops,
                "difficulty_tags": ["multi_hop", f"{num_hops}-hop"],
            }

    # -----------------------------------------------------------------------
    # Strategy 3 (fallback): Original behaviour — ask attr on source ?e
    # Only useful if ?e has its own datatype properties AND the KG has rdfs:labels
    # -----------------------------------------------------------------------
    # Strategy 3a: label on source entity
    if index.get_label(e):
        sparql = f"SELECT DISTINCT ?name\nWHERE {{\n  {loc}\n  ?e <{label_prop}> ?name .\n}}\nLIMIT 1"
        rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
        if ok and rows and rows[0][0]:
            answer = rows[0][0]
            fallback = f"What is the name of the {c_local} that {path_nl}?"
            nl, nl_var, _ = render_nl(
                store, rng, "MultiHopQueryAttribute",
                {"K": label_prop, "E": e, "C": c, "PATH": path_nl}, index, fallback=fallback, debug_stats=debug_stats,
            )
            return {
                "question": nl,
                "sparql": sparql,
                "answer": answer,
                "answers": [r[0] for r in rows],
                "templates_used": {"asking": "QueryName", "locating": [locating_name], "mode": None},
                "template_name": f"MultiHopQueryAttribute#{nl_var}",
                "num_hops": num_hops,
                "difficulty_tags": ["multi_hop", f"{num_hops}-hop"],
            }
    # Strategy 3b: datatype attr on source entity
    src_attrs = index.get_datatype_properties_for_entity(e)
    src_attrs = [
        pr for pr in src_attrs
        if pr in index.allowed_properties and is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)
    ]
    if not src_attrs:
        return None
    k = dc.weighted_choice(rng, src_attrs, "property") if dc else rng.choice(src_attrs)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    sparql = f"SELECT DISTINCT ?val\nWHERE {{\n  {loc}\n  ?e <{k}> ?val .\n}}\nLIMIT 1"
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
    if ok and rows and rows[0][0]:
        answer = rows[0][0]
        fallback = f"What is the {whitelist_uri_to_surface(index, k, 'property')} of the {c_local} that {path_nl}?"
        nl, nl_var, _ = render_nl(
            store, rng, "MultiHopQueryAttribute",
            {"K": k, "E": e, "C": c, "PATH": path_nl}, index, fallback=fallback, debug_stats=debug_stats,
        )
        return {
            "question": nl,
            "sparql": sparql,
            "answer": answer,
            "answers": [r[0] for r in rows],
            "templates_used": {"asking": "QueryAttribute", "locating": [locating_name], "mode": None},
            "template_name": f"MultiHopQueryAttribute#{nl_var}",
            "num_hops": num_hops,
            "difficulty_tags": ["multi_hop", f"{num_hops}-hop"],
        }

    return None


def _multihop_variant_queryattribute_target(
    g: Graph,
    index: KGIndex,
    path_ctx: dict,
    rng: random.Random,
    slow_query_log: list | None,
    dc: DiversityController | None,
) -> dict | None:
    """Variant A: QueryAttribute on target (bound). Same as Strategy 1 in _try_multi_hop_with_loc."""
    loc = path_ctx["loc"].strip()
    target = path_ctx["target"]
    target_attrs = index.get_datatype_properties_for_entity(target)
    target_attrs = [
        pr for pr in target_attrs
        if pr in index.allowed_properties and is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)
    ]
    if not target_attrs:
        return None
    k = dc.weighted_choice(rng, target_attrs, "property") if dc else rng.choice(target_attrs)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    path_nl = path_ctx.get("path_nl") or (" that ".join(path_ctx["prop_locals"]) + " " + path_ctx["target_display"])
    store = path_ctx.get("store")
    rng_p = path_ctx.get("rng", rng)
    debug_stats = path_ctx.get("debug_stats")
    fallback = f"What is the {whitelist_uri_to_surface(index, k, 'property')} of the {whitelist_uri_to_surface(index, target, 'entity')} linked to the {path_ctx['c_local']} that {path_nl}?"
    nl, nl_var, _ = render_nl(
        store, rng_p, "MultiHopQueryAttribute",
        {"K": k, "E": target, "C": path_ctx["c"], "PATH": path_nl}, index, fallback=fallback, debug_stats=debug_stats,
    )
    sparql = (
        f"SELECT DISTINCT ?val\nWHERE {{\n  {loc}\n  <{target}> <{k}> ?val .\n}}\nLIMIT 1"
    )
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
    if not ok or not rows or not rows[0][0]:
        return None
    return {
        "question": nl,
        "sparql": sparql,
        "answer": str(rows[0][0]),
        "answers": [str(r[0]) for r in rows],
        "templates_used": {"asking": "QueryAttribute", "locating": [path_ctx["locating_name"]], "mode": None},
        "template_name": f"MultiHopQueryAttribute#{nl_var}",
        "num_hops": path_ctx["num_hops"],
        "difficulty_tags": ["multi_hop", f"{path_ctx['num_hops']}-hop", "query_attribute_target"],
    }


def _multihop_variant_verify_target(
    g: Graph,
    index: KGIndex,
    path_ctx: dict,
    rng: random.Random,
    slow_query_log: list | None,
    dc: DiversityController | None,
) -> dict | None:
    """Variant B: Verify on target attribute (ASK + FILTER). Pick existing literal from KG."""
    loc = path_ctx["loc"].strip()
    target = path_ctx["target"]
    target_attrs = index.get_datatype_properties_for_entity(target)
    target_attrs = [
        pr for pr in target_attrs
        if pr in index.allowed_properties and is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)
    ]
    if not target_attrs:
        return None
    k = dc.weighted_choice(rng, target_attrs, "property") if dc else rng.choice(target_attrs)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    expected_val = index.get_value_for_attr(target, k)
    if expected_val is None:
        return None
    filter_clause = build_verify_filter("?val", expected_val, op="=")
    sparql = f"ASK WHERE {{\n  {loc}\n  <{target}> <{k}> ?val .\n  {filter_clause}\n}}"
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
    if not ok or not rows:
        return None
    yes_no = "yes" if (rows and rows[0][0] == "true") else "no"
    path_nl = path_ctx.get("path_nl") or (" that ".join(path_ctx["prop_locals"]) + " " + path_ctx["target_display"])
    store = path_ctx.get("store")
    rng_p = path_ctx.get("rng", rng)
    debug_stats = path_ctx.get("debug_stats")
    fallback = f"Is the {whitelist_uri_to_surface(index, k, 'property')} of the {whitelist_uri_to_surface(index, target, 'entity')} linked to the {path_ctx['c_local']} that {path_nl} equal to {expected_val}?"
    nl, nl_var, _ = render_nl(
        store, rng_p, "MultiHopVerify",
        {"K": k, "E": target, "C": path_ctx["c"], "PATH": path_nl, "V": str(expected_val)}, index, fallback=fallback, debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": yes_no,
        "answers": [yes_no],
        "templates_used": {"asking": "Verify", "locating": [path_ctx["locating_name"]], "mode": None},
        "template_name": f"MultiHopVerify#{nl_var}",
        "num_hops": path_ctx["num_hops"],
        "difficulty_tags": ["multi_hop", f"{path_ctx['num_hops']}-hop", "verify_target"],
    }


def _multihop_variant_count_targets(
    g: Graph,
    index: KGIndex,
    path_ctx: dict,
    rng: random.Random,
    slow_query_log: list | None,
    dc: DiversityController | None,
) -> dict | None:
    """Variant C: Count targets reachable by the path (COUNT DISTINCT ?target_var)."""
    loc_unbound = path_ctx.get("loc_unbound")
    if not loc_unbound or "?target_var" not in loc_unbound:
        return None
    sparql = (
        f"SELECT (COUNT(DISTINCT ?target_var) AS ?count)\nWHERE {{\n  {loc_unbound.strip()}\n}}"
    )
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=False, slow_query_log=slow_query_log)
    if not ok or not rows:
        return None
    count_val = rows[0][0] if rows else "0"
    if not ALLOW_ZERO_COUNT and count_val == "0":
        return None
    path_nl = path_ctx.get("path_nl") or (" that ".join(path_ctx["prop_locals"]) + " " + path_ctx["target_display"])
    store = path_ctx.get("store")
    rng_p = path_ctx.get("rng", rng)
    debug_stats = path_ctx.get("debug_stats")
    fallback = f"How many targets are reachable from the {path_ctx['c_local']} that {path_nl}?"
    nl, nl_var, _ = render_nl(
        store, rng_p, "MultiHopCount", {"C": path_ctx["c"], "PATH": path_nl}, index, fallback=fallback, debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": str(count_val),
        "answers": [str(count_val)],
        "templates_used": {"asking": "Count", "locating": [path_ctx["locating_name"]], "mode": None},
        "template_name": f"MultiHopCount#{nl_var}",
        "num_hops": path_ctx["num_hops"],
        "difficulty_tags": ["multi_hop", f"{path_ctx['num_hops']}-hop", "count_targets"],
    }


def _multihop_variant_compare_targets(
    g: Graph,
    index: KGIndex,
    path_ctx: dict,
    rng: random.Random,
    slow_query_log: list | None,
    dc: DiversityController | None,
) -> dict | None:
    """Variant D: Comparison on numeric/date attribute of target (ORDER BY DESC/ASC LIMIT 1). Uses largest/smallest at random."""
    loc_unbound = path_ctx.get("loc_unbound")
    if not loc_unbound or "?target_var" not in loc_unbound:
        return None
    target = path_ctx["target"]
    target_attrs = index.get_datatype_properties_for_entity(target)
    numeric_attrs = [
        pr for pr in target_attrs
        if pr in index.allowed_properties
        and index.is_numeric_or_date_attr(pr)
        and is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)
    ]
    if not numeric_attrs:
        return None
    k = dc.weighted_choice(rng, numeric_attrs, "property") if dc else rng.choice(numeric_attrs)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    select_among_variant = rng.choice([0, 1])
    order_dir = "DESC" if select_among_variant == 0 else "ASC"
    sparql = (
        f"SELECT DISTINCT ?target_var ?val\n"
        f"WHERE {{\n  {loc_unbound.strip()}\n  ?target_var <{k}> ?val .\n}}\n"
        f"ORDER BY {order_dir}(?val)\nLIMIT 1"
    )
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=False, slow_query_log=slow_query_log)
    if not ok or not rows:
        return None
    target_uri = rows[0][0]
    answer = whitelist_uri_to_surface(index, str(target_uri), "entity") if target_uri else ""
    if not answer:
        return None
    path_nl = path_ctx.get("path_nl") or (" that ".join(path_ctx["prop_locals"]) + " " + path_ctx["target_display"])
    store = path_ctx.get("store")
    rng_p = path_ctx.get("rng", rng)
    debug_stats = path_ctx.get("debug_stats")
    extent = "largest" if select_among_variant == 0 else "smallest"
    fallback = f"Among targets reachable from the {path_ctx['c_local']} that {path_nl}, which one has the {extent} {whitelist_uri_to_surface(index, k, 'property')}?"
    nl, nl_var, _ = render_nl(
        store, rng_p, "MultiHopSelectAmong", {"C": path_ctx["c"], "K": k, "PATH": path_nl}, index,
        variant=select_among_variant, fallback=fallback, debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": answer,
        "answers": [answer],
        "templates_used": {"asking": "SelectAmong", "locating": [path_ctx["locating_name"]], "mode": None},
        "template_name": f"MultiHopSelectAmong#{nl_var}",
        "num_hops": path_ctx["num_hops"],
        "difficulty_tags": ["multi_hop", f"{path_ctx['num_hops']}-hop", "compare_targets"],
    }


def generate_from_path_variants(
    g: Graph,
    index: KGIndex,
    path_ctx: dict,
    rng: random.Random,
    slow_query_log: list | None,
    dc: DiversityController | None,
    variant_stats: dict,
    variant_fail_reasons: dict,
) -> tuple[dict | None, str | None]:
    """Try multiple multi-hop ask variants for the same path; return (rec, variant_name) or (None, None)."""
    variants = [
        ("QueryAttribute", _multihop_variant_queryattribute_target),
        ("Verify", _multihop_variant_verify_target),
        ("Count", _multihop_variant_count_targets),
        ("SelectAmong", _multihop_variant_compare_targets),
    ]
    rng.shuffle(variants)
    for variant_name, fn in variants:
        try:
            rec = fn(g, index, path_ctx, rng, slow_query_log, dc)
        except Exception:
            variant_fail_reasons["exception"] = variant_fail_reasons.get("exception", 0) + 1
            continue
        if rec is not None:
            variant_stats[variant_name] = variant_stats.get(variant_name, 0) + 1
            return rec, variant_name
        variant_fail_reasons[f"{variant_name}_none"] = variant_fail_reasons.get(f"{variant_name}_none", 0) + 1
    return None, None


def try_generate_multi_hop(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
    variant_stats: dict | None = None,
    variant_fail_reasons: dict | None = None,
    three_hop_only: bool = False,
    debug_stats: dict | None = None,
    fail_reason: list | None = None,
) -> dict | None:
    """Generate a 2-hop or 3-hop question. Tries path variants (QueryAttribute, Verify, Count, SelectAmong) first, then falls back to _try_multi_hop_with_loc. If three_hop_only=True, skip 2-hop and only try 3-hop."""
    label_prop = index.label_prop or str(RDFS.label)
    query_name_tpl = store.get_asking_query("QueryName", 0)
    query_attr_tpl = store.get_asking_query("QueryAttribute", 0)
    loc_tpl_2 = store.get_locating_where("MultiHop2", 0)
    loc_tpl_3 = store.get_locating_where("MultiHop3", 0)
    use_variant_stats = variant_stats is not None
    if variant_stats is None:
        variant_stats = defaultdict(int)
    if variant_fail_reasons is None:
        variant_fail_reasons = defaultdict(int)

    def make_path_ctx(loc: str, e: str, c: str, c_local: str, target: str, target_display: str, prop_locals: list, locating_name: str, num_hops: int, store: TemplateStore, rng: random.Random, debug_stats: dict | None) -> dict:
        loc_unbound = loc.replace(f"<{target}>", "?target_var")
        path_nl = " that ".join(prop_locals) + " " + target_display
        return {
            "loc": loc,
            "loc_unbound": loc_unbound,
            "e": e,
            "c": c,
            "c_local": c_local,
            "target": target,
            "target_display": target_display,
            "path_nl": path_nl,
            "prop_locals": prop_locals,
            "locating_name": locating_name,
            "num_hops": num_hops,
            "store": store,
            "rng": rng,
            "debug_stats": debug_stats,
        }

    # 2-hop: MultiHop2 (skipped when three_hop_only=True)
    if not three_hop_only and loc_tpl_2 and len(index.two_hop_patterns) >= 5:
        patterns = [
            (e, p1, mid, p2, target)
            for e, p1, mid, p2, target in index.two_hop_patterns
            if not is_technical_uri(p1)
            and not is_technical_uri(p2)
            and not is_technical_uri(target)
            and any(
                is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE) and is_allowed_property(pr)
                for pr in index.get_datatype_properties_for_entity(target)
            )
        ]
        rng.shuffle(patterns)
        max_tries = min(300, len(patterns))
        for i in range(max_tries):
            e, p1, mid, p2, target = patterns[i]
            cls_list = [
                c for c in index.instances_by_class
                if e in index.instances_by_class.get(c, []) and not is_technical_uri(c) and is_allowed_class(c) and not is_excluded_class(c)
            ]
            cls_list = _filter_candidates_by_coverage(cls_list, dc, "class")
            if not cls_list:
                continue
            c = dc.weighted_choice(rng, cls_list, "class") if dc else rng.choice(cls_list)
            if not is_allowed_property(p1) or not is_allowed_property(p2):
                continue
            loc = replace_placeholders(
                loc_tpl_2,
                {"C": f"<{c}>", "P1": f"<{p1}>", "P2": f"<{p2}>", "E": f"<{target}>"},
            )
            target_display = whitelist_uri_to_surface(index, target, "entity")
            c_local = whitelist_uri_to_surface(index, c, "class")
            p1_local = whitelist_uri_to_surface(index, p1, "property")
            p2_local = whitelist_uri_to_surface(index, p2, "property")
            mid_local = whitelist_uri_to_surface(index, mid, "entity")
            prop_locals = [f"{p1_local} {mid_local} that {p2_local}"]
            path_ctx = make_path_ctx(loc, e, c, c_local, target, target_display, prop_locals, "MultiHop2", 2, store, rng, debug_stats)
            rec, _ = generate_from_path_variants(g, index, path_ctx, rng, slow_query_log, dc, variant_stats, variant_fail_reasons)
            if rec is not None:
                return rec
            rec = _try_multi_hop_with_loc(
                g, index, store, loc, e, c, c_local, target, target_display,
                prop_locals, query_name_tpl, query_attr_tpl, label_prop, rng,
                "MultiHop2", 2, slow_query_log, dc, debug_stats,
            )
            if rec:
                return rec

    # 3-hop: MultiHop3
    if loc_tpl_3 and len(index.three_hop_patterns) >= 5:
        patterns = [
            (e, p1, m1, p2, m2, p3, target)
            for e, p1, m1, p2, m2, p3, target in index.three_hop_patterns
            if not is_technical_uri(p1)
            and not is_technical_uri(p2)
            and not is_technical_uri(p3)
            and not is_technical_uri(target)
            and any(
                is_valid_property_candidate(pr, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE) and is_allowed_property(pr)
                for pr in index.get_datatype_properties_for_entity(target)
            )
        ]
        rng.shuffle(patterns)
        max_tries = min(150, len(patterns))
        for i in range(max_tries):
            e, p1, m1, p2, m2, p3, target = patterns[i]
            cls_list = [
                c for c in index.instances_by_class
                if e in index.instances_by_class.get(c, []) and not is_technical_uri(c) and is_allowed_class(c) and not is_excluded_class(c)
            ]
            cls_list = _filter_candidates_by_coverage(cls_list, dc, "class")
            if not cls_list:
                continue
            c = dc.weighted_choice(rng, cls_list, "class") if dc else rng.choice(cls_list)
            if not all(is_allowed_property(px) for px in (p1, p2, p3)):
                continue
            loc = replace_placeholders(
                loc_tpl_3,
                {"C": f"<{c}>", "P1": f"<{p1}>", "P2": f"<{p2}>", "P3": f"<{p3}>", "E": f"<{target}>"},
            )
            target_display = whitelist_uri_to_surface(index, target, "entity")
            c_local = whitelist_uri_to_surface(index, c, "class")
            p1_l = whitelist_uri_to_surface(index, p1, "property")
            p2_l = whitelist_uri_to_surface(index, p2, "property")
            p3_l = whitelist_uri_to_surface(index, p3, "property")
            m1_l = whitelist_uri_to_surface(index, m1, "entity")
            m2_l = whitelist_uri_to_surface(index, m2, "entity")
            prop_locals = [f"{p1_l} {m1_l} that {p2_l} {m2_l} that {p3_l}"]
            path_ctx = make_path_ctx(loc, e, c, c_local, target, target_display, prop_locals, "MultiHop3", 3, store, rng, debug_stats)
            rec, _ = generate_from_path_variants(g, index, path_ctx, rng, slow_query_log, dc, variant_stats, variant_fail_reasons)
            if rec is not None:
                return rec
            rec = _try_multi_hop_with_loc(
                g, index, store, loc, e, c, c_local, target, target_display,
                prop_locals, query_name_tpl, query_attr_tpl, label_prop, rng,
                "MultiHop3", 3, slow_query_log, dc, debug_stats,
            )
            if rec:
                return rec

    return None


def try_generate_comparison(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
    debug_stats: dict | None = None,
    fail_reason: list | None = None,
) -> dict | None:
    classes = get_whitelisted_classes(index)
    classes = _filter_candidates_by_coverage(classes, dc, "class")
    if not classes:
        if fail_reason is not None:
            fail_reason.append("no_candidate_class")
        return None
    c = dc.weighted_choice(rng, classes, "class") if dc else rng.choice(classes)
    entities = index.get_entities_for_class(c)
    numeric_attrs = [
        p for e in entities[:20]
        for p in index.get_datatype_properties_for_entity(e)
        if p in index.allowed_properties and index.is_numeric_or_date_attr(p) and is_valid_property_candidate(p, None, "literal", index, allow_metadata=False, min_usage=MIN_PROP_USAGE)
    ]
    numeric_attrs = _filter_candidates_by_coverage(list(set(numeric_attrs)), dc, "property")
    if not numeric_attrs:
        if fail_reason is not None:
            fail_reason.append("no_candidate_property")
        return None
    k = dc.weighted_choice(rng, numeric_attrs, "property") if dc else rng.choice(numeric_attrs)
    assert k in index.allowed_properties, f"sampled property {k!r} not in whitelist"
    select_among_variant = rng.choice([0, 1])
    ask_tpl = store.get_asking_query("SelectAmong", select_among_variant)
    if not ask_tpl:
        return None
    loc, _ = store.get_locating_where_random("ConceptName", rng)
    if not loc:
        return None
    loc = replace_placeholders(loc, {"C": f"<{c}>"})
    sparql = re.sub(
        r"#\s*LOCATING_SNIPPET\s*\n\s*\?e\s+<K>\s*\?val\s*\.",
        loc.strip() + "\n            ?e <K> ?val .",
        ask_tpl,
    )
    sparql = replace_placeholders(sparql, {"K": f"<{k}>"})
    if has_unreplaced_placeholders(sparql):
        return None
    rows, ok = build_and_execute(g, sparql, allow_multi_answer=False, slow_query_log=slow_query_log)
    if not ok or not rows:
        return None
    e_uri = rows[0][0]
    label = whitelist_uri_to_surface(index, e_uri, "entity")
    fallback = f"Among {whitelist_uri_to_surface(index, c, 'class')}, which one has the {'largest' if select_among_variant == 0 else 'smallest'} {whitelist_uri_to_surface(index, k, 'property')}?"
    nl, nl_variant, _ = render_nl(
        store, rng, "SelectAmong", {"C": c, "E": c, "K": k}, index,
        variant=select_among_variant, fallback=fallback, debug_stats=debug_stats,
    )
    return {
        "question": nl,
        "sparql": sparql,
        "answer": label,
        "answers": [label],
        "templates_used": {"asking": "SelectAmong", "locating": ["ConceptName"], "mode": None},
        "template_name": f"SelectAmong#{nl_variant}",
        "num_hops": 1,
        "difficulty_tags": ["comparison", "aggregation"],
    }


def try_generate_logical(
    g: Graph,
    index: KGIndex,
    store: TemplateStore,
    rng: random.Random,
    slow_query_log: list | None = None,
    dc: DiversityController | None = None,
    subclass_closure: dict[str, set[str]] | None = None,
    debug_stats: dict | None = None,
    fail_reason: list | None = None,
) -> dict | None:
    classes = get_whitelisted_classes(index)
    classes = _filter_candidates_by_coverage(classes, dc, "class")
    subclass_closure = subclass_closure or {}
    overlap_pairs = []
    for i, c1 in enumerate(classes):
        set1 = set(index.get_entities_for_class(c1))
        if len(set1) < 2:
            continue
        for c2 in classes[i + 1 :]:
            if not is_valid_intersection(c1, c2, subclass_closure):
                continue
            set2 = set(index.get_entities_for_class(c2))
            if set1 & set2:
                overlap_pairs.append((c1, c2))
    if overlap_pairs:
        pair = dc.weighted_choice_pairs(rng, overlap_pairs, "class") if dc else rng.choice(overlap_pairs)
        c1, c2 = pair
        loc = f"?e a <{c1}> .\n            ?e a <{c2}> ."
        ask_tpl, _ = store.get_asking_query_random("Count", rng)
        if ask_tpl:
            sparql = re.sub(
                r"#\s*LOCATING_SNIPPET\s*\n\s*\?e\s+a\s+<C>\s*\.",
                loc,
                ask_tpl,
            )
            sparql = replace_placeholders(sparql, {"C": f"<{c1}>"})
            if not has_unreplaced_placeholders(sparql):
                if sparql.count("?e a <") < 2:
                    return None
                rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
                if ok and rows:
                    fallback = f"How many entities are both {whitelist_uri_to_surface(index, c1, 'class')} and {whitelist_uri_to_surface(index, c2, 'class')}?"
                    nl, nl_variant, _ = render_nl(
                        store, rng, "LogicalIntersection", {"C": c1, "C2": c2}, index,
                        fallback=fallback, debug_stats=debug_stats,
                    )
                    return {
                        "question": nl,
                        "sparql": sparql,
                        "answer": rows[0][0],
                        "answers": [rows[0][0]],
                        "templates_used": {"asking": "Count", "locating": ["Intersection"], "mode": "AND"},
                        "template_name": f"LogicalIntersection#{nl_variant}",
                        "num_hops": 1,
                        "difficulty_tags": ["logical", "intersection"],
                    }
    if len(classes) >= 2:
        if dc:
            c1 = dc.weighted_choice(rng, classes, "class")
            c2 = dc.weighted_choice(rng, [x for x in classes if x != c1], "class")
        else:
            c1, c2 = rng.sample(classes, 2)
        loc, _ = store.get_locating_where_random("Union", rng)
        if loc:
            loc = replace_placeholders(loc, {"C": f"<{c1}>", "C2": f"<{c2}>"})
            ask_tpl, _ = store.get_asking_query_random("Count", rng)
            if ask_tpl:
                sparql = re.sub(
                    r"#\s*LOCATING_SNIPPET\s*\n\s*\?e\s+a\s+<C>\s*\.",
                    loc,
                    ask_tpl,
                )
                sparql = replace_placeholders(sparql, {"C": f"<{c1}>"})
                if not has_unreplaced_placeholders(sparql):
                    rows, ok = build_and_execute(g, sparql, allow_multi_answer=True, slow_query_log=slow_query_log)
                    if ok and rows:
                        fallback = f"How many entities are either {whitelist_uri_to_surface(index, c1, 'class')} or {whitelist_uri_to_surface(index, c2, 'class')}?"
                        nl, nl_variant, _ = render_nl(
                            store, rng, "LogicalUnion", {"C": c1, "C2": c2}, index,
                            fallback=fallback, debug_stats=debug_stats,
                        )
                        return {
                            "question": nl,
                            "sparql": sparql,
                            "answer": rows[0][0],
                            "answers": [rows[0][0]],
                            "templates_used": {"asking": "Count", "locating": ["Union"], "mode": "OR"},
                            "template_name": f"LogicalUnion#{nl_variant}",
                            "num_hops": 1,
                            "difficulty_tags": ["logical", "union"],
                        }
    if fail_reason is not None:
        fail_reason.append("incompatible_range")
    return None


# -----------------------------------------------------------------------------
# Main generator loop
# -----------------------------------------------------------------------------
def compute_quotas(total: int, distribution: dict[str, float | int]) -> dict[str, int]:
    quotas = {}
    for name, val in distribution.items():
        if isinstance(val, float):
            quotas[name] = max(0, round(total * val))
        else:
            quotas[name] = max(0, int(val))
    return quotas


def balanced_target_counts(dataset_size: int) -> dict[str, int]:
    """From BALANCED_TYPE_PERCENTAGES: integer targets that sum exactly to dataset_size."""
    raw = {t: max(0, int(round(pct * dataset_size))) for t, pct in BALANCED_TYPE_PERCENTAGES.items()}
    s = sum(raw.values())
    diff = dataset_size - s
    if diff == 0:
        return raw
    # Assign leftover to types with positive target only (never verify or zero-quota)
    adjust = sorted(
        [t for t in raw.keys() if raw[t] > 0],
        key=lambda t: (-raw[t], t),
    )
    if not adjust:
        adjust = list(raw.keys())
    for i in range(abs(diff)):
        t = adjust[i % len(adjust)]
        if diff > 0:
            raw[t] += 1
        else:
            raw[t] = max(0, raw[t] - 1)
    return raw


class QuotaManager:
    """Enforce type and multi-hop quotas using percentages (no fixed counts)."""

    def __init__(self, dataset_size: int, seed: int = 42):
        self.dataset_size = dataset_size
        self.rng = random.Random(seed)
        self.target_by_type = balanced_target_counts(dataset_size)
        self.target_multihop = max(0, int(round(MULTIHOP_PCT * dataset_size)))
        self.count_by_type: dict[str, int] = defaultdict(int)
        self.count_multihop = 0
        self.multihop_types = ("multi_hop",)

    def remaining(self, type_name: str) -> int:
        return max(0, self.target_by_type.get(type_name, 0) - self.count_by_type[type_name])

    def need_multihop(self) -> bool:
        return self.count_multihop < self.target_multihop

    def can_accept(self, type_name: str, is_multihop: bool) -> bool:
        if self.count_by_type[type_name] >= self.target_by_type.get(type_name, 0):
            return False
        if is_multihop:
            return True
        if self.need_multihop():
            return False
        return True

    def pick_required_request(self) -> tuple[str, bool]:
        """(required_type, require_multihop). Pick type weighted by remaining; require_multihop while quota not met. Never returns 'verify'."""
        require_multihop = self.need_multihop()
        types_with_gap = [(t, self.remaining(t)) for t in self.target_by_type if t != "verify" and self.remaining(t) > 0]
        if not types_with_gap:
            non_verify = [t for t in self.target_by_type if t != "verify"]
            return (non_verify[0], False) if non_verify else (list(self.target_by_type.keys())[0], False)
        total = sum(r for _, r in types_with_gap)
        r = self.rng.randint(1, max(1, total))
        for t, rem in types_with_gap:
            r -= rem
            if r <= 0:
                return t, require_multihop
        return types_with_gap[-1][0], require_multihop

    def record(self, type_name: str, num_hops: int) -> None:
        self.count_by_type[type_name] += 1
        if num_hops >= 2:
            self.count_multihop += 1


MAX_ATTEMPTS_PER_ITEM = 80
MAX_GLOBAL_ATTEMPTS_FACTOR = 3  # max slots * this before raising

# Fast-mode distribution: skip multi_hop and logical (slow generators). No zero_shot (handled at split time).
FAST_TARGET_DISTRIBUTION = {
    "count": 0.278,
    "verify": 0.278,
    "qualifier": 0.222,
    "comparison": 0.222,
}


def run_generator(
    total_questions: int,
    target_distribution: dict[str, float | int] | None = None,
    rdf_path: Path | None = None,
    templates_path: Path | None = None,
    output_path: Path | None = None,
    allow_multi_answer: bool = True,
    max_attempts_per_type: int = MAX_ATTEMPTS_PER_TYPE,
    seed: int = 42,
    fast: bool = False,
    # Diversity controls (optional overrides)
    cap_per_signature: int = CAP_PER_SIGNATURE,
    window_size_recent: int = WINDOW_SIZE_RECENT,
    max_entity_reuse_recent: int = MAX_ENTITY_REUSE_RECENT,
    max_property_reuse_recent: int = MAX_PROPERTY_REUSE_RECENT,
    coverage_targets: dict[str, int] | None = None,
    enable_anti_popularity: bool = ENABLE_ANTI_POPULARITY,
    debug_templates: bool = False,
) -> dict:
    rdf_path = rdf_path or RDF_PATH
    templates_path = templates_path or TEMPLATES_PATH
    if fast:
        target_distribution = target_distribution or FAST_TARGET_DISTRIBUTION
        max_attempts_per_type = min(max_attempts_per_type, 10)
    else:
        target_distribution = target_distribution or DEFAULT_TARGET_DISTRIBUTION
    output_path = output_path or PROJECT_ROOT / "kgqa_dataset.jsonl"

    # Resume: load existing file to skip duplicates and know how many to add
    existing_count = 0
    seen_queries: set[str] = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec_ex = json.loads(line)
                    nq = normalize_query(rec_ex.get("sparql") or "")
                    if nq:
                        seen_queries.add(nq)
                    existing_count += 1
                except (json.JSONDecodeError, KeyError):
                    pass
        print(f"Resume: found {existing_count} existing records in {output_path.name}; will add up to {total_questions - existing_count} more.")
    run_target = max(0, total_questions - existing_count)
    if run_target == 0:
        return {
            "total_generated": existing_count,
            "dataset_size": total_questions,
            "target_quotas": {},
            "per_type_count": {},
            "missing_per_type": {},
            "failed_attempts_per_type": {},
            "failed_by_template_group": {},
            "rejection_stats": {},
            "diversity_rejections": {},
            "diversity_stats": {},
            "average_hops_per_type": {},
            "slow_queries_skipped": 0,
            "output_path": str(output_path),
            "failure_by_type_reason": {},
            "signature_usage": {},
        }

    rng = random.Random(seed)
    use_balanced = not fast and (target_distribution is None or target_distribution is DEFAULT_TARGET_DISTRIBUTION)
    if use_balanced:
        quotas = balanced_target_counts(run_target)
        target_total = run_target
    else:
        quotas = compute_quotas(run_target, target_distribution)
        target_total = sum(quotas.values())
    remaining = dict(quotas)
    accepted_this_run = 0
    next_id = existing_count + 1
    failed_by_type = defaultdict(int)
    nl_sig_counts: dict[str, int] = {}

    failed_by_template_group = defaultdict(int)
    hops_by_type = defaultdict(list)
    rejection_stats: dict[str, int] = defaultdict(int)
    log_reject = logging.getLogger(__name__).debug

    if not rdf_path.exists():
        raise FileNotFoundError(f"RDF file not found: {rdf_path}")
    phase_times: list[tuple[str, float]] = []
    t0 = time.time()
    print("Loading RDF graph...")
    g = load_rdf(rdf_path)
    phase_times.append(("load_rdf", time.time() - t0))
    print(f"Loaded RDF in {phase_times[-1][1]:.2f}s")
    t0 = time.time()
    print("Building KG index (classes, properties, 2-hop)...")
    index = KGIndex(g, fast=fast)
    phase_times.append(("build_index", time.time() - t0))
    print(f"Built KG index in {phase_times[-1][1]:.2f}s")
    print_time_duration_whitelist_validation(g)
    t0 = time.time()
    print("Building subclass closure (TBox)...")
    subclass_closure = build_subclass_closure(g)
    phase_times.append(("subclass_closure", time.time() - t0))
    print(f"Built subclass closure in {phase_times[-1][1]:.2f}s")
    t0 = time.time()
    print("Loading templates...")
    raw_templates = load_templates(templates_path)
    store = TemplateStore(raw_templates)
    phase_times.append(("load_templates", time.time() - t0))
    print(f"Loaded templates in {phase_times[-1][1]:.2f}s")
    if fast:
        print("(Fast mode: lighter index, no multi_hop/logical)")
    if use_balanced:
        print(f"Target: {target_total} questions. Balanced generation (verify disabled; multi-hop 20%).")
    else:
        print(f"Target: {target_total} questions. Quota-first generation (shuffled types)...")

    out_file = open(output_path, "a", encoding="utf-8")
    start_time = time.time()
    gen_start = time.time()
    multihop_count = 0

    def stream_write_accepted(r: dict, acc_count: int) -> None:
        out_file.write(json.dumps(r, ensure_ascii=False) + "\n")
        out_file.flush()
        if acc_count % FSYNC_EVERY_N == 0:
            os.fsync(out_file.fileno())
        if acc_count % PROGRESS_EVERY_N == 0:
            elapsed = time.time() - start_time
            rate = (acc_count / (elapsed / 60.0)) if elapsed > 0 else 0.0
            print(
                f"  [progress] accepted={acc_count} | rejections={dict(rejection_stats)} | elapsed={elapsed:.1f}s | rate={rate:.1f}/min",
                flush=True,
            )

    slow_query_log: list = []
    achieved: dict[str, int] = {t: 0 for t in quotas}
    # Track which whitelist classes/properties appear in accepted questions (for coverage fill)
    accepted_class_localnames: set[str] = set()
    accepted_property_localnames: set[str] = set()

    # Coverage: ensure every whitelist property can appear at least once; "other" gets the rest
    if coverage_targets is None:
        coverage_targets = {p: 1 for p in ALLOWED_PROPERTY_LOCALNAMES}
        coverage_targets["other"] = max(100, target_total)
    else:
        coverage_targets = dict(coverage_targets)

    # Diversity controller: signature cap, recent reuse, coverage buckets
    dc = DiversityController(
        cap_per_signature=cap_per_signature,
        window_size_recent=window_size_recent,
        max_entity_reuse_recent=max_entity_reuse_recent,
        max_property_reuse_recent=max_property_reuse_recent,
        coverage_targets=coverage_targets,
        enable_anti_popularity=enable_anti_popularity,
        # class_weight_map defaults to PRIORITY_CLASS_WEIGHTS inside DiversityController;
        # pass None here so it can be configured centrally.
        class_weight_map=None,
    )
    diversity_rejections: dict[str, int] = defaultdict(int)
    debug_template_stats: dict = {} if debug_templates else {}
    failure_by_type_reason: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    fail_reason_holder: list = []

    def _gen_qualifier():
        fail_reason_holder.clear()
        out = try_generate_qualifier_literal(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder)
        if out is not None:
            return out
        fail_reason_holder.clear()
        return try_generate_qualifier_relational(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder)

    type_generators = {
        "count": lambda: try_generate_count(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder),
        "aggregation": lambda: try_generate_count(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder),
        "qualifier": _gen_qualifier,
        "multi_hop": lambda: try_generate_multi_hop(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder),
        "comparison": lambda: try_generate_comparison(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder),
        "logical": lambda: try_generate_logical(g, index, store, rng, slow_query_log, dc, subclass_closure=subclass_closure, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder),
    }

    # Balanced mode: (required_type -> list of (generator, actual_type)); only existing templates.
    multihop_variant_stats: dict[str, int] = defaultdict(int)
    multihop_variant_fail_reasons: dict[str, int] = defaultdict(int)

    def _gen_qualifier_relational():
        fail_reason_holder.clear()
        return try_generate_qualifier_relational(g, index, store, rng, slow_query_log, dc, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder)

    def _gen_multi_hop():
        return try_generate_multi_hop(g, index, store, rng, slow_query_log, dc, multihop_variant_stats, multihop_variant_fail_reasons, debug_stats=debug_template_stats or None, fail_reason=fail_reason_holder)

    # verify excluded; logical added for 15% quota
    balanced_generators: dict[str, list[tuple[Any, str]]] = {
        "qualifier": [(_gen_qualifier_relational, "qualifier")],
        "constrained_attribute": [(lambda: try_generate_qualifier_literal(g, index, store, rng, slow_query_log, dc, fail_reason=fail_reason_holder), "constrained_attribute")],
        "aggregation": [(lambda: try_generate_count(g, index, store, rng, slow_query_log, dc, fail_reason=fail_reason_holder), "aggregation")],
        "comparison": [(lambda: try_generate_comparison(g, index, store, rng, slow_query_log, dc, fail_reason=fail_reason_holder), "comparison")],
        "multi_hop": [(_gen_multi_hop, "multi_hop")],
        "logical": [(lambda: try_generate_logical(g, index, store, rng, slow_query_log, dc, subclass_closure=subclass_closure, fail_reason=fail_reason_holder), "logical")],
    }

    def try_fill_slots(qty: int, type_name: str, apply_diversity: bool = True) -> int:
        """Generate up to qty questions of type_name; return number actually generated.
        When apply_diversity is False (e.g. during redistribution), diversity checks are skipped so generation can complete."""
        nonlocal accepted_this_run, next_id, multihop_count, accepted_class_localnames, accepted_property_localnames
        gen = type_generators.get(type_name)
        if not gen:
            return 0
        max_attempts = qty * MAX_ATTEMPTS_PER_QUESTION
        filled = 0
        attempt = 0
        while filled < qty and attempt < max_attempts:
            attempt += 1
            fail_reason_holder.clear()
            try:
                rec = gen()
            except Exception:
                rec = None
            if rec is not None and rec.get("type") == "verify":
                rec = None  # safety: reject any verify record
            if rec is None:
                failed_by_type[type_name] += 1
                r = fail_reason_holder[0] if fail_reason_holder else "generator_returned_none"
                failure_by_type_reason[type_name][r] += 1
                continue
            cleaned_nl, postprocess_reason = postprocess_question(rec["question"])
            if postprocess_reason:
                failed_by_type[type_name] += 1
                rejection_stats[postprocess_reason] += 1
                failure_by_type_reason[type_name][postprocess_reason] += 1
                log_reject("Reject %s: %s", type_name, postprocess_reason)
                continue
            rec["question"] = cleaned_nl
            if not is_valid_instantiation(rec.get("sparql", ""), cleaned_nl):
                failed_by_type[type_name] += 1
                rejection_stats[REJECT_INVALID_INSTANTIATION] += 1
                failure_by_type_reason[type_name][REJECT_INVALID_INSTANTIATION] += 1
                log_reject("Reject %s: %s", type_name, REJECT_INVALID_INSTANTIATION)
                continue
            valid, reason = validate_final(
                rec, g, build_and_execute, slow_query_log, rejection_stats, allow_multi_answer=allow_multi_answer
            )
            if not valid:
                failed_by_type[type_name] += 1
                fail_reason_label = "zero_answers" if reason in (REJECT_UNANSWERABLE, REJECT_EMPTY_ANSWER) else (reason or "validate_failed")
                failure_by_type_reason[type_name][fail_reason_label] += 1
                log_reject("Reject %s: %s", type_name, reason)
                continue
            wl_valid, wl_reason = validate_whitelist_final(rec, index, subclass_closure, rejection_stats)
            if not wl_valid:
                failed_by_type[type_name] += 1
                failure_by_type_reason[type_name][wl_reason or "whitelist"] += 1
                log_reject("Reject %s (whitelist): %s", type_name, wl_reason)
                continue
            nq = normalize_query(rec["sparql"])
            if nq in seen_queries:
                failed_by_type[type_name] += 1
                failure_by_type_reason[type_name]["duplicate"] += 1
                continue
            # Always enforce signature cap, even when apply_diversity is False
            if dc is not None:
                sig = dc.compute_signature(rec, type_name)
                if dc.signature_counts.get(sig, 0) >= dc.cap_per_signature:
                    failed_by_type[type_name] += 1
                    diversity_rejections["diversity_signature_cap"] += 1
                    failure_by_type_reason[type_name]["diversity_reject"] += 1
                    log_reject("Reject %s (diversity): signature_cap", type_name)
                    continue

            # NL surface-pattern cap to prevent a few phrasings from dominating
            sig = nl_signature(rec.get("question", ""))
            if sig:
                if nl_sig_counts.get(sig, 0) >= NL_SIGNATURE_CAP:
                    failed_by_type[type_name] += 1
                    failure_by_type_reason[type_name]["nl_signature_cap"] += 1
                    log_reject("Reject %s (nl_signature_cap): %s", type_name, sig)
                    continue
            if apply_diversity and dc is not None:
                ok, diversity_reason = dc.would_accept(rec, type_name)
                if not ok:
                    failed_by_type[type_name] += 1
                    diversity_rejections[diversity_reason] += 1
                    failure_by_type_reason[type_name]["diversity_reject"] += 1
                    log_reject("Reject %s (diversity): %s", type_name, diversity_reason)
                    continue
            if dc is not None:
                dc.record_accept(rec, type_name)
                accepted_class_localnames |= extract_class_localnames_from_sparql(rec.get("sparql", ""))
                accepted_property_localnames |= extract_property_localnames_from_sparql(rec.get("sparql", ""))
                seen_queries.add(nq)
            rejection_stats["accepted"] += 1
            sig = nl_signature(rec.get("question",""))
            if sig:
                nl_sig_counts[sig] = nl_sig_counts.get(sig, 0) + 1
            accepted_this_run += 1
            r = correct_answer_format(rec)
            r["id"] = next_id
            r["type"] = type_name
            _templates = rec.get("templates_used") or {}
            r["template_name"] = rec.get("template_name") or _templates.get("asking") or type_name
            _locating = _templates.get("locating") or []
            r["signature"] = f"{r['template_name']}_{_locating[0]}" if _locating else r["template_name"]
            stream_write_accepted(r, accepted_this_run)
            next_id += 1
            if rec.get("num_hops", 1) >= 2:
                multihop_count += 1
            achieved[type_name] += 1
            filled += 1
            hops_by_type[type_name].append(rec.get("num_hops", 1))
            if accepted_this_run % PROGRESS_EVERY_N == 0 or accepted_this_run == target_total:
                print(f"  Generated {accepted_this_run}/{target_total} questions...", flush=True)
        return filled

    if use_balanced:
        # Balanced loop: one slot at a time; pick_required_request(); only accept if quotas allow.
        qm = QuotaManager(total_questions, seed)
        multihop_debug = {"attempts": 0, "rec_none": 0, "validate_reject": defaultdict(int), "duplicate": 0, "diversity_reject": defaultdict(int)}
        for slot in range(target_total):
            required_type, require_multihop = qm.pick_required_request()
            if required_type == "verify":
                continue  # hard rule: never generate verify; slot filled by redistribution
            if require_multihop:
                candidates = balanced_generators.get("multi_hop", [])
                if not candidates:
                    candidates = [(lambda: try_generate_multi_hop(g, index, store, rng, slow_query_log, dc), "multi_hop")]
            else:
                candidates = balanced_generators.get(required_type, [])
            if not candidates:
                failed_by_type[required_type] += 1
                print(f"  [WARN] No generator for type {required_type!r} (multihop={require_multihop}). Skipping slot.")
                if require_multihop:
                    qm.count_multihop = qm.target_multihop
                continue
            rng.shuffle(candidates)
            accepted = False
            for attempt in range(MAX_ATTEMPTS_PER_ITEM):
                gen, actual_type = rng.choice(candidates)
                if require_multihop:
                    multihop_debug["attempts"] += 1
                    if multihop_debug["attempts"] % 50 == 0:
                        print(f"  [multi_hop] attempts={multihop_debug['attempts']} rec_none={multihop_debug['rec_none']} "
                              f"validate={dict(multihop_debug['validate_reject'])} dup={multihop_debug['duplicate']} "
                              f"diversity={dict(multihop_debug['diversity_reject'])}")
                fail_reason_holder.clear()
                try:
                    rec = gen()
                except Exception:
                    rec = None
                if rec is not None and rec.get("type") == "verify":
                    rec = None  # safety: reject any verify record
                if rec is None:
                    failed_by_type[required_type] += 1
                    failed_by_template_group[required_type] += 1
                    r = fail_reason_holder[0] if fail_reason_holder else "generator_returned_none"
                    failure_by_type_reason[actual_type][r] += 1
                    if require_multihop:
                        multihop_debug["rec_none"] += 1
                    continue
                cleaned_nl, postprocess_reason = postprocess_question(rec["question"])
                if postprocess_reason:
                    rejection_stats[postprocess_reason] += 1
                    failed_by_type[required_type] += 1
                    failure_by_type_reason[actual_type][postprocess_reason] += 1
                    continue
                rec["question"] = cleaned_nl
                if not is_valid_instantiation(rec.get("sparql", ""), cleaned_nl):
                    failed_by_type[required_type] += 1
                    rejection_stats[REJECT_INVALID_INSTANTIATION] += 1
                    failure_by_type_reason[actual_type][REJECT_INVALID_INSTANTIATION] += 1
                    if require_multihop:
                        multihop_debug["validate_reject"][REJECT_INVALID_INSTANTIATION] += 1
                    continue
                valid, reason = validate_final(
                    rec, g, build_and_execute, slow_query_log, rejection_stats, allow_multi_answer=allow_multi_answer
                )
                if not valid:
                    failed_by_type[required_type] += 1
                    fail_reason_label = "zero_answers" if reason in (REJECT_UNANSWERABLE, REJECT_EMPTY_ANSWER) else (reason or "validate_failed")
                    failure_by_type_reason[actual_type][fail_reason_label] += 1
                    if require_multihop:
                        multihop_debug["validate_reject"][reason or "unknown"] += 1
                    continue
                wl_valid, wl_reason = validate_whitelist_final(rec, index, subclass_closure, rejection_stats)
                if not wl_valid:
                    failed_by_type[required_type] += 1
                    failure_by_type_reason[actual_type][wl_reason or "whitelist"] += 1
                    if require_multihop:
                        multihop_debug["validate_reject"][wl_reason or "whitelist"] += 1
                    continue
                nq = normalize_query(rec["sparql"])
                if nq in seen_queries:
                    failed_by_type[required_type] += 1
                    failure_by_type_reason[actual_type]["duplicate"] += 1
                    if require_multihop:
                        multihop_debug["duplicate"] += 1
                    continue
                num_hops = rec.get("num_hops", 1)
                if not qm.can_accept(actual_type, num_hops >= 2):
                    failed_by_type[required_type] += 1
                    failure_by_type_reason[actual_type]["quota_full"] += 1
                    continue
                # Multi-hop: skip diversity check so quota can always be filled (valid + non-duplicate only)
                if actual_type == "multi_hop":
                    ok = True
                    diversity_reason = None
                else:
                    # NL surface-pattern cap to prevent a few phrasings from dominating
                    sig = nl_signature(rec.get("question", ""))
                    if sig and nl_sig_counts.get(sig, 0) >= NL_SIGNATURE_CAP:
                        failed_by_type[required_type] += 1
                        failure_by_type_reason[actual_type]["nl_signature_cap"] += 1
                        log_reject("Reject %s (nl_signature_cap): %s", actual_type, sig)
                        continue
                    ok, diversity_reason = dc.would_accept(rec, actual_type)
                if not ok:
                    diversity_rejections[diversity_reason] += 1
                    failed_by_type[required_type] += 1
                    failure_by_type_reason[actual_type]["diversity_reject"] += 1
                    if require_multihop:
                        multihop_debug["diversity_reject"][diversity_reason or "unknown"] += 1
                    continue
                dc.record_accept(rec, actual_type)
                accepted_class_localnames |= extract_class_localnames_from_sparql(rec.get("sparql", ""))
                accepted_property_localnames |= extract_property_localnames_from_sparql(rec.get("sparql", ""))
                seen_queries.add(nq)
                rejection_stats["accepted"] += 1
                sig = nl_signature(rec.get("question",""))
                if sig:
                    nl_sig_counts[sig] = nl_sig_counts.get(sig, 0) + 1
                accepted_this_run += 1
                r = correct_answer_format(rec)
                r["id"] = next_id
                r["type"] = actual_type
                _templates = rec.get("templates_used") or {}
                r["template_name"] = rec.get("template_name") or _templates.get("asking") or actual_type
                _locating = _templates.get("locating") or []
                r["signature"] = f"{r['template_name']}_{_locating[0]}" if _locating else r["template_name"]
                stream_write_accepted(r, accepted_this_run)
                next_id += 1
                if num_hops >= 2:
                    multihop_count += 1
                achieved[actual_type] += 1
                qm.record(actual_type, num_hops)
                hops_by_type[actual_type].append(num_hops)
                accepted = True
                if accepted_this_run % PROGRESS_EVERY_N == 0 or accepted_this_run == target_total:
                    print(f"  Generated {accepted_this_run}/{target_total} questions...", flush=True)
                break
            if not accepted:
                if require_multihop:
                    # Cannot fill multi_hop slot — warn and skip rather than crash
                    print(
                        f"  [WARN] Could not fill multi-hop slot {slot + 1}/{target_total} "
                        f"after {MAX_ATTEMPTS_PER_ITEM} attempts "
                        f"(rec_none={multihop_debug['rec_none']}, "
                        f"validate_reject={dict(multihop_debug['validate_reject'])}, "
                        f"diversity_reject={dict(multihop_debug['diversity_reject'])}). "
                        f"Skipping slot — will be filled by redistribution."
                    )
                    # Force QuotaManager to stop requiring multi_hop for this slot
                    qm.count_multihop = qm.target_multihop
                    continue
                print(
                    f"  [WARN] Could not fill slot {slot + 1}/{target_total} "
                    f"(type={required_type!r}) after {MAX_ATTEMPTS_PER_ITEM} attempts. Skipping."
                )
        # Post-loop redistribution: fill any slots skipped due to multi_hop failures
        missing_total = target_total - accepted_this_run
        if missing_total > 0:
            print(f"  [Redistribution] Filling {missing_total} skipped slots with easier types...")
            for type_name in REDISTRIBUTION_PRIORITY:
                if missing_total <= 0:
                    break
                filled = try_fill_slots(missing_total, type_name, apply_diversity=False)
                missing_total -= filled
                if filled > 0:
                    print(f"  Redistribution: {type_name} +{filled}")
    else:
        # Quota-first: shuffle types, then fill each type up to its quota
        types_order = list(quotas.keys())
        rng.shuffle(types_order)
        for type_name in types_order:
            need = quotas[type_name]
            if need <= 0:
                continue
            filled = try_fill_slots(need, type_name)
            if filled < need:
                print(f"  {type_name}: got {filled}/{need} (stopped after bounded attempts)")

        # Redistribution: fill missing slots with easier types
        missing_by_type = {t: quotas[t] - achieved[t] for t in quotas}
        total_missing = sum(missing_by_type.values())
        if total_missing > 0:
            redistribution_candidates = [t for t in REDISTRIBUTION_PRIORITY if t in quotas and achieved[t] >= 0]
            if redistribution_candidates:
                print(f"Redistributing {total_missing} missing slots to easier types: {redistribution_candidates}")
            slots_to_redistribute = total_missing
            for type_name in redistribution_candidates:
                if slots_to_redistribute <= 0:
                    break
                filled = try_fill_slots(slots_to_redistribute, type_name, apply_diversity=False)
                slots_to_redistribute -= filled
                if filled > 0:
                    print(f"  Redistribution: {type_name} +{filled}")

    # Coverage fill: ensure every whitelist class and property appears in at least one question
    classes_in_graph = {uri_local_name(c) for c in index.instances_by_class}
    missing_classes_list = [c for c in (ALLOWED_CLASS_LOCALNAMES - accepted_class_localnames) if c in classes_in_graph]
    missing_properties_list = list(ALLOWED_PROPERTY_LOCALNAMES - accepted_property_localnames)
    if missing_classes_list or missing_properties_list:
        print(f"  [Coverage fill] Targeting {len(missing_classes_list)} missing classes, {len(missing_properties_list)} missing properties")
    for mp in missing_properties_list:
        dc.required_properties = {mp}
        dc.required_classes = None
        for type_name in ["qualifier", "aggregation", "count", "comparison", "logical"]:
            filled = try_fill_slots(1, type_name, apply_diversity=False)
            if filled:
                break
        dc.required_properties = None
    for mc in missing_classes_list:
        dc.required_classes = {mc}
        dc.required_properties = None
        for type_name in ["count", "qualifier", "logical", "comparison"]:
            filled = try_fill_slots(1, type_name, apply_diversity=False)
            if filled:
                break
        dc.required_classes = None

    out_file.close()
    phase_times.append(("generation", time.time() - gen_start))
    if phase_times:
        print("Phase timings: " + " | ".join(f"{name}={t:.2f}s" for name, t in phase_times), flush=True)

    # Multihop achieved (for balanced report)
    count_multihop_achieved = multihop_count
    target_multihop_val = max(0, int(round(MULTIHOP_PCT * target_total))) if use_balanced else None

    # Report: target, achieved, missing (verify excluded from report)
    _report_types = [t for t in quotas if t != "verify"]
    total_generated = existing_count + accepted_this_run
    report = {
        "total_generated": total_generated,
        "dataset_size": total_questions,
        "target_quotas": {t: quotas[t] for t in _report_types},
        "per_type_count": {t: achieved[t] for t in _report_types},
        "missing_per_type": {t: quotas[t] - achieved[t] for t in _report_types},
        "failed_attempts_per_type": dict(failed_by_type),
        "failed_by_template_group": dict(failed_by_template_group),
        "rejection_stats": dict(rejection_stats),
        "diversity_rejections": dict(diversity_rejections),
        "diversity_stats": dc.get_stats(),
        "average_hops_per_type": {
            t: (sum(hops_by_type[t]) / len(hops_by_type[t]) if hops_by_type[t] else 0)
            for t in _report_types
        },
        "slow_queries_skipped": len(slow_query_log),
        "output_path": str(output_path),
        "phase_times": dict(phase_times),
    }
    if use_balanced:
        report["target_multihop"] = target_multihop_val
        report["achieved_multihop"] = count_multihop_achieved
        report["achieved_single_hop"] = accepted_this_run - count_multihop_achieved
        report["multi_hop_variant_stats"] = dict(multihop_variant_stats)
        report["multi_hop_variant_fail_reasons"] = dict(multihop_variant_fail_reasons)

    if debug_templates and debug_template_stats:
        report["debug_template_stats"] = _normalize_debug_template_stats(debug_template_stats)
        print("\n[--debug-templates] Template usage summary:")
        for key in sorted(debug_template_stats.keys()):
            entry = debug_template_stats[key]
            by_var = entry.get("by_variant", {})
            fallback = entry.get("fallback", 0)
            parts = [f"  {key}: variants={dict(by_var)} fallback={fallback}"]
            print("".join(parts))

    report["failure_by_type_reason"] = {t: dict(reasons) for t, reasons in failure_by_type_reason.items()}
    report["signature_usage"] = dict(dc.signature_counts) if dc else {}
    print("\n[Failure diagnostics] Per-type breakdown:")
    for type_name in sorted(failure_by_type_reason.keys()):
        reasons = failure_by_type_reason[type_name]
        if not reasons:
            continue
        total = sum(reasons.values())
        parts = [f"  {type_name} (total_fail={total}):"]
        for r in sorted(reasons.keys(), key=lambda x: (-reasons[x], x)):
            parts.append(f" {r}={reasons[r]}")
        print("".join(parts))
    if dc and dc.signature_counts:
        sig_dist = defaultdict(int)
        for sig, count in dc.signature_counts.items():
            sig_dist[count] += 1
        print("\n[Signature usage] Questions per signature: distribution (count_of_sigs with N questions):", dict(sorted(sig_dist.items())))

    return report


def _normalize_debug_template_stats(raw: dict) -> dict:
    """Convert defaultdicts to plain dicts for JSON-serializable report."""
    out = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            out[k] = {"by_variant": dict(v.get("by_variant", {})), "fallback": v.get("fallback", 0)}
        else:
            out[k] = v
    return out


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="KGQA synthetic dataset generator")
    parser.add_argument("-n", "--total", type=int, default=100, help="Total questions to generate")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output JSONL path")
    parser.add_argument("--rdf", type=Path, default=None, help="RDF TTL path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Faster run: lighter index, skip multi_hop/logical, fewer retries")
    parser.add_argument("--debug-templates", action="store_true", help="Print per-template variant and fallback counts at the end")
    parser.add_argument("--self-check", action="store_true", help="Generate 200 questions and print top 20 most common question forms (diversity check)")
    args = parser.parse_args()

    if args.self_check:
        import tempfile
        from collections import Counter
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tf:
            tmp_path = Path(tf.name)
        try:
            run_generator(
                total_questions=200,
                output_path=tmp_path,
                rdf_path=args.rdf,
                seed=args.seed,
                fast=args.fast,
                debug_templates=True,
            )
            questions = []
            with open(tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        q = rec.get("question", "").strip()
                        if q:
                            questions.append(q)
                    except json.JSONDecodeError:
                        pass
            cnt = Counter(questions)
            print("\n[Self-check] Top 20 most common question strings (should not be dominated by 2-3 forms):")
            for i, (q, n) in enumerate(cnt.most_common(20), 1):
                print(f"  {i}. (n={n}) {q[:80]}{'...' if len(q) > 80 else ''}")
            print(f"  Total distinct forms: {len(cnt)}, total questions: {len(questions)}")
        finally:
            tmp_path.unlink(missing_ok=True)
        raise SystemExit(0)

    report = run_generator(
        total_questions=args.total,
        output_path=args.output,
        rdf_path=args.rdf,
        seed=args.seed,
        fast=args.fast,
        debug_templates=args.debug_templates,
    )
    print("FINAL REPORT")
    print("------------")
    print("dataset_size:", report.get("dataset_size", report["total_generated"]))
    print("Target quotas:", report["target_quotas"])
    print("Achieved per-type:", report["per_type_count"])
    print("Missing per-type:", report["missing_per_type"])
    if report.get("target_multihop") is not None:
        print("Target multi-hop:", report["target_multihop"], "| Achieved multi-hop:", report["achieved_multihop"], "| Single-hop:", report["achieved_single_hop"])
    print("Failed attempts per type:", report["failed_attempts_per_type"])
    if report.get("failure_by_type_reason"):
        print("Failure breakdown per type:", report["failure_by_type_reason"])
    if report.get("failed_by_template_group"):
        print("Failures per template group:", report["failed_by_template_group"])
    print("Diversity rejections:", report.get("diversity_rejections", {}))
    if report.get("signature_usage"):
        sig_counts = list(report["signature_usage"].values())
        dist = defaultdict(int)
        for c in sig_counts:
            dist[c] += 1
        print("Signature usage distribution (N questions per signature):", dict(sorted(dist.items())))
    print("Rejection stats (by reason):", report.get("rejection_stats", {}))
    print("Average hops per type:", report["average_hops_per_type"])
    print("Slow queries skipped:", report["slow_queries_skipped"])
    if report.get("multi_hop_variant_stats"):
        print("Multi-hop variant stats (success):", report["multi_hop_variant_stats"])
    if report.get("multi_hop_variant_fail_reasons"):
        print("Multi-hop variant fail reasons:", report["multi_hop_variant_fail_reasons"])
    print("Output:", report["output_path"])
