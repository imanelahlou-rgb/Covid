#!/usr/bin/env python3
"""
Strict candidate filtering and validation for KGQA synthetic dataset generator.
- Blacklist technical namespaces (owl, rdf, rdfs, xsd, skos) for class/property sampling.
- Whitelist domain namespaces; enforce instance/property usage thresholds.
- Surface form: never verbalize technical URIs in NL; use uri_to_surface().
- Final validation: reject 0-answer queries and NL containing technical URI strings.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

logger = logging.getLogger(__name__)

# Meta-class blacklist: never use these as candidate classes
META_CLASS_BLACKLIST = {
    "http://www.w3.org/2002/07/owl#Thing",
    "http://www.w3.org/2002/07/owl#NamedIndividual",
    "http://www.w3.org/2002/07/owl#Class",
    "http://www.w3.org/2000/01/rdf-schema#Class",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#Property",
    "http://www.w3.org/2002/07/owl#ObjectProperty",
    "http://www.w3.org/2002/07/owl#DatatypeProperty",
    "http://www.w3.org/2002/07/owl#AnnotationProperty",
    "https://www.w3.org/2002/07/owl#Thing",
    "https://www.w3.org/2002/07/owl#NamedIndividual",
    "https://www.w3.org/2002/07/owl#Class",
    "https://www.w3.org/2000/01/rdf-schema#Class",
    "https://www.w3.org/1999/02/22-rdf-syntax-ns#Property",
    "https://www.w3.org/2002/07/owl#ObjectProperty",
    "https://www.w3.org/2002/07/owl#DatatypeProperty",
    "https://www.w3.org/2002/07/owl#AnnotationProperty",
}
OWLAPI_ERROR_NS = "http://org.semanticweb.owlapi/error#"

# Predicates that do not count as "nontrivial" facts for ABox usefulness
TRIVIAL_PREDICATES = {
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2000/01/rdf-schema#comment",
    "http://www.w3.org/2002/07/owl#sameAs",
    "https://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "https://www.w3.org/2000/01/rdf-schema#label",
    "https://www.w3.org/2000/01/rdf-schema#comment",
    "https://www.w3.org/2002/07/owl#sameAs",
}

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
MIN_CLASS_INSTANCES = 3
MIN_PROP_USAGE = 5
MAX_RESAMPLE_TRIES = 50

# Blacklist namespaces (no class/property from these for general templates)
BLACKLIST_NAMESPACES_CLASS = {
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2001/XMLSchema#",
    "http://www.w3.org/2004/02/skos/core#",
    "https://www.w3.org/2002/07/owl#",
    "https://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "https://www.w3.org/2000/01/rdf-schema#",
    "https://www.w3.org/2001/XMLSchema#",
}

BLACKLIST_NAMESPACES_PROP = {
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/2001/XMLSchema#",
    "https://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "https://www.w3.org/2000/01/rdf-schema#",
    "https://www.w3.org/2002/07/owl#",
    "https://www.w3.org/2001/XMLSchema#",
}

# In metadata-only template group we allow these; else exclude from general templates
ALLOWED_METADATA_PROPS = {
    str(RDFS.label),
    str(RDFS.comment),
    "http://www.w3.org/2004/02/skos/core#altLabel",
    "https://www.w3.org/2004/02/skos/core#altLabel",
}

# Substrings that must not appear in the final NL question
NL_TECHNICAL_FORBIDDEN = [
    "owl#NamedIndividual",
    "rdf-schema#",
    "22-rdf-syntax-ns#",
    "xsd#",
    "http://www.w3.org/",
    "http://ontology.eil.utoronto.ca/",
    "https://www.w3.org/",
    "rdfs#",
]

# Optional 2-hop: when P has object E that is "wrong type", try bridge (P, object_pattern) -> (bridge_predicate)
# e.g. hasState with HealthState_* -> no direct range match; if KG had ?s hasHealthState HealthState_* we could use ?x hasState ?s . ?s hasHealthState E
BRIDGE_PREDICATES: dict[str, list[str]] = {
    # "http://ontology.eil.utoronto.ca/icity/COVID#hasState": ["http://ontology.eil.utoronto.ca/icity/COVID#hasHealthState"],
}

# Rejection reasons (for stats)
REJECT_TECHNICAL_URI = "technical_uri"
REJECT_ZERO_ANSWERS = "zero_answers"
REJECT_NL_CONTAINS_TECHNICAL = "nl_contains_technical"
REJECT_INCOMPATIBLE_RANGE = "incompatible_range"
REJECT_NO_VALID_CANDIDATE = "no_valid_candidate"
REJECT_NO_SURFACE_FORM = "no_surface_form"


def _uri_namespace(uri: str) -> str:
    """Return namespace (URI up to and including last # or last /)."""
    if "#" in uri:
        return uri[: uri.rindex("#") + 1]
    if "/" in uri:
        return uri[: uri.rindex("/") + 1]
    return ""


def is_technical_uri(uri: str) -> bool:
    """True if URI is in a blacklisted (technical) namespace."""
    u = uri if isinstance(uri, str) else str(uri)
    for ns in BLACKLIST_NAMESPACES_CLASS | BLACKLIST_NAMESPACES_PROP:
        if u.startswith(ns):
            return True
    return False


def get_instances_count(instances_by_class: dict, class_uri: str) -> int:
    """Return number of instances for class (from index.instances_by_class)."""
    return len(instances_by_class.get(class_uri, []))


def count_instances(graph_or_index: Graph | Any, class_uri: str) -> int:
    """
    Return the number of instances of class_uri.
    Expects graph_or_index to have instances_by_class (e.g. KGIndex from the pipeline).
    """
    if hasattr(graph_or_index, "instances_by_class"):
        return len(graph_or_index.instances_by_class.get(class_uri, []))
    # Fallback: RDFLib Graph — count (?s rdf:type class_uri)
    g = graph_or_index
    type_uri = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
    o = URIRef(class_uri) if isinstance(class_uri, str) else class_uri
    return sum(1 for _ in g.triples((None, type_uri, o)))


def has_nontrivial_fact(graph_or_index: Graph | Any, class_uri: str) -> bool:
    """
    True iff at least one instance of class_uri has at least one outgoing triple
    whose predicate is not in {rdf:type, rdfs:label, rdfs:comment, owl:sameAs}.
    Expects graph_or_index to have instances_by_class, out_object_props, out_datatype_props (e.g. KGIndex).
    """
    if not hasattr(graph_or_index, "instances_by_class"):
        return False
    idx = graph_or_index
    for e in idx.instances_by_class.get(class_uri, []):
        for p, _ in idx.out_object_props.get(e, []):
            if p not in TRIVIAL_PREDICATES:
                return True
        for p, _ in idx.out_datatype_props.get(e, []):
            if p not in TRIVIAL_PREDICATES:
                return True
    return False


def get_property_usage_count_from_index(
    out_object_props: dict,
    out_datatype_props: dict,
    p_uri: str,
) -> int:
    """Count triples using p_uri from index structures."""
    count = 0
    for props in out_object_props.values():
        for pred, _ in props:
            if pred == p_uri:
                count += 1
    for props in out_datatype_props.values():
        for pred, _ in props:
            if pred == p_uri:
                count += 1
    return count


def _is_class_blacklisted(class_uri: str) -> bool:
    """True if class is meta, OWLAPI error, or blank-node (non-URI)."""
    if not class_uri or not isinstance(class_uri, str):
        return True
    if not class_uri.startswith("http"):
        return True  # BNode or invalid
    if class_uri in META_CLASS_BLACKLIST:
        return True
    if class_uri.startswith(OWLAPI_ERROR_NS):
        return True
    return False


def is_valid_class_candidate(
    class_uri: str,
    index: Any,
    min_instances: int = MIN_CLASS_INSTANCES,
    min_prop_usage: int = MIN_PROP_USAGE,
    entities_with_props: set | None = None,
    out_object_props: dict | None = None,
    out_datatype_props: dict | None = None,
) -> bool:
    """
    Not blacklisted (meta/OWLAPI/BNode); enough instances; at least one instance
    has a non-trivial outgoing fact. min_prop_usage is ignored for class filtering.
    """
    if _is_class_blacklisted(class_uri):
        return False
    if count_instances(index, class_uri) < min_instances:
        return False
    if not has_nontrivial_fact(index, class_uri):
        return False
    return True


_valid_property_cache: dict[tuple[int, str, str | None, str, bool, int], bool] = {}


def is_valid_property_candidate(
    p_uri: str,
    subject_class_uri: str | None,
    expected_value_kind: str,  # "object" | "literal"
    index: Any,
    allow_metadata: bool = False,
    min_usage: int = MIN_PROP_USAGE,
) -> bool:
    """Not technical (unless metadata); usage >= min; value kind matches (object vs literal). Cached per (index, args)."""
    key = (id(index), p_uri, subject_class_uri, expected_value_kind, allow_metadata, min_usage)
    if key not in _valid_property_cache:
        if is_technical_uri(p_uri):
            _valid_property_cache[key] = allow_metadata and p_uri in ALLOWED_METADATA_PROPS
        else:
            usage = 0
            is_object_prop = False
            is_datatype_prop = False
            for _, props in index.out_object_props.items():
                for pr, _ in props:
                    if pr == p_uri:
                        usage += 1
                        is_object_prop = True
                        break
            for _, props in index.out_datatype_props.items():
                for pr, _ in props:
                    if pr == p_uri:
                        usage += 1
                        is_datatype_prop = True
                        break
            result = usage >= min_usage
            if result and expected_value_kind == "object":
                result = is_object_prop
            if result and expected_value_kind == "literal":
                result = is_datatype_prop
            _valid_property_cache[key] = result
    return _valid_property_cache[key]


def is_valid_entity_candidate(
    e_uri: str,
    p_uri: str,
    index: Any,
) -> bool:
    """E must appear as object of P in the KG and have a readable surface form (label or clean localname)."""
    count = 0
    for _, props in index.out_object_props.items():
        for p, o in props:
            if p == p_uri and o == e_uri:
                count += 1
    if count == 0:
        return False
    if is_technical_uri(e_uri):
        return False
    label = index.get_label(e_uri)
    if label and str(label).strip():
        return True
    local = (e_uri.split("/")[-1].split("#")[-1]).strip()
    return bool(local)


def uri_to_surface(index: Any, uri: str, for_nl: bool = True) -> str:
    """
    Return a readable surface form for URI. Never output technical namespaces in NL.
    - If technical namespace: return neutral word ('entity', 'individual', 'label', 'comment').
    - Else: prefer rdfs:label; else localname with cleanup (_ -> space, collapse spaces).
    """
    if not uri or not isinstance(uri, str):
        return ""
    if is_technical_uri(uri):
        if not for_nl:
            return uri
        lower = uri.lower()
        if "namedindividual" in lower or "individual" in lower:
            return "individual"
        if "label" in lower:
            return "label"
        if "comment" in lower:
            return "comment"
        return "entity"
    label = index.get_label(uri) if hasattr(index, "get_label") else None
    if label and str(label).strip():
        return re.sub(r"\s+", " ", str(label).strip())
    local = uri.split("/")[-1].split("#")[-1]
    local = local.replace("_", " ")
    local = re.sub(r"\s+", " ", local).strip()
    return local or "entity"


def validate_nl_no_technical(nl: str) -> tuple[bool, str | None]:
    """Return (True, None) if NL is clean; else (False, reason)."""
    if not nl or not isinstance(nl, str):
        return False, REJECT_NL_CONTAINS_TECHNICAL
    for forbidden in NL_TECHNICAL_FORBIDDEN:
        if forbidden in nl:
            return False, REJECT_NL_CONTAINS_TECHNICAL
    return True, None


def validate_final(
    rec: dict,
    g: Graph,
    build_and_execute_fn: Any,
    slow_query_log: list | None,
    rejection_stats: dict[str, int],
    allow_multi_answer: bool = True,
) -> tuple[bool, str | None]:
    """
    Before saving: 1) Run SPARQL; reject if 0 rows. 2) Reject if NL contains technical URI strings.
    Returns (True, None) if valid; (False, reason) otherwise. Updates rejection_stats.
    """
    sparql = rec.get("sparql", "")
    if not sparql:
        rejection_stats[REJECT_ZERO_ANSWERS] += 1
        return False, REJECT_ZERO_ANSWERS
    rows, ok = build_and_execute_fn(g, sparql, allow_multi_answer=allow_multi_answer, slow_query_log=slow_query_log)
    if not ok or not rows:
        rejection_stats[REJECT_ZERO_ANSWERS] += 1
        return False, REJECT_ZERO_ANSWERS
    nl = rec.get("question", "")
    valid, reason = validate_nl_no_technical(nl)
    if not valid:
        rejection_stats[REJECT_NL_CONTAINS_TECHNICAL] += 1
        return False, reason
    return True, None


def filter_classes(
    index: Any,
    min_instances: int = MIN_CLASS_INSTANCES,
    min_prop_usage: int = MIN_PROP_USAGE,
    require_props: bool = True,
    require_nontrivial_fact: bool = False,
) -> list[str]:
    """
    Return class URIs that are domain-useful: not meta/OWLAPI/BNode and instance count >= min_instances.
    If require_nontrivial_fact=True, also require at least one instance to have a non-trivial outgoing triple.
    min_prop_usage/require_props are not used for class filtering (kept for API compatibility).
    Default require_nontrivial_fact=False keeps type-only/range-only classes (e.g. RecoveredState*).
    """
    # A) Raw candidates: all classes from (s rdf:type C) present in index; exclude BNodes
    raw = [
        c for c in index.instances_by_class
        if isinstance(c, str) and c.startswith("http")
    ]
    n_raw = len(raw)

    # B) Apply meta blacklist
    after_blacklist = [c for c in raw if not _is_class_blacklisted(c)]
    n_blacklist = n_raw - len(after_blacklist)

    # C) ABox usefulness: min instances + optionally at least one non-trivial fact
    kept = []
    n_fail_instances = 0
    n_fail_nontrivial = 0
    for c in after_blacklist:
        cnt = count_instances(index, c)
        if cnt < min_instances:
            n_fail_instances += 1
            continue
        if require_nontrivial_fact and not has_nontrivial_fact(index, c):
            n_fail_nontrivial += 1
            continue
        kept.append(c)

    logger.debug(
        "filter_classes: raw=%d, removed_by_blacklist=%d, removed_by_min_instances=%d, removed_by_no_nontrivial_fact=%d, kept=%d",
        n_raw, n_blacklist, n_fail_instances, n_fail_nontrivial, len(kept),
    )
    if logger.isEnabledFor(logging.DEBUG) and kept:
        by_count = sorted(kept, key=lambda c: -count_instances(index, c))[:20]
        logger.debug(
            "filter_classes top 20 by instance count: %s",
            [(c, count_instances(index, c)) for c in by_count],
        )
    return kept


def filter_properties_for_entity(
    entity_uri: str,
    index: Any,
    object_props: bool,
    allow_metadata: bool = False,
    min_usage: int = MIN_PROP_USAGE,
) -> list[str]:
    """Return property URIs used by this entity that pass is_valid_property_candidate."""
    out = []
    if object_props:
        for p, _ in index.out_object_props.get(entity_uri, []):
            if allow_metadata and p in ALLOWED_METADATA_PROPS:
                out.append(p)
            elif not is_technical_uri(p):
                usage = sum(1 for _, props in index.out_object_props.items() for pr, _ in props if pr == p)
                if usage >= min_usage:
                    out.append(p)
    else:
        for p, _ in index.out_datatype_props.get(entity_uri, []):
            if allow_metadata and p in ALLOWED_METADATA_PROPS:
                out.append(p)
            elif not is_technical_uri(p):
                usage = sum(1 for _, props in index.out_datatype_props.items() for pr, _ in props if pr == p)
                if usage >= min_usage:
                    out.append(p)
    return out
