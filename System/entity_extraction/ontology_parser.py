"""
Ontology parser for TTL/RDF files used by span extraction.

Responsibilities:
- parse ontology graph
- collect classes/properties and labels/comments
- expose normalized concept names for matching
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from rdflib import OWL, RDF, RDFS, Graph, URIRef

from entity_extraction.utils import local_name_from_uri, normalize_text, split_identifier


@dataclass(slots=True)
class OntologyItem:
    uri: str
    item_type: str  # class | object_property | datatype_property
    local_name: str
    labels: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)
    domain: list[str] = field(default_factory=list)
    range: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    normalized_forms: list[str] = field(default_factory=list)


@dataclass(slots=True)
class OntologySchema:
    classes: list[OntologyItem]
    properties: list[OntologyItem]

    @property
    def all_items(self) -> list[OntologyItem]:
        return [*self.classes, *self.properties]

    def normalized_concepts(self) -> dict[str, OntologyItem]:
        """
        Return normalized form -> representative ontology item.

        First item wins to keep stable output.
        """
        concept_map: dict[str, OntologyItem] = {}
        for item in self.all_items:
            for form in item.normalized_forms:
                if form and form not in concept_map:
                    concept_map[form] = item
        return concept_map


class OntologyParser:
    def __init__(self, ontology_path: str) -> None:
        self.ontology_path = str(Path(ontology_path))

    def parse(self) -> OntologySchema:
        graph = Graph()
        graph.parse(self.ontology_path, format=self._guess_format(self.ontology_path))
        classes = self._collect_classes(graph)
        properties = self._collect_properties(graph)
        return OntologySchema(classes=classes, properties=properties)

    @staticmethod
    def _guess_format(path: str) -> str:
        suffix = Path(path).suffix.lower()
        if suffix == ".ttl":
            return "turtle"
        if suffix in {".rdf", ".owl", ".xml"}:
            return "xml"
        return "turtle"

    def _collect_classes(self, graph: Graph) -> list[OntologyItem]:
        class_uris: set[URIRef] = set()
        class_uris.update(obj for obj in graph.subjects(RDF.type, OWL.Class))
        class_uris.update(obj for obj in graph.subjects(RDF.type, RDFS.Class))
        return [self._build_item(graph, uri, item_type="class") for uri in sorted(class_uris)]

    def _collect_properties(self, graph: Graph) -> list[OntologyItem]:
        property_specs: list[tuple[URIRef, str]] = []
        property_specs.extend((uri, "object_property") for uri in graph.subjects(RDF.type, OWL.ObjectProperty))
        property_specs.extend((uri, "datatype_property") for uri in graph.subjects(RDF.type, OWL.DatatypeProperty))
        # Fallback: generic rdf:Property that is not typed above.
        known = {uri for uri, _ in property_specs}
        for uri in graph.subjects(RDF.type, RDF.Property):
            if uri not in known:
                property_specs.append((uri, "object_property"))
        return [self._build_item(graph, uri, item_type=item_type) for uri, item_type in sorted(property_specs)]

    def _build_item(self, graph: Graph, uri: URIRef, item_type: str) -> OntologyItem:
        uri_s = str(uri)
        local = local_name_from_uri(uri_s)

        labels = self._literal_values(graph, uri, RDFS.label)
        comments = self._literal_values(graph, uri, RDFS.comment)
        domain = [local_name_from_uri(str(x)) for x in graph.objects(uri, RDFS.domain)]
        range_ = [local_name_from_uri(str(x)) for x in graph.objects(uri, RDFS.range)]
        parents = [local_name_from_uri(str(x)) for x in graph.objects(uri, RDFS.subClassOf)]

        normalized_forms = self._build_normalized_forms(
            local_name=local,
            labels=labels,
            comments=comments,
        )

        return OntologyItem(
            uri=uri_s,
            item_type=item_type,
            local_name=local,
            labels=labels,
            comments=comments,
            domain=domain,
            range=range_,
            parents=parents,
            normalized_forms=normalized_forms,
        )

    @staticmethod
    def _literal_values(graph: Graph, subject: URIRef, predicate: URIRef) -> list[str]:
        values: list[str] = []
        for obj in graph.objects(subject, predicate):
            values.append(str(obj))
        return values

    @staticmethod
    def _build_normalized_forms(
        local_name: str,
        labels: Iterable[str],
        comments: Iterable[str],
    ) -> list[str]:
        candidates: list[str] = []
        if local_name:
            candidates.append(split_identifier(local_name))
            candidates.append(normalize_text(local_name))
        for label in labels:
            candidates.append(normalize_text(label))
            candidates.append(split_identifier(label))
        for comment in comments:
            # Keep only concise chunks from comments; very long comments are too noisy.
            tokens = normalize_text(comment).split()
            if 1 <= len(tokens) <= 6:
                candidates.append(" ".join(tokens))
        # Remove empties while preserving order.
        seen: set[str] = set()
        out: list[str] = []
        for c in candidates:
            if not c or c in seen:
                continue
            seen.add(c)
            out.append(c)
        return out
