#!/usr/bin/env python3
"""
Extract KG instances from a whitelist of classes, enrich with the default LLM (GPT-4o) aliases, stream JSONL, resume-safe.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS
from rdflib.plugins.stores.sparqlstore import SPARQLStore
from tqdm import tqdm
try:
    from llm_config import DEFAULT_MODEL
    from openai_llm import openai_chat_text
    from paths import resolve_openai_api_key
except ImportError:  # Support direct script execution from subfolder.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from llm_config import DEFAULT_MODEL
    from openai_llm import openai_chat_text
    from paths import resolve_openai_api_key

SCRIPT_DIR = Path(__file__).resolve().parent


def _default_ttl_path() -> Path:
    local = SCRIPT_DIR / "covid_inferred.ttl"
    if local.is_file():
        return local
    repo = SCRIPT_DIR.parent / "Application" / "ontology" / "covid_inferred.ttl"
    if repo.is_file():
        return repo
    return local


SYSTEM_MESSAGE = """You are a Knowledge Graph expert specialized in healthcare and epidemiology.

Your task is to enrich Knowledge Graph entities by generating high-quality English aliases.
These aliases will be used in a KGQA system, so they must reflect how real users refer to entities in natural language.

Instructions:

For each entity, generate:
- synonyms
- abbreviations (if applicable)
- common aliases
- alternative phrasings used in real-world questions

Focus on:
- natural language queries
- COVID and healthcare terminology
- both expert and non-expert vocabulary

Rules:
- ONLY English aliases
- return ONLY valid JSON
- no explanation
- no markdown
- no comments
- do NOT repeat the label
- maximum 8 aliases per entity

If description is null → generate short description (1 sentence)
Else → description_generated = null"""


def load_whitelist_from_python(script_dir: Path) -> list[dict[str, Any]]:
    path = script_dir / "kgqa_whitelist.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing whitelist module: {path}")
    spec = importlib.util.spec_from_file_location("kgqa_whitelist", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if getattr(mod, "WHITELIST", None) is not None:
        raw = mod.WHITELIST
    elif getattr(mod, "whitelist", None) is not None:
        raw = mod.whitelist
    elif hasattr(mod, "get_whitelist"):
        raw = mod.get_whitelist()
    else:
        raise RuntimeError(
            "kgqa_whitelist.py must define WHITELIST, whitelist, or get_whitelist()"
        )
    return [dict(x) for x in raw]


def validate_whitelist(entries: list[dict[str, Any]]) -> None:
    for i, e in enumerate(entries):
        uri = e.get("uri")
        label = e.get("label")
        typ = e.get("type")
        if not uri or not str(uri).strip():
            raise ValueError(f"whitelist[{i}] missing uri")
        if label is None or not str(label).strip():
            raise ValueError(f"whitelist[{i}] missing label")
        if typ not in ("class", "property"):
            raise ValueError(f"whitelist[{i}] invalid type: {typ!r}")


def _uri_fragment(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rsplit("/", 1)[-1]


def _sparql_escape_literal(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _resolve_uri_sparql(g: Graph, local_name: str, entity_type: str) -> str:
    esc = _sparql_escape_literal(local_name)
    frag_filter = f"""
      FILTER (
        STRENDS(STR(?x), CONCAT("#", "{esc}")) ||
        STRENDS(STR(?x), CONCAT("/", "{esc}"))
      )
    """
    if entity_type == "class":
        q = f"""
        SELECT DISTINCT ?x WHERE {{
          ?x a <http://www.w3.org/2002/07/owl#Class> .
          {frag_filter}
        }}
        """
    else:
        q = f"""
        SELECT DISTINCT ?x WHERE {{
          {{
            {{ ?x a <http://www.w3.org/2002/07/owl#ObjectProperty> . }}
            UNION {{ ?x a <http://www.w3.org/2002/07/owl#DatatypeProperty> . }}
            UNION {{ ?x a <http://www.w3.org/2002/07/owl#AnnotationProperty> . }}
          }}
          {frag_filter}
        }}
        """
    rows = list(g.query(q))
    found: list[str] = []
    for r in rows:
        if r[0] is not None:
            found.append(str(r[0]))
    if not found:
        raise ValueError(f"No IRI found via SPARQL for local_name={local_name!r} type={entity_type!r}")
    return sorted(set(found))[0]


def resolve_uri_from_graph(g: Graph, local_name: str, entity_type: str) -> str:
    allowed_types = {"class", "property"}
    if entity_type not in allowed_types:
        raise ValueError(f"resolve_uri_from_graph: bad type {entity_type!r}")
    if isinstance(g.store, SPARQLStore):
        return _resolve_uri_sparql(g, local_name, entity_type)
    found: set[str] = set()
    for s, _p, _o in g:
        for node in (s, _p, _o):
            if not isinstance(node, URIRef):
                continue
            u = str(node)
            if not (u.startswith("http://") or u.startswith("https://")):
                continue
            if _uri_fragment(u) == local_name:
                found.add(u)
    if not found:
        raise ValueError(f"No IRI found in graph for local_name={local_name!r} type={entity_type!r}")
    if len(found) > 1:
        return sorted(found)[0]
    return next(iter(found))


def ensure_whitelist_uris(entries: list[dict[str, Any]], g: Graph) -> None:
    for e in entries:
        uri = e.get("uri")
        if uri and str(uri).strip():
            continue
        ln = e.get("local_name")
        if not ln:
            raise ValueError(f"Whitelist entry missing uri and local_name: {e!r}")
        e["uri"] = resolve_uri_from_graph(g, str(ln), str(e["type"]))


def load_graph(kg_path: Path | None, endpoint: str | None) -> Graph:
    if endpoint:
        store = SPARQLStore(endpoint)
        return Graph(store)
    if kg_path is None:
        raise ValueError("kg_path is required when endpoint is not set")
    g = Graph()
    g.parse(kg_path)
    return g


def _pick_label(g: Graph, subject: URIRef) -> str:
    best_any: str | None = None
    for lit in g.objects(subject, RDFS.label):
        lang = getattr(lit, "language", None)
        if lang == "en":
            return str(lit)
        if best_any is None:
            best_any = str(lit)
    if best_any is not None:
        return best_any
    return _uri_fragment(str(subject))


def _pick_description(g: Graph, uri: str) -> str | None:
    u = URIRef(uri)
    best: str | None = None
    for pred in (RDFS.comment, SKOS.definition):
        for lit in g.objects(u, pred):
            lang = getattr(lit, "language", None)
            if lang == "en":
                return str(lit)
            if best is None:
                best = str(lit)
    return best


def extract_instances_from_graph(g: Graph, class_uris: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cu in class_uris:
        cref = URIRef(cu)
        for s in g.subjects(RDF.type, cref):
            if not isinstance(s, URIRef):
                continue
            uri = str(s)
            label = _pick_label(g, s)
            desc = _pick_description(g, uri)
            rows.append(
                {
                    "uri": uri,
                    "label": label,
                    "type": "instance",
                    "parent_class_uri": cu,
                    "description": desc,
                }
            )
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = (r["uri"], r["label"], r["type"], r["parent_class_uri"], r.get("description"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def extract_instances_from_ttl(g: Graph, class_uris: list[str]) -> list[dict[str, Any]]:
    return extract_instances_from_graph(g, class_uris)


def extract_instances_from_endpoint(endpoint: str, class_uris: list[str]) -> list[dict[str, Any]]:
    g = load_graph(None, endpoint)
    return extract_instances_from_graph(g, class_uris)


def build_entity_payloads(
    whitelist_entries: list[dict[str, Any]],
    instances: list[dict[str, Any]],
    g: Graph,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for e in whitelist_entries:
        uri = str(e["uri"])
        typ = str(e["type"])
        desc = _pick_description(g, uri)
        payloads.append(
            {
                "uri": uri,
                "label": str(e["label"]),
                "type": typ,
                "parent_class_uri": None,
                "description": desc,
            }
        )
    for ins in instances:
        payloads.append(
            {
                "uri": ins["uri"],
                "label": ins["label"],
                "type": "instance",
                "parent_class_uri": ins["parent_class_uri"],
                "description": ins.get("description"),
            }
        )
    return payloads


def enrich_batch_with_claude(
    batch: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    llm_inputs: list[dict[str, Any]] = []
    for x in batch:
        llm_inputs.append(
            {
                "resume_key": x["resume_key"],
                "uri": x["uri"],
                "label": x["label"],
                "type": x["type"],
                "description": x["description"],
            }
        )
    user_extra = (
        "Each input object includes a field 'resume_key'. "
        "Your output must be a single JSON object whose keys are exactly those resume_key strings. "
        "Each value must be an object with keys 'aliases' (array of strings) and "
        "'description_generated' (string or null).\n\n"
        f"Input:\n{json.dumps(llm_inputs, ensure_ascii=False)}"
    )
    content = openai_chat_text(
        system=SYSTEM_MESSAGE + " Respond with a single JSON object only, no markdown.",
        user=user_extra,
        model=DEFAULT_MODEL,
        temperature=0.0,
        max_tokens=8192,
    ) or "{}"
    data = _robust_json_loads(content)
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in data.items():
        if isinstance(v, dict):
            out[str(k)] = v
    return out


def make_resume_key(uri: str, typ: str, parent_class_uri: str | None) -> str:
    return json.dumps(
        {"uri": uri, "type": typ, "parent_class_uri": parent_class_uri},
        sort_keys=True,
        ensure_ascii=False,
    )


def load_processed_keys(jsonl_path: Path) -> set[str]:
    keys: set[str] = set()
    if not jsonl_path.is_file():
        return keys
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            uri = obj.get("uri")
            typ = obj.get("type")
            parent = obj.get("parent_class_uri")
            if uri and typ:
                keys.add(make_resume_key(str(uri), str(typ), parent))
    return keys


def clean_aliases(label: str, aliases: Any, max_n: int = 8) -> list[str]:
    if not isinstance(aliases, list):
        return []
    label_cf = label.strip().casefold()
    seen: set[str] = set()
    out: list[str] = []
    for a in aliases:
        if not isinstance(a, str):
            continue
        s = a.strip()
        if not s:
            continue
        if s.casefold() == label_cf:
            continue
        k = s.casefold()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
        if len(out) >= max_n:
            break
    return out


def append_to_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def finalize_json_output(jsonl_path: Path, json_path: Path) -> None:
    items: list[dict[str, Any]] = []
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def _log_failed_batch(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"{ts}\t{message}\n")


def _robust_json_loads(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        v = json.loads(text)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}\s*$", text)
    if m:
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and enrich KG entities for KGQA.")
    parser.add_argument(
        "--kg",
        default=None,
        help="Path to Turtle file (default: covid_inferred.ttl next to this script)",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="SPARQL HTTP endpoint (e.g. http://localhost:7200/repositories/covid)",
    )
    args = parser.parse_args()
    if args.kg and args.endpoint:
        print("Error: provide only one of --kg or --endpoint", file=sys.stderr)
        sys.exit(1)
    kg_arg = args.kg
    endpoint = args.endpoint
    if kg_arg is None and endpoint is None:
        kg_path = _default_ttl_path()
    elif endpoint:
        kg_path = None
    else:
        kg_path = Path(kg_arg)
        if not kg_path.is_file():
            kg_path = SCRIPT_DIR / kg_arg

    jsonl_path = SCRIPT_DIR / "kg_enriched.jsonl"
    json_path = SCRIPT_DIR / "kg_enriched.json"
    failed_log = SCRIPT_DIR / "failed_batches.log"

    print("Loading knowledge graph…")
    if kg_path is not None and not kg_path.is_file():
        print(f"Error: TTL file not found: {kg_path}", file=sys.stderr)
        sys.exit(1)
    g = load_graph(kg_path, endpoint)

    print("Loading whitelist module…")
    whitelist_entries = load_whitelist_from_python(SCRIPT_DIR)
    ensure_whitelist_uris(whitelist_entries, g)
    validate_whitelist(whitelist_entries)
    print(f"Whitelist count: {len(whitelist_entries)}")

    class_uris = [str(e["uri"]) for e in whitelist_entries if e["type"] == "class"]
    print("Extracting instances (rdf:type, whitelisted classes only)…")
    if endpoint:
        instances = extract_instances_from_endpoint(endpoint, class_uris)
    else:
        instances = extract_instances_from_ttl(g, class_uris)
    print(f"Extracted instances count: {len(instances)}")

    payloads = build_entity_payloads(whitelist_entries, instances, g)
    total_entities = len(payloads)
    print(f"Total entities (classes + properties + instances): {total_entities}")

    for p in payloads:
        p["resume_key"] = make_resume_key(
            p["uri"], p["type"], p["parent_class_uri"]
        )

    processed = load_processed_keys(jsonl_path)
    to_process = [p for p in payloads if p["resume_key"] not in processed]
    print(f"Resume: skipping {len(processed)} already written; {len(to_process)} remaining")

    resolve_openai_api_key()
    failed_batches = 0
    processed_since_start = 0
    total_to_do = len(to_process)

    bar = tqdm(total=total_to_do, desc="Enriching", unit="ent")
    for i in range(0, len(to_process), 25):
        batch = to_process[i : i + 25]
        try:
            raw = enrich_batch_with_claude(batch)
        except Exception as ex:
            failed_batches += 1
            _log_failed_batch(
                failed_log,
                f"batch_start_index={i} size={len(batch)} error={ex!r}",
            )
            time.sleep(1)
            bar.update(len(batch))
            processed_since_start += len(batch)
            print(
                f"Processed {processed_since_start} / {total_to_do} entities",
                flush=True,
            )
            continue

        out_records: list[dict[str, Any]] = []
        for ent in batch:
            rk = ent["resume_key"]
            block = raw.get(rk)
            if not isinstance(block, dict):
                block = raw.get(ent["uri"])
            if not isinstance(block, dict):
                block = {}
                if rk not in raw and str(ent["uri"]) not in raw:
                    _log_failed_batch(
                        failed_log,
                        f"missing_llm_key resume_key={rk!r} uri={ent['uri']!r} batch_start_index={i}",
                    )
            aliases = clean_aliases(ent["label"], block.get("aliases"), 8)
            desc_gen = block.get("description_generated")
            orig = ent.get("description")
            if orig is not None and str(orig).strip():
                final_desc: str | None = str(orig)
            else:
                if isinstance(desc_gen, str) and desc_gen.strip():
                    final_desc = desc_gen.strip()
                else:
                    final_desc = None
            out_records.append(
                {
                    "uri": ent["uri"],
                    "label": ent["label"],
                    "type": ent["type"],
                    "parent_class_uri": ent["parent_class_uri"],
                    "aliases": aliases,
                    "description": final_desc,
                }
            )

        append_to_jsonl(jsonl_path, out_records)
        processed_since_start += len(batch)
        bar.update(len(batch))
        print(
            f"Processed {processed_since_start} / {total_to_do} entities",
            flush=True,
        )
        time.sleep(1)

    bar.close()
    finalize_json_output(jsonl_path, json_path)
    print(f"Failed batches: {failed_batches}")
    print(f"JSONL output: {jsonl_path}")
    print(f"JSON output: {json_path}")
    if failed_batches:
        print(f"Failure log: {failed_log}")


if __name__ == "__main__":
    main()
