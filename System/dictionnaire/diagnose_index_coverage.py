"""
Diagnose dictionary vs embedding pickle vs Chroma coverage for label+ID style mentions.

Does not modify data; prints whether normalized forms exist and sample URIs.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_COLLECTION_HELP,
    CHROMA_ARGPARSE_PERSIST_HELP,
    open_persistent_client,
    print_final_resolved_chroma_settings,
    resolve_collection_name,
    resolve_persist_directory,
)


def load_jsonl_dictionary(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def normalize_probes(probes: list[str]) -> list[str]:
    from dictionnaire.shared_normalize import normalize_text

    return [normalize_text(p) for p in probes]


def dictionary_hits(entries: list[dict[str, Any]], probe_norm: str) -> tuple[list[str], list[str]]:
    """Return (uris, collision_notes)."""
    uris: list[str] = []
    seen_uri: set[str] = set()
    for e in entries:
        uri = str(e.get("uri", ""))
        lbl = e.get("label_normalized") or ""
        syns = e.get("synonyms_normalized") or []
        if not isinstance(lbl, str):
            lbl = ""
        texts: list[str] = [lbl]
        if isinstance(syns, list):
            texts.extend(s for s in syns if isinstance(s, str))
        for t in texts:
            from dictionnaire.shared_normalize import normalize_text

            if normalize_text(t) == probe_norm and uri and uri not in seen_uri:
                seen_uri.add(uri)
                uris.append(uri)
    note = ""
    if len(uris) > 1:
        note = f"multiple URIs share normalized form ({len(uris)} matches)"
    return uris, [note] if note else []


def pickle_texts_for_uri(pickle_path: Path, uri: str) -> list[str]:
    if not pickle_path.is_file():
        return []
    with pickle_path.open("rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list):
        return []
    texts: list[str] = []
    for rec in data:
        if not isinstance(rec, dict):
            continue
        if str(rec.get("uri", "")).strip() != uri:
            continue
        t = rec.get("text")
        if isinstance(t, str) and t.strip():
            texts.append(t.strip())
    return sorted(set(texts))


def chroma_texts_for_uri(
    persist: Path, collection_name: str, uri: str, limit: int = 50
) -> list[str]:
    if not persist.is_dir():
        return []
    try:
        client = open_persistent_client(persist)
        coll = client.get_collection(name=collection_name)
    except Exception:
        return []
    out: list[str] = []
    try:
        raw = coll.get(where={"uri": uri}, limit=limit, include=["documents"])
    except Exception:
        return []
    docs = raw.get("documents") or []
    for d in docs:
        if isinstance(d, str) and d.strip():
            out.append(d.strip())
    return sorted(set(out))


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Diagnose index coverage for ID-like spans.")
    parser.add_argument(
        "--dictionary",
        default=str(root / "kg_normalized.jsonl"),
        help="Normalized dictionary JSONL",
    )
    parser.add_argument(
        "--pickle",
        default=str(root / "kg_normalized_embeddings.pkl"),
        help="Embedding pickle from build_embeddings",
    )
    parser.add_argument(
        "--persist-directory",
        default=None,
        help=CHROMA_ARGPARSE_PERSIST_HELP,
    )
    parser.add_argument(
        "--collection-name",
        default=None,
        help=CHROMA_ARGPARSE_COLLECTION_HELP,
    )
    parser.add_argument(
        "--probe-uri",
        action="append",
        default=[],
        help="Optional: inspect indexed texts for one URI (repeatable)",
    )
    parser.add_argument(
        "--probes",
        nargs="*",
        default=[
            "family 0001",
            "household family 0001",
            "household 0042",
            "health state record 005",
            "test visit 012",
            "last contact",
            "contact",
        ],
        help="Surface strings to search in dictionary (normalized)",
    )
    args = parser.parse_args()

    dict_path = Path(args.dictionary)
    pkl_path = Path(args.pickle)
    persist = resolve_persist_directory(args.persist_directory)
    collection_name = resolve_collection_name(args.collection_name)
    print_final_resolved_chroma_settings(
        script_tag="diagnose_index_coverage",
        persist_path=persist,
        collection_name=collection_name,
    )

    entries = load_jsonl_dictionary(dict_path) if dict_path.is_file() else []
    print(f"Dictionary: {dict_path} ({len(entries)} entries)")
    print(f"Pickle: {pkl_path} ({'exists' if pkl_path.is_file() else 'missing'})")
    print(f"Chroma: {persist} collection={collection_name!r}")
    print()

    probes = normalize_probes(list(args.probes))
    for raw, probe_norm in zip(args.probes, probes):
        print(f"=== Probe: {raw!r} -> normalized {probe_norm!r} ===")
        if not entries:
            print("  (no dictionary loaded)")
            continue
        uris, notes = dictionary_hits(entries, probe_norm)
        print(f"  Dictionary URIs (exact normalized match): {len(uris)}")
        for u in uris[:12]:
            print(f"    - {u}")
        if len(uris) > 12:
            print(f"    ... ({len(uris) - 12} more)")
        for n in notes:
            print(f"  Note: {n}")
        if uris and pkl_path.is_file():
            u0 = uris[0]
            ptxt = pickle_texts_for_uri(pkl_path, u0)
            print(f"  Pickle indexed texts for first URI ({len(ptxt)} unique):")
            for t in ptxt[:15]:
                mark = " *" if probe_norm in t or probe_norm == t else ""
                print(f"    - {t!r}{mark}")
        if uris and persist.is_dir():
            u0 = uris[0]
            ctxt = chroma_texts_for_uri(persist, collection_name, u0)
            print(f"  Chroma documents for first URI ({len(ctxt)} unique):")
            for t in ctxt[:15]:
                mark = " *" if probe_norm in t or probe_norm == t else ""
                print(f"    - {t!r}{mark}")
        if not uris:
            # substring fallback / collision scan
            from dictionnaire.shared_normalize import normalize_text

            loose: list[str] = []
            for e in entries:
                uri = str(e.get("uri", ""))
                blob = normalize_text(
                    " ".join(
                        [
                            str(e.get("label_normalized", "")),
                            " ".join(
                                s
                                for s in (e.get("synonyms_normalized") or [])
                                if isinstance(s, str)
                            ),
                        ]
                    )
                )
                if probe_norm in blob and uri:
                    loose.append(uri)
            loose = sorted(set(loose))
            if loose:
                print(f"  Substring loose matches (fragment in label/synonyms blob): {len(loose)}")
                for u in loose[:8]:
                    print(f"    - {u}")
        print()

    for uri in args.probe_uri:
        print(f"=== URI detail: {uri} ===")
        if pkl_path.is_file():
            texts = pickle_texts_for_uri(pkl_path, uri)
            print(f"  Pickle texts ({len(texts)}):")
            for t in texts[:30]:
                print(f"    - {t!r}")
        if persist.is_dir():
            ctx = chroma_texts_for_uri(persist, collection_name, uri)
            print(f"  Chroma texts ({len(ctx)}):")
            for t in ctx[:30]:
                print(f"    - {t!r}")
        print()

    # Weak alias collisions: how many URIs share same indexed normalized_text in pickle
    if pkl_path.is_file():
        with pkl_path.open("rb") as f:
            pdata = pickle.load(f)
        if isinstance(pdata, list):
            by_text: dict[str, list[str]] = defaultdict(list)
            for rec in pdata:
                if not isinstance(rec, dict):
                    continue
                u = str(rec.get("uri", ""))
                t = rec.get("text")
                if not u or not isinstance(t, str):
                    continue
                by_text[t.strip()].append(u)
            dupes = [(t, uris) for t, uris in by_text.items() if len(set(uris)) > 1]
            dupes.sort(key=lambda x: len(x[1]), reverse=True)
            print("=== Top duplicate indexed texts (multiple URIs) ===")
            for t, uris in dupes[:8]:
                print(f"  {t!r} -> {len(set(uris))} URIs")
            if not dupes:
                print("  (none found)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
