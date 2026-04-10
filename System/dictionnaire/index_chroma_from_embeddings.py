"""
Build/populate a Chroma collection from precomputed dictionary embeddings.

Expected input:
- Pickle file produced by `build_embeddings.py` (default: kg_normalized_embeddings.pkl)

On Windows, indexing writes **directly** into the live persist directory (no temp swap) to avoid
WinError 32 on locked ``chroma.sqlite3``. Other platforms may use staging + atomic swap.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import pickle
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

from dictionnaire.chroma_config import (
    CHROMA_ARGPARSE_COLLECTION_HELP,
    CHROMA_ARGPARSE_PERSIST_HELP,
    PROJECT_ROOT,
    ChromaIndexIntegrityError,
    ChromaPersistCorruptError,
    assert_hnsw_vector_artifacts_on_disk,
    atomic_build_tmp_directory,
    atomic_swap_persist_directory,
    assert_persist_structure_for_query,
    begin_index_build_marker,
    describe_persist_state,
    end_index_build_marker,
    explicit_client_persist,
    flush_persistent_chroma_after_upserts,
    get_or_create_collection_for_index,
    install_persistent_hnsw_stop_finalize_patch,
    log_chroma_segment_diagnostics,
    log_resolved_header_bin_paths,
    open_persistent_client,
    print_final_resolved_chroma_settings,
    reset_chroma_client_singleton,
    resolve_collection_name,
    resolve_persist_directory,
    run_query_smoke_test_on_collection,
    use_atomic_staging_for_indexing,
    wipe_chroma_persist_directory,
)


def _log(msg: str) -> None:
    print(msg, flush=True)

ADDRESS_LITERAL_COLLECTION_SUFFIX = "__address_literals"


def load_embedding_records(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as f:
            data = pickle.load(f)
    except (ModuleNotFoundError, AttributeError, ImportError, pickle.UnpicklingError) as exc:
        raise RuntimeError(
            "Failed to read embedding pickle. This usually means the file was created in "
            "a different Python/numpy environment and is incompatible with the current one.\n"
            f"Pickle path: {path}\n"
            "Please rebuild embeddings in the current environment, then retry indexing.\n"
            "Suggested command:\n"
            "python -m dictionnaire.build_embeddings --force-rebuild"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Could not open embedding pickle: {path}") from exc
    if not isinstance(data, list):
        raise ValueError(f"Unexpected pickle format in {path}. Expected list of records.")
    return data


def make_row_id(uri: str, text: str, source: str) -> str:
    payload = f"{uri}|||{text}|||{source}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def chunked(seq: list[Any], size: int) -> list[list[Any]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _sample_embedding_info(emb: Any) -> tuple[bool, int | None]:
    if emb is None:
        return False, None
    try:
        if hasattr(emb, "shape"):
            shape = getattr(emb, "shape", None)
            if shape is not None and len(shape) > 0:
                return True, int(shape[-1])
        if hasattr(emb, "__len__"):
            return True, len(emb)  # type: ignore[arg-type]
    except Exception:
        return True, None
    return True, None


def build_collection(
    *,
    persist_directory: Path,
    collection_name: str,
    input_pickle: Path,
    batch_size: int = 1000,
    reset_collection: bool = False,
    row_build_progress_every: int = 50000,
    chroma_segment_diagnostics: bool = False,
) -> tuple[int, int, int, int | None, bool, list[float] | None]:
    t_all = time.perf_counter()

    _log(f"[index] Pickle load starting: {input_pickle.resolve()}")
    t0 = time.perf_counter()
    records = load_embedding_records(input_pickle)
    _log(
        f"[index] Pickle load finished in {time.perf_counter() - t0:.2f}s — "
        f"list length (raw records): {len(records)}"
    )

    uninstall_hnsw_finalize = install_persistent_hnsw_stop_finalize_patch()
    try:
        t1 = time.perf_counter()
        client, collection = get_or_create_collection_for_index(
            persist_directory.resolve(),
            collection_name,
            reset_collection=reset_collection,
            phase="index",
        )
        _log(f"[index] Chroma collection handle ready in {time.perf_counter() - t1:.2f}s")
        return _run_build_collection_core(
            records=records,
            persist_directory=persist_directory,
            collection_name=collection_name,
            batch_size=batch_size,
            row_build_progress_every=row_build_progress_every,
            chroma_segment_diagnostics=chroma_segment_diagnostics,
            client=client,
            collection=collection,
            t_all=t_all,
        )
    finally:
        uninstall_hnsw_finalize()


def _run_build_collection_core(
    *,
    records: list[dict[str, Any]],
    persist_directory: Path,
    collection_name: str,
    batch_size: int,
    row_build_progress_every: int,
    chroma_segment_diagnostics: bool,
    client: Any,
    collection: Any,
    t_all: float,
) -> tuple[int, int, int, int | None, bool, list[float] | None]:

    _log(
        f"[index] Row build starting (validate + float cast + metadata) — "
        f"progress every {row_build_progress_every} records"
    )
    t_rows = time.perf_counter()
    rows: list[dict[str, Any]] = []
    address_rows: list[dict[str, Any]] = []
    skipped = 0
    expected_dim: int | None = None
    for idx, rec in enumerate(records):
        uri = str(rec.get("uri", "")).strip()
        text = str(rec.get("text", "")).strip()
        source = str(rec.get("source", "unknown")).strip() or "unknown"
        original_text = str(rec.get("original_text", "")).strip()
        embedding = rec.get("embedding")
        if not uri or not text or embedding is None:
            skipped += 1
            continue
        try:
            emb_list = [float(x) for x in embedding]
        except Exception:
            skipped += 1
            continue
        dim = len(emb_list)
        if dim == 0:
            skipped += 1
            continue
        if expected_dim is None:
            expected_dim = dim
        elif dim != expected_dim:
            raise ValueError(
                "Embedding dimension mismatch in pickle — all vectors must share one size for Chroma. "
                f"Expected {expected_dim}, got {dim} (record index {idx}). "
                "Rebuild embeddings with a single model, then re-index."
            )

        metadata: dict[str, Any] = {
            "uri": uri,
            "normalized_text": text,
            "source": source,
        }
        if original_text:
            metadata["label"] = original_text
        if rec.get("type_hint") is not None:
            metadata["type"] = str(rec["type_hint"])
        if rec.get("address_property") is not None:
            metadata["address_property"] = str(rec["address_property"])

        row_data = {
            "id": make_row_id(uri=uri, text=text, source=source),
            "document": text,
            "embedding": emb_list,
            "metadata": metadata,
        }
        if source.startswith("address_literal::"):
            address_rows.append(row_data)
        else:
            rows.append(
                row_data
            )
        if (idx + 1) % row_build_progress_every == 0:
            _log(
                f"[index] Row build progress: scanned {idx + 1}/{len(records)} pickle records — "
                f"valid rows so far: {len(rows)}, skipped: {skipped}"
            )

    _log(
        f"[index] Row build finished in {time.perf_counter() - t_rows:.2f}s — "
        f"valid main rows: {len(rows)}, address literal rows: {len(address_rows)}, skipped invalid: {skipped}"
    )

    if not rows and not address_rows:
        _log("[index] No valid rows to index; exiting without upsert.")
        return len(records), 0, 0, 0, False, None

    first = rows[0] if rows else address_rows[0]
    emb0 = first["embedding"]
    emb_dim = len(emb0) if emb0 else 0
    sample_rec: dict[str, Any] | None = next(
        (
            r
            for r in records
            if isinstance(r, dict)
            and r.get("embedding") is not None
            and str(r.get("uri", "")).strip()
            and str(r.get("text", "")).strip()
        ),
        None,
    )
    has_emb_raw, dim_raw = _sample_embedding_info(
        sample_rec.get("embedding") if sample_rec else None
    )
    _log(f"[index] Embedding dimension (enforced same for all rows): {expected_dim}")
    _log("[index] Sample row (first valid Chroma row, before upsert):")
    _log(f"  uri: {first['metadata'].get('uri', '')!r}")
    _log(f"  text (document): {first['document']!r}")
    _log(f"  embedding present (after cast to list[float]): {bool(emb0)}, dimension: {emb_dim}")
    _log(
        f"  matching raw pickle record: embedding object present: {has_emb_raw}, "
        f"shape/len dim: {dim_raw}"
    )

    batches = chunked(rows, batch_size) if rows else []
    n_batches = len(batches)
    _log(
        f"[index] Indexing started — batch_size={batch_size}, total batches={n_batches}, "
        f"total main rows to upsert={len(rows)}"
    )

    inserted_or_updated = 0
    t_upsert = time.perf_counter()
    for bi, batch in enumerate(batches, start=1):
        ids = [r["id"] for r in batch]
        docs = [r["document"] for r in batch]
        embs = [r["embedding"] for r in batch]
        metas = [r["metadata"] for r in batch]
        try:
            collection.upsert(
                ids=ids, documents=docs, embeddings=embs, metadatas=metas
            )
        except Exception as exc:
            _log(
                f"[index] FATAL: Chroma upsert failed on batch {bi}/{n_batches} "
                f"(size={len(batch)}). Error: {type(exc).__name__}: {exc}"
            )
            _log(f"[index] Batch ids (first 5): {ids[:5]!r}")
            _log(f"[index] Traceback:\n{traceback.format_exc()}")
            em = f"{type(exc).__name__}: {exc}".lower()
            if "header" in em or "hnsw" in em or "corrupt" in em:
                _log(
                    "[index] This error often means a corrupt or partial on-disk index. "
                    "Stop other processes using this folder, then rebuild with:\n"
                    "  python -m dictionnaire.index_chroma_from_embeddings "
                    "--reset-persist-directory --confirm-delete-all-chroma-files"
                )
            raise RuntimeError(f"Upsert failed on batch {bi}/{n_batches}") from exc

        inserted_or_updated += len(batch)
        _log(
            f"[index] Batch {bi}/{n_batches} upsert OK — rows indexed so far: {inserted_or_updated}/{len(rows)}"
        )

    if inserted_or_updated != len(rows):
        raise RuntimeError(
            f"Chroma upsert count mismatch: indexed {inserted_or_updated} vs built rows {len(rows)}"
        )

    if address_rows:
        address_collection_name = f"{collection_name}{ADDRESS_LITERAL_COLLECTION_SUFFIX}"
        _log(
            f"[index] Indexing secondary address literal collection {address_collection_name!r} "
            f"with {len(address_rows)} rows"
        )
        address_collection = client.get_or_create_collection(
            name=address_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        address_batches = chunked(address_rows, batch_size)
        for ai, batch in enumerate(address_batches, start=1):
            ids = [r["id"] for r in batch]
            docs = [r["document"] for r in batch]
            embs = [r["embedding"] for r in batch]
            metas = [r["metadata"] for r in batch]
            address_collection.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metas)
            _log(
                f"[index] Secondary batch {ai}/{len(address_batches)} upsert OK — "
                f"rows indexed so far: {ai * len(batch)}/{len(address_rows)}"
            )

    _log(
        f"[index] SUCCESS: indexed {inserted_or_updated} rows in {time.perf_counter() - t_upsert:.2f}s upsert time, "
        f"{time.perf_counter() - t_all:.2f}s total wall time"
    )
    try:
        final_n = collection.count()
        _log(f"[index] Collection {collection_name!r} row count after upsert: {final_n}")
    except Exception as exc:
        _log(f"[index] Could not read final collection count: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            f"Post-upsert collection.count() failed — index may be incomplete: {exc}"
        ) from exc

    if final_n < len(rows):
        raise RuntimeError(
            f"Post-upsert count mismatch: Chroma count={final_n}, indexed rows={len(rows)}"
        )

    sample_emb = list(rows[0]["embedding"])
    resolved = persist_directory.resolve()

    _log("[index] Forcing HNSW index materialization")
    try:
        raw_mat = collection.query(
            query_embeddings=[sample_emb],
            n_results=1,
            include=["metadatas", "distances"],
        )
        mat_dists = raw_mat.get("distances") or [[]]
        if not mat_dists or not mat_dists[0]:
            raise RuntimeError("Materialization query returned no distances (empty HNSW result).")
    except Exception as exc:
        raise RuntimeError(
            f"[index] HNSW materialization query failed on live client before persist: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    flush_persistent_chroma_after_upserts(client, resolved, emit=_log)
    explicit_client_persist(client, emit=_log)

    del collection
    gc.collect()
    time.sleep(2)

    del client
    gc.collect()
    time.sleep(0.25)

    reset_chroma_client_singleton()

    _log("[index] header.bin check after build")
    assert_hnsw_vector_artifacts_on_disk(resolved, phase="post-build-pre-reopen")
    log_resolved_header_bin_paths(resolved, emit=_log)

    _log("[index] Reopening client for validation")
    client_v = open_persistent_client(resolved)
    coll_v = None
    try:
        coll_v = client_v.get_collection(name=collection_name)
        reopened_n = coll_v.count()
        if reopened_n != final_n:
            raise RuntimeError(
                f"Reopened PersistentClient count mismatch: got {reopened_n}, expected {final_n} "
                "(store not fully durable after flush)."
            )
        if reopened_n < len(rows):
            raise RuntimeError(
                f"Reopened client undercount: {reopened_n} < built rows {len(rows)}"
            )

        assert_hnsw_vector_artifacts_on_disk(resolved, phase="post-build")

        # Staging dir may still have .build_in_progress until main() clears it before swap.
        assert_persist_structure_for_query(
            resolved,
            phase="post-upsert",
            require_no_build_markers=False,
        )

        _log("[index] Reopened client: validation query (top_k=1)")
        try:
            run_query_smoke_test_on_collection(coll_v, query_embedding=sample_emb)
        except Exception as exc:
            raise RuntimeError(
                f"[index] Reopened client test query failed — collection is not queryable: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        _log("[index] Post-build query OK")
        if chroma_segment_diagnostics:
            log_chroma_segment_diagnostics(
                resolved,
                collection_name,
                phase="index",
                emit=_log,
                reopen_smoke_query=False,
            )
    finally:
        if coll_v is not None:
            del coll_v
        del client_v
        gc.collect()

    query_test_ok = True
    _log(
        "[index] Post-build validation OK (reopened client, on-disk HNSW check, smoke query top_k=1)."
    )
    _log(
        f"[index] Summary: pickle records={len(records)}, valid rows={len(rows)}, skipped={skipped}, "
        f"collection={collection_name!r}"
    )
    return len(records), len(rows), inserted_or_updated, final_n, query_test_ok, sample_emb


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Populate a Chroma collection from precomputed embedding pickle."
    )
    parser.add_argument(
        "--input-pickle",
        default=str(root / "kg_normalized_embeddings.pkl"),
        help="Path to embedding pickle generated by build_embeddings.py",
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
        "--batch-size",
        type=int,
        default=1000,
        help="Upsert batch size (default: 1000)",
    )
    parser.add_argument(
        "--reset-collection",
        action="store_true",
        help=(
            "Delete only the target collection inside the persist directory before upserting. "
            "If the on-disk store is corrupt (HNSW header errors), use --reset-persist-directory instead."
        ),
    )
    parser.add_argument(
        "--wipe-persist-directory",
        action="store_true",
        help=(
            "DANGER: Remove the entire Chroma persist folder (all collections), then recreate an empty "
            "directory. Fixes corrupted/incomplete HNSW or SQLite files. Same as "
            "--reset-persist-directory. Requires --confirm-delete-all-chroma-files."
        ),
    )
    parser.add_argument(
        "--reset-persist-directory",
        action="store_true",
        help=(
            "Alias for --wipe-persist-directory: fully delete the broken persist directory tree "
            "(e.g. after 'Cannot open header file'), then rebuild. Requires "
            "--confirm-delete-all-chroma-files."
        ),
    )
    parser.add_argument(
        "--confirm-delete-all-chroma-files",
        action="store_true",
        help="Required with --wipe-persist-directory or --reset-persist-directory (safety).",
    )
    parser.add_argument(
        "--safe-rebuild",
        action="store_true",
        help=(
            "Optional intent flag. Replacing an existing live index still requires "
            "--confirm-delete-all-chroma-files. On Windows, builds are direct-to-live by default."
        ),
    )
    parser.add_argument(
        "--row-build-progress-every",
        type=int,
        default=50000,
        help="Log row-build progress every N pickle records (default: 50000).",
    )
    parser.add_argument(
        "--chroma-segment-diagnostics",
        action="store_true",
        help=(
            "After a successful post-build smoke query, print segment directory paths, "
            "all files per segment, SQLite segment ids, and HNSW header.bin presence."
        ),
    )
    parser.add_argument(
        "--chroma-diagnose-segments-only",
        action="store_true",
        help=(
            "Do not index: only print segment diagnostics for the resolved persist directory "
            "and run a reopened-client query smoke test. Implies --confirm-delete-all-chroma-files "
            "is NOT required. Use with --persist-directory / --collection-name as usual."
        ),
    )
    return parser.parse_args()


def _finalize_index_build_success(
    *,
    persist_directory: Path,
    collection_name: str,
    total_records: int,
    n_rows: int,
    indexed_rows: int,
    final_count: int | None,
    query_test_ok: bool,
    mode_banner: str,
) -> int:
    _log(mode_banner)
    _log(f"[index] Target persist directory: {persist_directory.resolve()}")
    _log(f"Input records read (pickle length): {total_records}")
    _log(f"Valid embedding rows indexed: {n_rows} (must equal upserts: {indexed_rows})")
    _log(f"Collection: {collection_name}")
    verify = describe_persist_state(persist_directory, collection_name)
    _log(f"[index] Post-build verify: collections={verify.get('available_collections')}")
    _log(f"[index] Post-build verify: target_count={verify.get('target_collection_count')}")
    if verify.get("likely_corrupt") or verify.get("chromadb_client_error"):
        _log(f"[index] WARNING: persist state unhealthy: {verify}")
        return 3
    _log("[index] Validation passed for live directory")
    _log("[index] ---------- Chroma Debug Summary ----------")
    _log(f"[index] persist_directory: {persist_directory.resolve()}")
    _log(f"[index] collection_name: {collection_name!r}")
    _log(f"[index] number_of_items_indexed: {indexed_rows}")
    _log(f"[index] collection_count: {final_count}")
    _log(f"[index] sample_query_test_success: {query_test_ok}")
    _log("[index] -----------------------------------------")
    _log("[index] Build completed successfully")
    return 0


def main() -> int:
    args = parse_args()
    input_pickle = Path(args.input_pickle).expanduser()
    if not input_pickle.is_absolute():
        input_pickle = (PROJECT_ROOT / input_pickle).resolve()
    else:
        input_pickle = input_pickle.resolve()
    persist_directory = resolve_persist_directory(args.persist_directory)
    collection_name = resolve_collection_name(args.collection_name)
    _log(f"[index] Resolved PROJECT_ROOT: {PROJECT_ROOT.resolve()}")
    _log(f"[index] Resolved embeddings path: {input_pickle}")
    _log(f"[index] Resolved Chroma persist directory: {persist_directory.resolve()}")
    print_final_resolved_chroma_settings(
        script_tag="index_chroma_from_embeddings",
        persist_path=persist_directory,
        collection_name=collection_name,
    )

    if getattr(args, "chroma_diagnose_segments_only", False):
        _log("[index] --chroma-diagnose-segments-only: scanning on-disk layout + optional query test")
        log_chroma_segment_diagnostics(
            persist_directory,
            collection_name,
            phase="index",
            emit=_log,
            reopen_smoke_query=True,
        )
        return 0

    if not input_pickle.is_file():
        raise FileNotFoundError(f"Input embedding pickle not found: {input_pickle}")

    live_sqlite = persist_directory.is_dir() and (persist_directory / "chroma.sqlite3").is_file()
    if live_sqlite and not args.confirm_delete_all_chroma_files:
        _log(
            "[index] ERROR: A live Chroma index already exists at the target path.\n"
            "Replace it only if you pass:\n"
            "  --confirm-delete-all-chroma-files\n"
            "(First-time install: no live index → no flag needed.)"
        )
        return 1

    use_atomic = use_atomic_staging_for_indexing()
    build_root: Path
    tmp_path: Path | None = None

    if use_atomic:
        _log("[index] Mode: atomic staging (temp directory + swap to live)")
        tmp_path = atomic_build_tmp_directory()
        build_root = tmp_path
        _log(f"[index] Staging directory: {tmp_path}")
        _log(f"[index] Live directory after successful swap: {persist_directory.resolve()}")
        if tmp_path.exists():
            _log("[index] Removing previous temp build directory (if any).")
            shutil.rmtree(tmp_path, ignore_errors=False)
        tmp_path.mkdir(parents=True, exist_ok=True)
    else:
        _log("[index] Mode: direct-to-live (Windows-safe; no temp swap)")
        _log(f"[index] Target persist directory: {persist_directory.resolve()}")
        build_root = persist_directory
        if live_sqlite and args.confirm_delete_all_chroma_files:
            _log(
                "[index] Deleting existing live directory because --confirm-delete-all-chroma-files "
                "was provided"
            )
            wipe_chroma_persist_directory(persist_directory, phase="index")
        elif not live_sqlite:
            persist_directory.mkdir(parents=True, exist_ok=True)
        _log("[index] Building collection directly in live directory")

    begin_index_build_marker(build_root, collection_name)
    try:
        total_records, n_rows, indexed_rows, final_count, query_test_ok, _sample_emb = build_collection(
            persist_directory=build_root,
            collection_name=collection_name,
            input_pickle=input_pickle,
            batch_size=args.batch_size,
            reset_collection=True,
            row_build_progress_every=args.row_build_progress_every,
            chroma_segment_diagnostics=bool(getattr(args, "chroma_segment_diagnostics", False)),
        )
    except (
        RuntimeError,
        ChromaPersistCorruptError,
        ChromaIndexIntegrityError,
        ValueError,
        OSError,
    ) as exc:
        end_index_build_marker(build_root)
        if use_atomic and tmp_path is not None:
            shutil.rmtree(tmp_path, ignore_errors=True)
            _log(f"[index] FAILED (live index unchanged): {exc}")
        else:
            gc.collect()
            time.sleep(0.15)
            _log(
                f"[index] FAILED (live directory may be partial — re-run with "
                f"--confirm-delete-all-chroma-files after fixing the error): {exc}"
            )
        _log(
            "[index] Example rebuild:\n"
            "  python -m dictionnaire.index_chroma_from_embeddings "
            "--confirm-delete-all-chroma-files"
        )
        return 2

    if n_rows == 0:
        end_index_build_marker(build_root)
        if use_atomic and tmp_path is not None:
            shutil.rmtree(tmp_path, ignore_errors=True)
            _log("[index] No rows indexed; temp directory removed. Live index unchanged.")
        else:
            _log("[index] No rows indexed.")
        return 0

    if not query_test_ok:
        end_index_build_marker(build_root)
        if use_atomic and tmp_path is not None:
            shutil.rmtree(tmp_path, ignore_errors=True)
        _log("[index] ABORT: post-build validation did not report query success.")
        return 2

    end_index_build_marker(build_root)
    gc.collect()
    time.sleep(0.25)

    if use_atomic and tmp_path is not None:
        try:
            atomic_swap_persist_directory(tmp_path=tmp_path, final_path=persist_directory, phase="index")
        except OSError as exc:
            _log(
                f"[index] FATAL: atomic swap failed — temp build may still exist at {tmp_path}: {exc}\n"
                "On Windows, swap often fails with WinError 32; indexing uses direct-to-live there "
                "by default. Close processes using the DB or set CHROMA_FORCE_DIRECT_INDEX=1."
            )
            return 4

    banner = (
        "[index] Mode: atomic staging — swap complete"
        if use_atomic
        else "[index] Mode: direct-to-live — build finished on live path"
    )
    return _finalize_index_build_success(
        persist_directory=persist_directory,
        collection_name=collection_name,
        total_records=total_records,
        n_rows=n_rows,
        indexed_rows=indexed_rows,
        final_count=final_count,
        query_test_ok=query_test_ok,
        mode_banner=banner,
    )


if __name__ == "__main__":
    raise SystemExit(main())
