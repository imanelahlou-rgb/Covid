"""
Single source of truth for local Chroma persistence settings.

Chroma 0.5.x in this project uses ``chromadb.PersistentClient(path=...)`` for on-disk storage.
Do not use ``chromadb.Client()`` for KGQA retrieval: it is non-persistent and will not see
indexed data.

Environment overrides (optional):
- ``CHROMA_PERSIST_DIRECTORY``: absolute or relative path to the Chroma data directory
- ``CHROMA_COLLECTION_NAME``: collection name (default ``kg_entities``)

Default on-disk folder under the project root is ``.\\chroma_kgqa_persistent_fresh`` (resolved via
``PROJECT_ROOT / "chroma_kgqa_persistent_fresh"``). CLI flags still override when provided.

On **non-Windows**, indexing may use ``PROJECT_ROOT / "chroma_build_tmp"`` and an atomic swap into
the final persist path.

On **Windows**, indexing uses **direct-to-live** by default (build straight into the final directory)
because ``chromadb`` keeps ``chroma.sqlite3`` open, so renaming/removing the staging folder during
swap often raises **WinError 32** (file in use).

Override: set ``CHROMA_FORCE_ATOMIC_STAGING=1`` to force staging+swap on Windows (may still fail
at swap time), or ``CHROMA_FORCE_DIRECT_INDEX=1`` on any OS to force direct-to-live.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

logger = logging.getLogger(__name__)

# Chroma 0.5.x PersistentLocalHnswSegment calls _persist() (persist_dirty + pickle) only when
# (adds + updates + invalid_ops) since the last persist reach hnsw:sync_threshold (default 1000).
# Explicit collection metadata + indexing-time query + persist + disk checks avoid pickle without
# header.bin (hnswlib "Cannot open header file" on reopen).
INDEXING_COLLECTION_HNSW_METADATA: dict[str, Any] = {
    "hnsw:space": "cosine",
    "hnsw:batch_size": 100,
    "hnsw:sync_threshold": 100,
    "hnsw:construction_ef": 200,
    "hnsw:M": 16,
}

_PERSISTENT_HNSW_ORIG_STOP: Any = None


def _chroma_echo(msg: str) -> None:
    """Print and log so CLI users see paths even without logging configuration."""
    print(msg, flush=True)
    logger.info("%s", msg.replace("\n", " "))

# Package directory: .../dictionnaire
_DICT_DIR = Path(__file__).resolve().parent
# Project root: parent of dictionnaire (folder containing eval_set_1.jsonl, etc.)
PROJECT_ROOT = _DICT_DIR.parent

DEFAULT_COLLECTION_NAME = "kg_entities"
# Default on-disk location under project root (canonical for indexing + retrieval unless overridden)
DEFAULT_RELATIVE_PERSIST_DIR = Path("chroma_kgqa_persistent_fresh")
# User-facing relative path (project root); matches ``DEFAULT_RELATIVE_PERSIST_DIR`` name
CANONICAL_PERSIST_DIRECTORY_RELATIVE = r".\chroma_kgqa_persistent_fresh"
# Staging directory for atomic index builds (under project root)
ATOMIC_BUILD_TMP_RELATIVE = Path("chroma_build_tmp")
CANONICAL_ATOMIC_BUILD_TMP_RELATIVE = r".\chroma_build_tmp"

CHROMA_ARGPARSE_PERSIST_HELP = (
    f"Chroma persist directory (default: {CANONICAL_PERSIST_DIRECTORY_RELATIVE} "
    "under project root, or env CHROMA_PERSIST_DIRECTORY)."
)
CHROMA_ARGPARSE_COLLECTION_HELP = (
    "Chroma collection name (default: kg_entities or CHROMA_COLLECTION_NAME)."
)


class ChromaPersistCorruptError(RuntimeError):
    """Raised when the on-disk store exists but cannot be opened (often HNSW/SQLite corruption)."""


class ChromaCollectionNotFoundError(RuntimeError):
    """Raised when the expected collection is missing from the persist directory."""

    def __init__(self, message: str, *, persist_path: Path, collection_name: str, available: list[str]):
        super().__init__(message)
        self.persist_path = persist_path
        self.collection_name = collection_name
        self.available_collections = available


class ChromaIndexIntegrityError(RuntimeError):
    """Raised when persist files indicate a partial/mixed/invalid Chroma store."""


RETRIEVAL_INDEX_BAD_MSG = "Index is corrupted or incomplete. Rebuild required."

# One successful smoke query per (persist path, collection) per process avoids repeated HNSW hits.
_RETRIEVAL_SMOKE_OK: set[tuple[str, str]] = set()


def atomic_build_tmp_directory() -> Path:
    """Directory used exclusively for in-progress Chroma builds before swap to final persist path."""
    return (PROJECT_ROOT / ATOMIC_BUILD_TMP_RELATIVE).resolve()


def use_atomic_staging_for_indexing() -> bool:
    """
    If True, index into ``chroma_build_tmp`` then swap into the live persist directory.

    False on Windows by default (avoids WinError 32 on locked ``chroma.sqlite3`` during swap).
    """
    env_atomic = (os.environ.get("CHROMA_FORCE_ATOMIC_STAGING") or "").strip().lower()
    if env_atomic in ("1", "true", "yes"):
        return True
    env_direct = (os.environ.get("CHROMA_FORCE_DIRECT_INDEX") or "").strip().lower()
    if env_direct in ("1", "true", "yes"):
        return False
    return platform.system().lower() != "windows"


def default_collection_name() -> str:
    return (os.environ.get("CHROMA_COLLECTION_NAME") or DEFAULT_COLLECTION_NAME).strip()


def default_persist_directory() -> Path:
    if not PROJECT_ROOT.is_dir():
        raise FileNotFoundError(f"Project root directory not found: {PROJECT_ROOT}")
    env = (os.environ.get("CHROMA_PERSIST_DIRECTORY") or "").strip()
    if env:
        env_path = Path(env).expanduser()
        if not env_path.is_absolute():
            env_path = PROJECT_ROOT / env_path
        return env_path.resolve()
    return (PROJECT_ROOT / DEFAULT_RELATIVE_PERSIST_DIR).resolve()


def resolve_persist_directory(cli_value: str | Path | None) -> Path:
    """
    Resolve the directory used for ``PersistentClient``.

    Precedence: CLI/value argument, then ``CHROMA_PERSIST_DIRECTORY``, then project default.
    """
    if cli_value is not None and str(cli_value).strip():
        p = Path(cli_value).expanduser()
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p.resolve()
    return default_persist_directory()


def resolve_collection_name(cli_value: str | None) -> str:
    if cli_value is not None and str(cli_value).strip():
        return str(cli_value).strip()
    return default_collection_name()


def log_chroma_settings(*, persist_path: Path, collection_name: str, phase: str) -> None:
    _chroma_echo(f"Chroma [{phase}] Using persist directory: {persist_path}")
    _chroma_echo(f"Chroma [{phase}] Using collection name: {collection_name!r}")


def open_persistent_client(persist_path: Path) -> Any:
    """Single entry point for ``chromadb.PersistentClient`` on a resolved on-disk path."""
    import chromadb

    return chromadb.PersistentClient(path=str(persist_path.resolve()))


def flush_persistent_chroma_after_upserts(
    client: Any,
    persist_path: Path,
    *,
    emit: Callable[[str], None] | None = None,
) -> None:
    """
    Best-effort durability after large upserts: optional ``persist``/``flush`` on the client API,
    then SQLite WAL checkpoint so vector metadata is coherent on disk before handles are released.
    """
    log = emit or _chroma_echo
    for target, label in ((client, "client"), (getattr(client, "_server", None), "server")):
        if target is None:
            continue
        for name in ("persist", "flush", "sync"):
            fn = getattr(target, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    log(f"[index] Chroma {label}.{name}() skipped: {type(exc).__name__}: {exc}")
    db = persist_path.resolve() / "chroma.sqlite3"
    if db.is_file():
        try:
            import sqlite3

            conn = sqlite3.connect(str(db), timeout=120.0)
            try:
                conn.execute("PRAGMA wal_checkpoint(FULL)")
            finally:
                conn.close()
        except Exception as exc:
            log(f"[index] SQLite WAL checkpoint skipped: {type(exc).__name__}: {exc}")
    log("[index] Persist flushed")


def explicit_client_persist(client: Any, *, emit: Callable[[str], None] | None = None) -> None:
    """Call ``client.persist()`` when available (explicit durability hint after indexing)."""
    log = emit or _chroma_echo
    fn = getattr(client, "persist", None)
    if callable(fn):
        try:
            fn()
        except Exception as exc:
            log(f"[index] client.persist() raised: {type(exc).__name__}: {exc}")


def reset_chroma_client_singleton() -> None:
    """
    Drop Chroma's in-process singleton so the next ``PersistentClient`` reopens files from disk.

    Without this, the old ``ServerAPI`` can keep HNSW/SQLite handles open; a new client may still
    share state and hide persistence bugs (and block clean reopen on Windows).
    """
    try:
        from chromadb.api.client import SharedSystemClient

        clear = getattr(SharedSystemClient, "clear_system_cache", None)
        if callable(clear):
            clear()
    except Exception:
        pass


def install_persistent_hnsw_stop_finalize_patch() -> Callable[[], None]:
    """
    Monkeypatch ``PersistentLocalHnswSegment.stop`` so the last buffered batch is applied and
    ``_persist()`` runs before file handles close.

    Upstream Chroma 0.5.x does not flush ``_curr_batch`` or force a final persist on stop; combined
    with the default ``hnsw:sync_threshold`` of 1000, this can leave ``index_metadata.pickle`` out
    of sync with ``header.bin`` or skip writing HNSW binaries until too late — then reopen hits
    hnswlib ``RuntimeError: Cannot open header file`` (common on Windows direct-to-live builds).
    """
    global _PERSISTENT_HNSW_ORIG_STOP
    from chromadb.segment.impl.vector import local_persistent_hnsw as plh
    from chromadb.segment.impl.vector.batch import Batch
    from chromadb.utils.read_write_lock import WriteRWLock

    if _PERSISTENT_HNSW_ORIG_STOP is None:
        _PERSISTENT_HNSW_ORIG_STOP = plh.PersistentLocalHnswSegment.stop

    def _patched_stop(self: Any) -> None:
        try:
            with WriteRWLock(self._lock):
                if len(self._curr_batch) > 0:
                    self._apply_batch(self._curr_batch)
                    self._curr_batch = Batch()
                    if self._brute_force_index is not None:
                        self._brute_force_index.clear()
                if getattr(self, "_index_initialized", False) and self._index is not None:
                    self._persist()
        except Exception as exc:
            _chroma_echo(
                f"[index] Persistent HNSW pre-stop finalize: {type(exc).__name__}: {exc}"
            )
        _PERSISTENT_HNSW_ORIG_STOP(self)

    plh.PersistentLocalHnswSegment.stop = _patched_stop  # type: ignore[method-assign]

    def _uninstall() -> None:
        plh.PersistentLocalHnswSegment.stop = _PERSISTENT_HNSW_ORIG_STOP  # type: ignore[method-assign]

    return _uninstall


def _list_files_in_segment_dir(segment_dir: Path) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    try:
        for p in sorted(segment_dir.rglob("*"), key=lambda x: str(x).lower()):
            if p.is_file():
                try:
                    out.append((str(p.relative_to(segment_dir)).replace("\\", "/"), p.stat().st_size))
                except OSError:
                    continue
    except OSError:
        pass
    return out


def _segment_hnsw_core_status(segment_dir: Path) -> dict[str, Any]:
    header = segment_dir / "header.bin"
    pickle_path = segment_dir / "index_metadata.pickle"
    files = _list_files_in_segment_dir(segment_dir)
    return {
        "segment_dir_resolved": str(segment_dir.resolve()),
        "has_header_bin": header.is_file() and header.stat().st_size > 0,
        "header_bin_size": header.stat().st_size if header.is_file() else 0,
        "has_index_metadata_pickle": pickle_path.is_file(),
        "pickle_size": pickle_path.stat().st_size if pickle_path.is_file() else 0,
        "file_count": len(files),
        "files": files,
    }


def log_chroma_segment_diagnostics(
    persist_path: Path,
    collection_name: str | None,
    *,
    phase: str = "diagnostics",
    emit: Callable[[str], None] | None = None,
    reopen_smoke_query: bool = True,
) -> dict[str, Any]:
    """
    Print resolved segment paths, file listings, HNSW/header presence, and optionally run
    ``get_collection`` + a top_k=1 query on a reopened ``PersistentClient``.
    """
    log = emit or _chroma_echo
    root = persist_path.resolve()
    log(f"[{phase}] Chroma persist root (resolved): {root}")
    segs = _segment_like_dirs(root)
    log(f"[{phase}] Segment-like directories (top-level UUID folders): {len(segs)}")
    segment_ids: list[str] = [d.name for d in segs]
    log(f"[{phase}] Segment directory names (ids): {segment_ids}")
    reports: list[dict[str, Any]] = []
    for d in segs:
        rep = _segment_hnsw_core_status(d)
        reports.append(rep)
        log(f"[{phase}] --- Segment {d.name!r} ---")
        log(f"[{phase}]     Path: {rep['segment_dir_resolved']}")
        log(f"[{phase}]     header.bin present: {rep['has_header_bin']} (size={rep['header_bin_size']})")
        log(f"[{phase}]     index_metadata.pickle present: {rep['has_index_metadata_pickle']} (size={rep['pickle_size']})")
        log(f"[{phase}]     All files ({rep['file_count']}):")
        for rel, sz in rep["files"]:
            log(f"[{phase}]         {rel}  ({sz} bytes)")
        exp = ("header.bin", "data_level0.bin", "length.bin", "link_lists.bin")
        missing = [n for n in exp if not (d / n).is_file()]
        if rep["has_index_metadata_pickle"] and missing:
            log(f"[{phase}]     Expected HNSW binaries missing vs cookbook layout: {missing}")
    sqlite_segments: list[dict[str, Any]] = []
    db_path = root / "chroma.sqlite3"
    if db_path.is_file():
        try:
            import sqlite3
            import uuid as _uuid

            conn = sqlite3.connect(str(db_path))
            try:
                has_segments = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='segments' LIMIT 1"
                ).fetchone()
                if not has_segments:
                    log(f"[{phase}] SQLite: no segments table (unexpected schema)")
                    rows = []
                else:
                    rows = conn.execute(
                        "SELECT id, scope, type FROM segments ORDER BY id"
                    ).fetchall()
                for rid, scope, seg_type in rows:
                    if isinstance(rid, bytes) and len(rid) == 16:
                        sid = str(_uuid.UUID(bytes=rid))
                    else:
                        sid = str(rid)
                    sqlite_segments.append(
                        {"id": sid, "scope": str(scope), "type": str(seg_type)}
                    )
                log(f"[{phase}] SQLite segments table rows: {len(sqlite_segments)}")
                for row in sqlite_segments:
                    log(
                        f"[{phase}]     segment id={row['id']!r} scope={row['scope']!r} type={row['type']!r}"
                    )
            finally:
                conn.close()
        except Exception as exc:
            log(f"[{phase}] SQLite segment listing skipped: {type(exc).__name__}: {exc}")
    out: dict[str, Any] = {
        "persist_root": str(root),
        "segment_ids_top_level": segment_ids,
        "segment_reports": reports,
        "sqlite_segments": sqlite_segments,
        "reopen_query_ok": None,
        "reopen_query_error": None,
    }
    if reopen_smoke_query and collection_name and db_path.is_file():
        client: Any = None
        coll: Any = None
        try:
            client = open_persistent_client(root)
            coll = client.get_collection(name=collection_name)
            n = coll.count()
            log(f"[{phase}] Reopened collection {collection_name!r} count()={n}")
            sample = coll.get(limit=1, include=["embeddings"])
            embs = sample.get("embeddings") or []
            emb = embs[0] if embs else None
            if emb is None:
                raise ChromaIndexIntegrityError("No embedding for smoke query")
            coll.query(
                query_embeddings=[list(emb)],
                n_results=1,
                include=["distances"],
            )
            log(f"[{phase}] Reopened client query smoke OK (top_k=1)")
            out["reopen_query_ok"] = True
        except Exception as exc:
            out["reopen_query_ok"] = False
            out["reopen_query_error"] = f"{type(exc).__name__}: {exc}"
            log(f"[{phase}] Reopened client query FAILED: {out['reopen_query_error']}")
        finally:
            if coll is not None:
                del coll
            if client is not None:
                del client
    return out


def assert_hnsw_vector_artifacts_on_disk(persist_path: Path, *, phase: str = "index") -> None:
    """
    Ensure persistent HNSW on-disk layout matches what hnswlib ``load_index`` expects.

    Chroma writes ``index_metadata.pickle`` and (when persisted) ``header.bin``, ``data_level0.bin``,
    etc. A pickle without ``header.bin`` produces ``RuntimeError: Cannot open header file`` on
    reopen — do not treat ``index_metadata.pickle`` alone as sufficient.
    """
    root = persist_path.resolve()
    segs = _segment_like_dirs(root)
    if not segs:
        msg = (
            f"No Chroma segment directories under {root}; HNSW may not have been written. "
            "Rebuild after ensuring the persist path is writable."
        )
        _chroma_echo(msg)
        raise ChromaIndexIntegrityError(msg)
    pickle_dirs = [d for d in segs if (d / "index_metadata.pickle").is_file()]
    if pickle_dirs:
        bad = [
            d
            for d in pickle_dirs
            if not (d / "header.bin").is_file() or (d / "header.bin").stat().st_size <= 0
        ]
        if bad:
            names = ", ".join(repr(d.name) for d in bad)
            msg = (
                f"Persistent HNSW metadata without readable header.bin under segment dir(s): {names}. "
                f"Root: {root}. This matches hnswlib 'Cannot open header file' on query — "
                "ensure indexing runs materialization query + persist, and only chroma-hnswlib is installed."
            )
            _chroma_echo(msg)
            raise ChromaIndexIntegrityError(msg)
        for d in pickle_dirs:
            _chroma_echo(
                f"Chroma [{phase}] On-disk HNSW core files OK under segment {d.name!r} "
                f"(header.bin + index_metadata.pickle)."
            )
        return
    for d in segs:
        hp = d / "header.bin"
        if hp.is_file() and hp.stat().st_size > 0:
            _chroma_echo(
                f"Chroma [{phase}] On-disk HNSW header.bin found under segment {d.name!r} "
                "(no pickle yet — early build stage)."
            )
            return
    msg = (
        f"No index_metadata.pickle + header.bin pair under segment dirs in {root}. "
        f"Checked {len(segs)} folder(s); query may fail with 'Cannot open header file'."
    )
    _chroma_echo(msg)
    raise ChromaIndexIntegrityError(msg)


def log_resolved_header_bin_paths(
    persist_path: Path,
    *,
    emit: Callable[[str], None] | None = None,
) -> None:
    """Log absolute paths to non-empty ``header.bin`` files under segment UUID directories."""
    log = emit or _chroma_echo
    root = persist_path.resolve()
    for d in _segment_like_dirs(root):
        hb = d / "header.bin"
        if hb.is_file() and hb.stat().st_size > 0:
            log(f"[index] segment directory: {d.resolve()}")
            log(f"[index] header.bin path: {hb.resolve()} ({hb.stat().st_size} bytes)")


def print_final_resolved_chroma_settings(
    *,
    script_tag: str,
    persist_path: Path,
    collection_name: str,
    stream: TextIO | None = None,
) -> None:
    """Print final resolved persist path and collection for CLI entrypoints."""
    out = stream or sys.stdout
    print(
        f"[{script_tag}] Resolved PROJECT_ROOT: {PROJECT_ROOT.resolve()}",
        file=out,
        flush=True,
    )
    print(
        f"[{script_tag}] Final resolved Chroma persist directory: {persist_path.resolve()}",
        file=out,
        flush=True,
    )
    print(
        f"[{script_tag}] Final resolved Chroma collection name: {collection_name!r}",
        file=out,
        flush=True,
    )


def list_collection_names(client: Any) -> list[str]:
    """Return sorted collection names from a Chroma ClientAPI instance."""
    cols: Sequence[Any] = client.list_collections()
    names = [str(c.name) for c in cols]
    return sorted(names)


def _looks_like_chroma_corruption(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    keys = (
        "cannot open header",
        "header file",
        "hnsw",
        "corrupt",
        "sqlite",
        "database disk image",
        "malformed",
    )
    return any(k in msg for k in keys)


BUILD_IN_PROGRESS_MARKER = ".build_in_progress"
# Legacy marker from earlier versions; still treated as "index not ready"
_LEGACY_BUILD_MARKER_FILE = ".kgqa_index_build_in_progress.json"
_LEGACY_LAYOUT_MARKERS = (
    "chroma-collections.parquet",
    "chroma-embeddings.parquet",
    "index",
)


def _segment_like_dirs(persist_path: Path) -> list[Path]:
    dirs: list[Path] = []
    for p in persist_path.iterdir():
        if p.is_dir():
            name = p.name
            # Chroma 0.5.x segment folders are UUID-like and can contain HNSW data.
            if "-" in name and len(name) >= 16:
                dirs.append(p)
    return dirs


def _segment_has_index_files(segment_dir: Path) -> bool:
    try:
        for p in segment_dir.rglob("*"):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in {".bin", ".hnsw", ".idx"}:
                with p.open("rb"):
                    pass
                return True
            if p.name.lower() in {"header.bin", "data_level0.bin", "length.bin", "link_lists.bin"}:
                with p.open("rb"):
                    pass
                return True
    except OSError:
        return False
    return False


def _persist_layout_summary(persist_path: Path) -> dict[str, Any]:
    sqlite_path = persist_path / "chroma.sqlite3"
    legacy_hits = [n for n in _LEGACY_LAYOUT_MARKERS if (persist_path / n).exists()]
    seg_dirs = _segment_like_dirs(persist_path) if persist_path.is_dir() else []
    return {
        "sqlite_path": sqlite_path,
        "has_sqlite": sqlite_path.is_file(),
        "legacy_markers": legacy_hits,
        "segment_dirs": seg_dirs,
    }


def begin_index_build_marker(persist_path: Path, _collection_name: str) -> Path:
    """Create ``.build_in_progress`` so retrieval can refuse a half-built directory."""
    persist_path.mkdir(parents=True, exist_ok=True)
    marker = persist_path / BUILD_IN_PROGRESS_MARKER
    marker.write_bytes(b"")
    return marker


def end_index_build_marker(persist_path: Path) -> None:
    """Remove build markers (success or failure cleanup)."""
    for name in (BUILD_IN_PROGRESS_MARKER, _LEGACY_BUILD_MARKER_FILE):
        p = persist_path / name
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass


def _build_markers_present(persist_path: Path) -> list[str]:
    names: list[str] = []
    if (persist_path / BUILD_IN_PROGRESS_MARKER).exists():
        names.append(BUILD_IN_PROGRESS_MARKER)
    if (persist_path / _LEGACY_BUILD_MARKER_FILE).exists():
        names.append(_LEGACY_BUILD_MARKER_FILE)
    return names


def _persist_has_non_sqlite_data_files(persist_path: Path) -> bool:
    """
    True if the store contains Chroma data beyond an empty metadata DB alone.

    Chroma 0.5.x normally writes ``chroma.sqlite3`` plus additional on-disk segments; an
    interrupted build can leave sqlite with no vector payload — we treat that as incomplete.
    """
    root = persist_path.resolve()
    sqlite = root / "chroma.sqlite3"
    skip_names = {
        BUILD_IN_PROGRESS_MARKER,
        _LEGACY_BUILD_MARKER_FILE,
        "chroma.sqlite3",
    }
    try:
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if rel.parts and rel.parts[0].startswith("."):
                continue
            if p.name in skip_names and p.parent.resolve() == root:
                continue
            try:
                if p.stat().st_size > 0:
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def summarize_index_on_disk(persist_path: Path) -> dict[str, Any]:
    """Structured layout summary for health checks (no collection open required)."""
    layout = _persist_layout_summary(persist_path)
    seg_dirs = layout["segment_dirs"]
    n_segments = len(seg_dirs)
    index_like = False
    if seg_dirs:
        for d in seg_dirs:
            hb = d / "header.bin"
            if hb.is_file() and hb.stat().st_size > 0:
                index_like = True
                break
        if not index_like:
            index_like = any(_segment_has_index_files(d) for d in seg_dirs)
    return {
        "persist_path_resolved": str(persist_path.resolve()),
        "build_markers": _build_markers_present(persist_path) if persist_path.is_dir() else [],
        "has_sqlite": layout["has_sqlite"],
        "sqlite_path": str(layout["sqlite_path"]),
        "segment_directory_count": n_segments,
        "segment_index_files_detected": index_like,
        "non_sqlite_data_files_present": _persist_has_non_sqlite_data_files(persist_path)
        if persist_path.is_dir()
        else False,
        "legacy_layout_markers": layout["legacy_markers"],
    }


def assert_persist_structure_for_query(
    persist_path: Path,
    *,
    phase: str = "query",
    require_no_build_markers: bool = True,
) -> None:
    """
    Pre-open checks: directory exists, sqlite readable, no legacy layout mix.

    If ``require_no_build_markers`` is True (default), refuse ``.build_in_progress`` — required
    for **live** persist dirs used by retrieval. Set False when validating **staging**
    (``chroma_build_tmp``) after upsert: the marker is intentionally present until atomic swap.
    """
    if not persist_path.is_dir():
        msg = (
            f"Chroma persist directory does not exist: {persist_path}\n"
            "Run indexing first with matching --persist-directory and --collection-name."
        )
        _chroma_echo(msg)
        raise FileNotFoundError(msg)

    if require_no_build_markers:
        markers = _build_markers_present(persist_path)
        if markers:
            msg = (
                f"{RETRIEVAL_INDEX_BAD_MSG}\n"
                f"Persist path: {persist_path}\n"
                f"Build marker(s) present (index not ready): {markers}"
            )
            _chroma_echo(msg)
            raise ChromaIndexIntegrityError(msg)

    layout = _persist_layout_summary(persist_path)
    if layout["legacy_markers"] and layout["has_sqlite"]:
        msg = (
            f"{RETRIEVAL_INDEX_BAD_MSG}\n"
            "Chroma persist directory mixes legacy and current layouts.\n"
            f"Persist path: {persist_path}\n"
            f"Legacy markers: {layout['legacy_markers']}"
        )
        _chroma_echo(msg)
        raise ChromaIndexIntegrityError(msg)
    if not layout["has_sqlite"]:
        msg = (
            f"{RETRIEVAL_INDEX_BAD_MSG}\n"
            f"Missing Chroma metadata database: {layout['sqlite_path']}"
        )
        _chroma_echo(msg)
        raise ChromaIndexIntegrityError(msg)
    try:
        with layout["sqlite_path"].open("rb"):
            pass
    except OSError as exc:
        msg = f"{RETRIEVAL_INDEX_BAD_MSG}\nSQLite not readable: {layout['sqlite_path']}\n{exc}"
        _chroma_echo(msg)
        raise ChromaIndexIntegrityError(msg) from exc

    _chroma_echo(
        f"Chroma [{phase}] Persist structure checks passed (sqlite present; "
        "query smoke test will verify the vector index)."
    )


def run_query_smoke_test_on_collection(collection: Any, *, query_embedding: list[float] | None = None) -> None:
    """
    Mandatory lightweight retrieval check: ``query`` with top_k=1 must succeed and return distances.

    If ``query_embedding`` is omitted, uses the first stored embedding from a ``get(limit=1)``.
    """
    emb = query_embedding
    if emb is None:
        sample = collection.get(limit=1, include=["embeddings"])
        embeddings = sample.get("embeddings")
        if embeddings is None:
            embeddings = []
        if len(embeddings) == 0 or (hasattr(embeddings[0], '__len__') and len(embeddings[0]) == 0):
            msg = f"{RETRIEVAL_INDEX_BAD_MSG}\nCould not read a sample embedding for smoke query."
            _chroma_echo(msg)
            raise ChromaIndexIntegrityError(msg)
        emb = embeddings[0]
    try:
        raw = collection.query(
            query_embeddings=[emb],
            n_results=1,
            include=["metadatas", "distances"],
        )
        dists = raw.get("distances") or [[]]
        if not dists or not dists[0]:
            msg = f"{RETRIEVAL_INDEX_BAD_MSG}\nSmoke query returned no distances."
            _chroma_echo(msg)
            raise ChromaIndexIntegrityError(msg)
    except ChromaIndexIntegrityError:
        raise
    except Exception as exc:
        msg = f"{RETRIEVAL_INDEX_BAD_MSG}\nSmoke query failed: {type(exc).__name__}: {exc}"
        _chroma_echo(msg)
        if _looks_like_chroma_corruption(exc):
            raise ChromaPersistCorruptError(msg) from exc
        raise ChromaIndexIntegrityError(msg) from exc


def atomic_swap_persist_directory(*, tmp_path: Path, final_path: Path, phase: str = "swap") -> None:
    """
    Replace ``final_path`` with the fully built tree at ``tmp_path`` (``tmp_path`` removed).

    On failure after removing ``final_path``, raises — caller should restore from backup if needed.
    """
    tmp_path = tmp_path.resolve()
    final_path = final_path.resolve()
    if tmp_path == final_path:
        raise ValueError("atomic_swap: tmp_path and final_path must differ")
    _chroma_echo(f"Chroma [{phase}] Atomically promoting build: {tmp_path} -> {final_path}")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if final_path.is_dir():
        shutil.rmtree(final_path, ignore_errors=False)
    shutil.move(str(tmp_path), str(final_path))
    _chroma_echo(f"Chroma [{phase}] Live index directory is now: {final_path}")


# Backwards-compatible name for callers that still reference the old helper
def assert_persist_integrity_for_query(
    persist_path: Path,
    collection_name: str,
    *,
    phase: str = "query",
    require_no_build_markers: bool = True,
) -> None:
    """File-level checks only; collection query smoke test runs in ``get_collection_for_query``."""
    del collection_name
    assert_persist_structure_for_query(
        persist_path,
        phase=phase,
        require_no_build_markers=require_no_build_markers,
    )


def wipe_chroma_persist_directory(persist_path: Path, *, phase: str = "wipe") -> None:
    """
    Delete the entire Chroma persist directory and recreate an empty folder.

    Use when ``delete_collection`` left broken HNSW segments or you see
    ``RuntimeError: Cannot open header file``. Chroma 0.5.x stores SQLite + HNSW under this path.
    """
    persist_path = persist_path.resolve()
    _chroma_echo(f"Chroma [{phase}] FULL WIPE of persist directory: {persist_path}")
    if persist_path.is_dir():
        try:
            shutil.rmtree(persist_path, ignore_errors=False)
        except OSError as exc:
            msg = (
                f"Could not remove persist directory (Windows: file may be locked by another process): "
                f"{persist_path}\n{type(exc).__name__}: {exc}\n"
                "Close other Python shells / IDEs using this Chroma path, then retry."
            )
            _chroma_echo(msg)
            raise
        _chroma_echo(f"Chroma [{phase}] Removed directory tree (complete).")
    persist_path.mkdir(parents=True, exist_ok=True)
    _chroma_echo(f"Chroma [{phase}] Created empty persist directory: {persist_path}")


def get_or_create_collection_for_index(
    persist_path: Path,
    collection_name: str,
    *,
    reset_collection: bool,
    phase: str = "index",
) -> tuple[Any, Any]:
    """
    Persistent client for indexing: optionally reset, then ``get_or_create_collection``.

    ``reset_collection`` deletes only the named collection inside the persist directory.
    For corrupted HNSW/SQLite state, use ``wipe_chroma_persist_directory`` before indexing.
    """
    log_chroma_settings(persist_path=persist_path, collection_name=collection_name, phase=phase)
    persist_path.mkdir(parents=True, exist_ok=True)
    try:
        client = open_persistent_client(persist_path)
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"Chroma persist directory appears unreadable/corrupt: {persist_path}\n"
                f"Error: {type(exc).__name__}: {exc}\n"
                "Recovery: wipe the persist folder and re-index, e.g.\n"
                "  python -m dictionnaire.index_chroma_from_embeddings "
                "--reset-persist-directory --confirm-delete-all-chroma-files\n"
                "(then run indexing again without reset for normal updates.)"
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        raise

    try:
        available = list_collection_names(client)
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"Chroma failed listing collections (possible corrupt store): {persist_path}\n"
                f"Error: {type(exc).__name__}: {exc}\n"
                "Try a full persist reset + rebuild (see --reset-persist-directory on index script)."
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        raise
    _chroma_echo(f"Chroma [{phase}] Available collections (before index op): {available}")

    if reset_collection:
        _chroma_echo(f"Chroma [{phase}] --reset-collection: deleting {collection_name!r} if present")
        try:
            client.delete_collection(name=collection_name)
            _chroma_echo(f"Chroma [{phase}] Deleted collection {collection_name!r}")
        except Exception as exc:
            _chroma_echo(
                f"Chroma [{phase}] Collection delete skipped or failed (ok if absent): "
                f"{type(exc).__name__}: {exc}"
            )
        try:
            available = list_collection_names(client)
        except Exception as exc:
            if _looks_like_chroma_corruption(exc):
                msg = (
                    f"Chroma unstable after delete_collection (corrupt store?): {persist_path}\n"
                    f"Error: {type(exc).__name__}: {exc}\n"
                    "Use --reset-persist-directory --confirm-delete-all-chroma-files for a clean rebuild."
                )
                _chroma_echo(msg)
                raise ChromaPersistCorruptError(msg) from exc
            raise
        _chroma_echo(f"Chroma [{phase}] Available collections after delete: {available}")

    if collection_name in available and not reset_collection:
        _chroma_echo(
            f"Chroma [{phase}] Reusing existing collection {collection_name!r} "
            f"(upsert will add/update rows; use --reset-collection to wipe first)."
        )
    else:
        _chroma_echo(
            f"Chroma [{phase}] Creating new collection {collection_name!r} via get_or_create_collection"
        )

    try:
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata=dict(INDEXING_COLLECTION_HNSW_METADATA),
        )
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"Chroma get_or_create_collection failed (corrupt index?): {exc}\n"
                f"Persist path: {persist_path}\n"
                "Try: index script with --reset-persist-directory --confirm-delete-all-chroma-files"
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        raise
    try:
        n = collection.count()
        _chroma_echo(
            f"Chroma [{phase}] Collection {collection_name!r} row count before this upsert: {n}"
        )
    except Exception as exc:
        _chroma_echo(
            f"Chroma [{phase}] Collection {collection_name!r} ready (count failed: {type(exc).__name__}: {exc})"
        )
    return client, collection


def get_collection_for_query(
    persist_path: Path,
    collection_name: str,
    *,
    phase: str = "query",
) -> Any:
    """
    Open a persistent client and return an existing collection, or raise with diagnostics.

    The persist directory must exist and already contain the collection (run indexing first).
    """
    log_chroma_settings(persist_path=persist_path, collection_name=collection_name, phase=phase)

    assert_persist_structure_for_query(persist_path, phase=phase)

    try:
        client = open_persistent_client(persist_path)
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"Chroma persist directory unreadable (corrupt?): {persist_path}\n"
                f"Error: {type(exc).__name__}: {exc}\n"
                "Rebuild: python -m dictionnaire.index_chroma_from_embeddings "
                "--reset-persist-directory --confirm-delete-all-chroma-files"
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        raise

    try:
        available = list_collection_names(client)
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"Chroma list_collections failed (corrupt store?): {persist_path}\n"
                f"Error: {type(exc).__name__}: {exc}"
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        raise
    _chroma_echo(f"Chroma [{phase}] Available collections: {available}")

    if collection_name not in available:
        msg = (
            f"Chroma collection {collection_name!r} not found under persist directory:\n"
            f"  {persist_path}\n"
            f"Available collections: {available}\n"
            f"Fix: index into this directory with the same collection name, e.g.:\n"
            f"  python -m dictionnaire.index_chroma_from_embeddings "
            f'--persist-directory "{persist_path}" --collection-name {collection_name}\n'
            f"Or set CHROMA_PERSIST_DIRECTORY / CHROMA_COLLECTION_NAME to match your index run."
        )
        _chroma_echo(msg)
        raise ChromaCollectionNotFoundError(
            msg,
            persist_path=persist_path,
            collection_name=collection_name,
            available=available,
        )

    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"Chroma get_collection failed for {collection_name!r} (corrupt HNSW/SQLite?): {exc}\n"
                f"Persist path: {persist_path}\n"
                "Rebuild with full persist reset (see index script --reset-persist-directory)."
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        raise
    try:
        n = collection.count()
        _chroma_echo(f"Chroma [{phase}] Opened collection {collection_name!r} (count={n})")
    except Exception as exc:
        if _looks_like_chroma_corruption(exc):
            msg = (
                f"{RETRIEVAL_INDEX_BAD_MSG}\n"
                f"collection.count() failed for {collection_name!r}: {type(exc).__name__}: {exc}\n"
                f"Persist path: {persist_path}"
            )
            _chroma_echo(msg)
            raise ChromaPersistCorruptError(msg) from exc
        msg = (
            f"{RETRIEVAL_INDEX_BAD_MSG}\n"
            f"collection.count() failed: {type(exc).__name__}: {exc}"
        )
        _chroma_echo(msg)
        raise ChromaIndexIntegrityError(msg) from exc

    if n <= 0:
        msg = f"{RETRIEVAL_INDEX_BAD_MSG}\nCollection {collection_name!r} is empty (count=0)."
        _chroma_echo(msg)
        raise ChromaIndexIntegrityError(msg)

    smoke_key = (str(persist_path.resolve()), collection_name)
    if smoke_key not in _RETRIEVAL_SMOKE_OK:
        run_query_smoke_test_on_collection(collection)
        _RETRIEVAL_SMOKE_OK.add(smoke_key)
        _chroma_echo(f"Chroma [{phase}] Retrieval smoke query OK (top_k=1).")
    else:
        _chroma_echo(f"Chroma [{phase}] Skipping repeat smoke query (already verified this process).")
    return collection


def describe_persist_state(persist_path: Path, collection_name: str) -> dict[str, Any]:
    """Return a small dict for CLI diagnostics (no collection handle required)."""
    out: dict[str, Any] = {
        "persist_path_resolved": str(persist_path.resolve()),
        "collection_name": collection_name,
        "persist_path_exists": persist_path.is_dir(),
        "available_collections": [],
        "target_collection_exists": False,
        "target_collection_count": None,
        "chromadb_client_error": None,
        "likely_corrupt": False,
        "integrity_ok": False,
        "integrity_error": None,
    }
    if not persist_path.is_dir():
        return out
    try:
        client = open_persistent_client(persist_path)
    except Exception as ex:
        out["chromadb_client_error"] = repr(ex)
        out["likely_corrupt"] = _looks_like_chroma_corruption(ex)
        return out
    try:
        names = list_collection_names(client)
    except Exception as ex:
        out["chromadb_client_error"] = repr(ex)
        out["likely_corrupt"] = _looks_like_chroma_corruption(ex)
        return out
    out["available_collections"] = names
    out["target_collection_exists"] = collection_name in names
    if out["target_collection_exists"]:
        try:
            coll = client.get_collection(name=collection_name)
            out["target_collection_count"] = coll.count()
        except Exception as ex:
            out["target_collection_count_error"] = repr(ex)
            out["likely_corrupt"] = _looks_like_chroma_corruption(ex)
    try:
        assert_persist_integrity_for_query(persist_path, collection_name, phase="diagnose")
        out["integrity_ok"] = True
    except Exception as ex:
        out["integrity_ok"] = False
        out["integrity_error"] = repr(ex)
        out["likely_corrupt"] = out["likely_corrupt"] or _looks_like_chroma_corruption(ex)
    return out
