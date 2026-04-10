"""Incremental KG dictionary synchronization package."""

from .config import SyncConfig
from .sync_dictionary import run_sync_pipeline

__all__ = ["SyncConfig", "run_sync_pipeline"]
