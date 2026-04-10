from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RemovePolicy = Literal["delete", "deprecate"]
SyncMode = Literal["incremental", "full"]


@dataclass
class SyncConfig:
    remove_policy: RemovePolicy = "deprecate"
    dry_run: bool = False
    mode: SyncMode = "incremental"
    prompt_version: str = "v1"
    max_llm_items: int = 10
    drop_label_identical_aliases: bool = True
    min_alias_length: int = 2
