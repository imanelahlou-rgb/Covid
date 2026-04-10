"""
Runtime configuration for hybrid mention extraction (rule-based + optional ERNIE/NER).

Model defaults use a small token-classification checkpoint that is widely compatible
with Hugging Face ``transformers`` on CPU. Replace ``ERNIE_MODEL_NAME_OR_PATH`` with
a local or Hub ERNIE (or any AutoModelForTokenClassification) path without changing
call sites.
"""

from __future__ import annotations

import os

# Extraction mode: enable/disable each source independently.
ENABLE_RULE_BASED_EXTRACTION: bool = os.environ.get(
    "ENABLE_RULE_BASED_EXTRACTION", "true"
).lower() in ("1", "true", "yes")

ENABLE_ERNIE_EXTRACTION: bool = os.environ.get(
    "ENABLE_ERNIE_EXTRACTION", "true"
).lower() in ("1", "true", "yes")

# Token-classification model id or local directory (ERNIE-compatible checkpoints work here).
ERNIE_MODEL_NAME_OR_PATH: str = os.environ.get(
    "ERNIE_MODEL_NAME_OR_PATH",
    "dslim/bert-base-NER",
)

ERNIE_DEVICE: str = os.environ.get("ERNIE_DEVICE", "cpu")
ERNIE_MAX_MENTIONS: int = int(os.environ.get("ERNIE_MAX_MENTIONS", "10"))

# Passed to the HF pipeline when supported (subword cleanup / span aggregation).
ERNIE_AGGREGATION_STRATEGY: str = os.environ.get(
    "ERNIE_AGGREGATION_STRATEGY", "simple"
)

# Primary KG mention extractor controls (precision-first defaults).
MAX_MENTIONS_TO_CHROMA: int = int(os.environ.get("MAX_MENTIONS_TO_CHROMA", "6"))
INCLUDE_GENERIC_SCHEMA_CONCEPTS: bool = os.environ.get(
    "INCLUDE_GENERIC_SCHEMA_CONCEPTS", "false"
).lower() in ("1", "true", "yes")
INCLUDE_STRUCTURED_NUMERIC_SPANS: bool = os.environ.get(
    "INCLUDE_STRUCTURED_NUMERIC_SPANS", "false"
).lower() in ("1", "true", "yes")
INCLUDE_DATE_SPANS: bool = os.environ.get(
    "INCLUDE_DATE_SPANS", "true"
).lower() in ("1", "true", "yes")
# Reserved for future extractor variants exposing confidence values.
MENTION_CONFIDENCE_THRESHOLD: float = float(
    os.environ.get("MENTION_CONFIDENCE_THRESHOLD", "0.0")
)
