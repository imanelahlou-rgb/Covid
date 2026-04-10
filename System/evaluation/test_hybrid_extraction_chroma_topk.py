"""Backward-compatible entrypoint; uses NEW canonical span-rule pipeline."""

from __future__ import annotations

from evaluation.test_extraction_chroma_pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
