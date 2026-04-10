#!/usr/bin/env python3
"""
Sanitize a KGQA JSONL file: fix or skip lines that are invalid JSON.
Reads input line-by-line, writes only valid JSON lines to output.
Use before validate_kgqa_strict.py if you see "invalid_json" rejections.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def try_fix_line(line: str) -> str | None:
    """Attempt simple fixes for common JSON errors. Returns fixed line or None."""
    s = line.strip()
    # BOM
    if s.startswith("\ufeff"):
        s = s[1:].strip()
    if not s:
        return None
    try:
        json.loads(s)
        return s
    except json.JSONDecodeError:
        pass
    # Try stripping trailing comma before closing } or ]
    for suffix in (",}", ",]"):
        if s.endswith(suffix):
            t = s[:-2] + suffix[1]
            try:
                json.loads(t)
                return t
            except json.JSONDecodeError:
                pass
    return None


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Fix or drop invalid JSON lines in a KGQA JSONL file.")
    p.add_argument("input", type=Path, help="Input JSONL file")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output JSONL (default: overwrite input with backup)")
    p.add_argument("--no-backup", action="store_true", help="When overwriting input, do not create .bak")
    args = p.parse_args()

    in_path = args.input
    if not in_path.is_file():
        print(f"Error: not a file: {in_path}", file=sys.stderr)
        sys.exit(1)

    out_path = args.output
    if out_path is None:
        out_path = in_path
        do_backup = not args.no_backup
    else:
        do_backup = False

    if do_backup and out_path == in_path:
        backup = in_path.with_suffix(in_path.suffix + ".bak")
        backup.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Backup: {backup}", file=sys.stderr)

    kept = 0
    skipped = 0
    fixed = 0
    bad_lines: list[int] = []

    with open(in_path, encoding="utf-8") as f_in:
        lines = f_in.readlines()

    with open(out_path, "w", encoding="utf-8") as f_out:
        for i, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                json.loads(line)
                f_out.write(line + "\n")
                kept += 1
                continue
            except json.JSONDecodeError:
                pass
            repaired = try_fix_line(line)
            if repaired is not None:
                f_out.write(repaired + "\n")
                kept += 1
                fixed += 1
            else:
                skipped += 1
                bad_lines.append(i)

    print(f"Kept: {kept} (fixed: {fixed}) | Skipped (invalid): {skipped}", file=sys.stderr)
    if bad_lines:
        print(f"Invalid line numbers (first 50): {bad_lines[:50]}", file=sys.stderr)
        if len(bad_lines) > 50:
            print(f"  ... and {len(bad_lines) - 50} more", file=sys.stderr)


if __name__ == "__main__":
    main()
