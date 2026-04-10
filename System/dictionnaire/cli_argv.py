"""CLI argv helpers (PowerShell line-continuation quirks on Windows)."""

from __future__ import annotations


def strip_powershell_junk_argv(argv: list[str]) -> list[str]:
    """
    Remove argv tokens that are only backtick / whitespace.

    If a space appears after PowerShell's line-continuation backtick, the shell
    may pass literal `` ` `` tokens to Python, which breaks argparse.
    """
    _junk = frozenset("` \t\r\n")
    return [a for a in argv if a and not all(ch in _junk for ch in a)]
