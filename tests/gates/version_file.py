"""Write a fake ``VERSIONS.md`` for the tests: the Version is the only requirement list."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

Row = tuple[str, str, str, str]  # (line id, capability text, owner, status)


def version_text(rows: Sequence[Row], folders: Mapping[str, str], later: Sequence[Row] = ()) -> str:
    """Return a Version: a counts table naming each owner's squad folder, then the sections."""
    out = ["# Versions", "", "| Squad | baseline |", "|---|---|"]
    out += [f"| {owner} {folder} | 1 |" for owner, folder in folders.items()]
    head = ["", "| Line | Capability | Squad | Status | Task | Sent |", "|---|---|---|---|---|---|"]
    out += ["", "## baseline", *head]
    out += [f"| {i} | {t} | {o} | {s} | - | - |" for i, t, o, s in rows]
    if later:
        out += ["", "## later", *head]
        out += [f"| {i} | {t} | {o} | {s} | - | - |" for i, t, o, s in later]
    return "\n".join(out) + "\n"


def write_version(
    caps: Path, rows: Sequence[Row], folders: Mapping[str, str], later: Sequence[Row] = ()
) -> Path:
    """Write ``caps/VERSIONS.md`` and return its path."""
    caps.mkdir(parents=True, exist_ok=True)
    path = caps / "VERSIONS.md"
    path.write_text(version_text(rows, folders, later), encoding="utf-8")
    return path
