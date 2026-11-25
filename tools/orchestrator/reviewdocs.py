"""The machine checks of the library usage review and the reuse review (no model call).

Library review: every row id of the skeleton is in exactly one of the tables
``| Id | Function | What it does | Provided by | Verdict | Lines saved |`` and
``| Id | Why not reviewed |``, one id per row (no range, no list); a verdict is USE THE LIBRARY,
ALREADY USES IT or KEEP and cites an inventory entry or ``none found: <searched>``; USE THE
LIBRARY replaces hand-written code, so its lines saved is a number above 0; only a stub row
(``skeleton.stub``: it calls a core row and stores nothing) may be in Why not reviewed; the
``| Verdict | Count |`` summary equals the rows.

Reuse review: each row of ``| Finding | Pass | Rows | Why the same | Proposed function |
Lines saved | Sure |`` names at least two rows of the skeleton, carries no ``was:`` merge (a past
merge goes to ``| Old functions | Row |``), and its lines saved is a number.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from tools.orchestrator import inventory, skeleton
from tools.orchestrator.config import Config

LIBRARY = ("Id", "Function", "What it does", "Provided by", "Verdict", "Lines saved")
NOT_REVIEWED = ("Id", "Why not reviewed")
VERDICTS = ("USE THE LIBRARY", "ALREADY USES IT", "KEEP")
SUMMARY = ("Verdict", "Count")
FINDINGS = ("Finding", "Pass", "Rows", "Why the same", "Proposed function", "Lines saved", "Sure")
OLD_FUNCTIONS = ("Old functions", "Row")
NONE_FOUND = "none found:"
MERGED = re.compile(r"\bwas:", re.IGNORECASE)
MIN_ROWS = 2  # a finding is about the same work done by this many rows at least


def _cells(row: Sequence[str], n: int) -> list[str]:
    return [*row, *[""] * n][:n]


def _cites(cfg: Config, text: str) -> list[str]:
    """Return the problems of a Provided by cell: no citation, or one the inventory lacks."""
    if text.startswith(NONE_FOUND):
        return [] if text[len(NONE_FOUND) :].strip() else ["'none found:' names nothing searched"]
    stores = [s.name for s in cfg.inventory.stores]
    store = (
        re.compile(rf"\b(?:{'|'.join(map(re.escape, stores))}):[A-Za-z_][\w.]*") if stores else None
    )
    if not inventory._CITE.search(text) and not (store and store.search(text)):
        return ["cites no inventory entry and is not 'none found: <what was searched>'"]
    inv = inventory.load(cfg)
    missing = inventory.missing_citations(inv, text) if inv else []
    return [f"cites {m}, which is not in the inventory" for m in missing]


def library_problems(cfg: Config, doc: Path, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return where the library usage review breaks its rules (none: it passes)."""
    if not doc.is_file():
        return [f"{doc.name} is not written"]
    ids = [r.id for r in rows if r.id]
    reviewed = [_cells(c, len(LIBRARY)) for c in skeleton.table(doc, LIBRARY)]
    skipped = [_cells(c, len(NOT_REVIEWED)) for c in skeleton.table(doc, NOT_REVIEWED)]
    found: list[str] = []
    listed = [c[0] for c in (*reviewed, *skipped)]
    for given in sorted(set(listed) - set(ids)):
        found.append(f"Id {given!r} is not one row id of the skeleton (no ranges or lists)")
    for row_id in ids:
        if row_id not in listed:
            found.append(f"row {row_id} is in neither the verdict table nor 'Why not reviewed'")
        elif listed.count(row_id) > 1:
            found.append(f"row {row_id} is listed {listed.count(row_id)} times")
    for row_id, *_, provided, verdict, saved in reviewed:
        if verdict not in VERDICTS:
            found.append(f"row {row_id}: verdict {verdict!r} is not one of {', '.join(VERDICTS)}")
        elif verdict == VERDICTS[0] and not re.fullmatch(r"0*[1-9]\d*", saved.strip()):
            found.append(
                f"row {row_id}: {verdict} replaces hand-written code: lines saved {saved!r} "
                "must be above 0 (using what the old code used is ALREADY USES IT)"
            )
        found += [f"row {row_id}: Provided by {p}" for p in _cites(cfg, provided)]
    found += [
        f"row {i}: no reason why it was not reviewed" for i, why in skipped if not why.strip(" -")
    ]
    by_id = {r.id: r for r in rows if r.id}
    found += [
        f"row {i}: it does work of its own (no stub: 'calls <row id>', nothing stored), so it "
        "gets a verdict, KEEP is one"
        for i, _ in skipped
        if i in by_id and not skeleton.stub(by_id[i], by_id)
    ]
    summary = {c[0]: c[1] for c in skeleton.table(doc, SUMMARY) if len(c) > 1}
    computed = {v: sum(c[4] == v for c in reviewed) for v in VERDICTS}
    for verdict in sorted({*summary, *(v for v, n in computed.items() if n)}):
        given, rows_give = summary.get(verdict, "0"), computed.get(verdict, 0)
        if given != str(rows_give):
            found.append(f"summary: {verdict} counts {given}, the verdict table gives {rows_give}")
    return found


def findings(doc: Path) -> list[tuple[str, list[str]]]:
    """Return each finding of the reuse review ``doc`` with the row ids its Rows cell names."""
    if not doc.is_file():
        return []
    named = (_cells(c, len(FINDINGS)) for c in skeleton.table(doc, FINDINGS))
    return [(c[0], [t for t in re.split(r"[,\s]+", c[2]) if t]) for c in named]


def reuse_problems(cfg: Config, doc: Path, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return where the reuse review breaks its rules (none: it passes)."""
    del cfg
    if not doc.is_file():
        return [f"{doc.name} is not written"]
    ids = {r.id for r in rows if r.id}
    found: list[str] = []
    for cells in skeleton.table(doc, FINDINGS):
        finding, _, named, *_, saved, _ = _cells(cells, len(FINDINGS))
        where = f"finding {finding}"
        tokens = [t for t in re.split(r"[,\s]+", named) if t]
        found += [f"{where}: {t} is not a row of the skeleton" for t in tokens if t not in ids]
        if len({t for t in tokens if t in ids}) < MIN_ROWS:
            found.append(f"{where}: names fewer than {MIN_ROWS} existing rows")
        if any(MERGED.search(c) for c in cells):
            found.append(
                f"{where}: a past merge (was:) belongs in the | Old functions | Row | table"
            )
        if not re.fullmatch(r"\d+", saved.strip()):
            found.append(f"{where}: lines saved {saved!r} is not a number")
    for old, row_id in (_cells(c, 2) for c in skeleton.table(doc, OLD_FUNCTIONS)):
        if row_id not in ids:
            found.append(f"old functions {old}: row {row_id!r} is not a row of the skeleton")
    return found
