"""The machine check of the flow-merge document and of design choices (no model call).

The flow-merge document (owner 2026-11-24) puts every flow of a scope side by side, from the
functionalities: one row per step of ``| Flow | Step | Functionality | Does | Reads | Writes |``,
the rows of one flow in order. Two steps are the same step when they carry the same Step id.
Where two flows reach the same step their previous steps are a meeting point: merged (one id), or
listed in ``| Steps | Merged into | Used by | Why |`` or ``| Steps | Why not |``. A merge gives
the previous steps one id, so the next check asks one level up: the bottom-up loop.

A design choice is compared in ``| Choice | Option | Lines of code | Lines of config | Cost to
add one variant | Maintenance | Used by | Why | Chosen |``: at least 2 options, whole numbers of
lines, exactly one chosen ``yes``, whose config is not longer than the code of an option it
replaces. Every merge and every option says why (owner 2026-11-24) and where it is used: the
flows (Flow of the Flows table) that use it. The machine computes which option is the cheapest
(lines of code + lines of config) and says so (``cheapest``); a dearer choice is not refused.

The skeleton follows the document (owner 2026-11-24, ``skeleton_problems``): a skeleton row
names the steps it implements at the start of its Note (``step <id>``); helpers and interface
wrappers inherit them (``per_step``). Every step has a row, a design choice is not decided again,
and a row implementing two steps is an extra merge the skeleton lists in ``EXTRA`` with its why.
The reuse review follows it too (``reuse_problems``): a finding never joins two steps the
document keeps apart in ``NOT_MERGED``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

from tools.orchestrator import skeleton

FLOWS = ("Flow", "Step", "Functionality", "Does", "Reads", "Writes")
MERGES = ("Steps", "Merged into", "Used by", "Why")
NOT_MERGED = ("Steps", "Why not")
DESIGN = (
    "Choice",
    "Option",
    "Lines of code",
    "Lines of config",
    "Cost to add one variant",
    "Maintenance",
    "Used by",
    "Why",
    "Chosen",
)
_NONE = ("", "-")
MIN_OPTIONS = 2  # a design choice compares this many options at least
A_MERGE = 2  # a finding merges kept-apart steps when its rows implement this many of them


def _ids(cell: str) -> list[str]:
    """Return the ids a cell lists (comma or space separated; ``-`` for none)."""
    return [i for i in re.split(r"[,\s]+", cell) if i not in _NONE]


def flow_ids(doc: Path) -> set[str]:
    """Return the flows of the Flows table of ``doc`` (none: no such document or table)."""
    return {c[0] for c in skeleton.table(doc, FLOWS)} if doc.is_file() else set()


def _where_why(where: str, used: str, why: str, flows: Collection[str]) -> list[str]:
    """Return where a row's Used by or Why breaks the rules: empty, or an unknown flow."""
    empty = {"Used by": not _ids(used), "Why": why.strip() in _NONE}
    return [f"{where}: {name} is empty" for name, none in empty.items() if none] + [
        f"{where}: Used by names {f}, which is not a flow of the Flows table"
        for f in _ids(used)
        if f not in flows
    ]


def _before(steps: list[str], step: str) -> str:
    """Return the step before ``step``'s first place in a flow ("": it starts the flow)."""
    at = steps.index(step)
    return steps[at - 1] if at else ""


def problems(doc: Path, known: Collection[str]) -> list[str]:
    """Return where the flow-merge document breaks its rules (none: it passes).

    ``known`` holds the card ids of the scope a Functionality cell may name.
    """
    if not doc.is_file():
        return [f"{doc.name} is not written"]
    flows: dict[str, list[str]] = {}
    found: list[str] = []
    for cells in skeleton.table(doc, FLOWS):
        flow, step, cards = [*cells, "", "", ""][:3]
        flows.setdefault(flow, []).append(step)
        found += [
            f"flow {flow} step {step}: card {c} is not a card of the scope"
            for c in _ids(cards)
            if c not in known
        ]
    merges = skeleton.table(doc, MERGES)
    said = [set(_ids(c[0])) for c in [*merges, *skeleton.table(doc, NOT_MERGED)]]
    meets: dict[str, list[str]] = {}
    for flow, steps in flows.items():
        for step in dict.fromkeys(steps):
            meets.setdefault(step, []).append(flow)
    for step, names in meets.items():
        for f, g in combinations(names, 2):
            a, b = (_before(flows[x], step) for x in (f, g))
            if a and b and a != b and not any({a, b} <= s for s in said):
                found.append(
                    f"flows {f} and {g} meet at {step}: go one level up: merge {a} and {b} "
                    "or say why not"
                )
    for cells in merges:
        merged, into, used, why = [*cells, *[""] * len(MERGES)][: len(MERGES)]
        found += _where_why(f"merge {merged} into {into}", used, why, flows)
    return list(dict.fromkeys(found)) + design_problems(doc)


def _choices(doc: Path) -> dict[str, list[list[str]]]:
    """Return choice -> its option rows (every cell of DESIGN, missing ones empty)."""
    choices: dict[str, list[list[str]]] = {}
    for cells in skeleton.table(doc, DESIGN):
        row = [*cells, *[""] * len(DESIGN)][: len(DESIGN)]
        choices.setdefault(row[0], []).append(row)
    return choices


_CODE, _CONFIG, _USED, _WHY, _CHOSEN = (
    DESIGN.index(h) for h in ("Lines of code", "Lines of config", "Used by", "Why", "Chosen")
)


def design_problems(doc: Path, flows: Collection[str] = ()) -> list[str]:
    """Return where the design choices table of ``doc`` breaks its rules (none: it passes).

    A Used by cell names flows of the Flows table of ``doc``, or of ``flows`` (the flows of
    another document, the flow-merge document of a skeleton's design choices).
    """
    known = flow_ids(doc) | set(flows)
    found: list[str] = []
    for name, options in _choices(doc).items():
        where = f"design choice {name}"
        if len(options) < MIN_OPTIONS:
            found.append(f"{where}: {len(options)} option, at least {MIN_OPTIONS} are compared")
        for o in options:
            found += [
                f"{where}: option {o[1]}: {DESIGN[i]} is no number"
                for i in (_CODE, _CONFIG)
                if not o[i].isdigit()
            ]
            found += _where_why(f"{where}: option {o[1]}", o[_USED], o[_WHY], known)
        chosen = [o for o in options if o[_CHOSEN].casefold() == "yes"]
        if len(chosen) != 1:
            found.append(f"{where}: {len(chosen)} options are chosen yes, exactly one must be")
            continue
        pick = chosen[0]
        longer = [
            o
            for o in options
            if o is not pick
            and o[_CODE].isdigit()
            and pick[_CONFIG].isdigit()
            and int(pick[_CONFIG]) > int(o[_CODE])
        ]
        found += [
            f"{where}: option {pick[1]}: config longer than the code it replaces "
            f"({pick[_CONFIG]} lines of config, {o[_CODE]} lines of code of {o[1]})"
            for o in longer
        ]
    return found


class Cost(NamedTuple):
    """One design choice's chosen option against its cheapest (lines of code + config)."""

    choice: str
    chosen: str  # "": not exactly one option chosen with whole numbers of lines
    chosen_total: int | None
    cheapest: str  # the first option of the lowest total ("": no option has whole numbers)
    cheapest_total: int | None
    why: str  # the chosen row's Why

    @property
    def dearer(self) -> bool:
        """Return whether a chosen option costs more lines than the cheapest one."""
        mine, low = self.chosen_total, self.cheapest_total
        return mine is not None and low is not None and mine > low


def _total(option: list[str]) -> int | None:
    """Return an option's lines of code + lines of config (None: not whole numbers)."""
    cells = option[_CODE], option[_CONFIG]
    return sum(map(int, cells)) if all(c.isdigit() for c in cells) else None


def cheapest(doc: Path) -> list[Cost]:
    """Return each design choice of ``doc`` with its chosen and its cheapest option."""
    found: list[Cost] = []
    for name, options in _choices(doc).items() if doc.is_file() else ():
        totals = [(o[1], t) for o in options if (t := _total(o)) is not None]
        low, low_total = min(totals, key=lambda x: x[1], default=("", None))
        chosen = [o for o in options if o[_CHOSEN].casefold() == "yes"]
        pick = chosen[0] if len(chosen) == 1 and _total(chosen[0]) is not None else None
        total = _total(pick) if pick else None
        if pick is not None and total == low_total:
            low = pick[1]  # a tie: the chosen option is a cheapest one
        why = pick[_WHY] if pick else ""
        found.append(Cost(name, pick[1] if pick else "", total, low, low_total, why))
    return found


def cheapest_lines(doc: Path) -> list[str]:
    """Return the check's lines: whether each choice's chosen option is the cheapest."""
    return [
        f"design choice {c.choice}: chosen {c.chosen} is "
        + (
            f"not the cheapest ({c.chosen_total} lines of code + config; "
            f"{c.cheapest} has {c.cheapest_total})"
            if c.dearer
            else f"the cheapest ({c.chosen_total} lines of code + config)"
        )
        for c in cheapest(doc)
        if c.chosen
    ]


# --------------------------------------------------- the skeleton follows the flow-merge document
# A skeleton row names the flow-merge steps it implements at the start of its Note: ``step S1``,
# or ``step S1, S2`` for an extra merge, which the skeleton lists in ``EXTRA`` with its why.
STEP = re.compile(r"\Astep\s+([\w.:-]+(?:\s*,\s*[\w.:-]+)*)", re.IGNORECASE)
EXTRA = ("Steps", "Merged into row", "Why")


def row_steps(row: skeleton.Row) -> list[str]:
    """Return the flow-merge steps a skeleton row's Note says it implements (none: a helper)."""
    found = STEP.match(row.note)
    return [s.rstrip(".:") for s in _ids(found[1])] if found else []


def steps(doc: Path) -> dict[str, list[str]]:
    """Return each step of the Flows table of ``doc``, in order, with the flows that reach it."""
    found: dict[str, list[str]] = {}
    for cells in skeleton.table(doc, FLOWS) if doc.is_file() else ():
        flow, step = [*cells, ""][:2]
        found.setdefault(step, [])
        found[step] += [] if flow in found[step] else [flow]
    return found


def per_step(doc: Path, rows: Sequence[skeleton.Row]) -> dict[str, list[str]]:
    """Return each step of ``doc`` with the skeleton rows that implement it, by label.

    A row with no step of its own inherits those of the core row its Note calls and of the rows
    that call it (Used by), transitively (``skeleton.inherited``).
    """
    ids = {r.id for r in rows if r.id}

    def linked(row: skeleton.Row) -> list[str]:
        core = skeleton.core_row(row, ids)
        return [*row.used_by, *([core] if core else [])]

    held = skeleton.inherited(rows, [row_steps(r) for r in rows], linked)
    return {
        s: [r.id or r.label for r, mine in zip(rows, held, strict=True) if s in mine]
        for s in steps(doc)
    }


def _picked(doc: Path) -> dict[str, str]:
    """Return each design choice of ``doc`` with its one chosen option (none: not exactly one)."""
    found: dict[str, str] = {}
    for name, options in _choices(doc).items():
        chosen = [o[1] for o in options if o[_CHOSEN].casefold() == "yes"]
        found.update({name: chosen[0]} if len(chosen) == 1 else {})
    return found


def skeleton_problems(doc: Path, skeleton_doc: Path, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return where the skeleton does not follow the flow-merge document ``doc`` (none: it does).

    A row names a step that is not in the Flows table; a step has no row; one row implements
    two steps that ``EXTRA`` of the skeleton does not list for it with a why; a design choice
    of the skeleton chooses another option than the same choice of ``doc``.
    """
    known = steps(doc)
    if not known:
        return []
    listed = [
        (set(_ids(c[0])), c[1])
        for c in skeleton.table(skeleton_doc, EXTRA)
        if [*c, "", "", ""][2] not in _NONE
    ]
    found: list[str] = []
    for r in rows:
        mine = row_steps(r)
        found += [
            f"{r.label}: step {s} is not a step of the flow-merge Flows table"
            for s in mine
            if s not in known
        ]
        found += [
            f"{r.label}: implements steps {a} and {b}, a merge the flow-merge document does not "
            f"make: list it in | {' | '.join(EXTRA)} |"
            for a, b in combinations(dict.fromkeys(s for s in mine if s in known), 2)
            if not any({a, b} <= named and into == r.id for named, into in listed)
        ]
    done = {s for r in rows for s in row_steps(r)}
    found += [
        f"flow-merge step {s} (flows {', '.join(flows)}) is implemented by no row "
        f"(a Note starting step {s})"
        for s, flows in known.items()
        if s not in done
    ]
    theirs = _picked(doc)
    return found + [
        f"design choice {name}: the skeleton chooses {pick}, the flow-merge document chose "
        f"{theirs[name]}"
        for name, pick in _picked(skeleton_doc).items()
        if name in theirs and pick.casefold() != theirs[name].casefold()
    ]


def reuse_problems(
    doc: Path, found: Sequence[tuple[str, Sequence[str]]], rows: Sequence[skeleton.Row]
) -> list[str]:
    """Return the reuse findings that merge steps the flow-merge document ``doc`` kept apart.

    ``found`` holds each finding with the row ids it names. A finding is refused when its rows
    implement (their own ``step <id>`` Notes) two steps that one row of ``NOT_MERGED`` lists.
    """
    apart = [set(_ids(c[0])) for c in skeleton.table(doc, NOT_MERGED)] if doc.is_file() else []
    by_id = {r.id: row_steps(r) for r in rows if r.id}
    problems_found: list[str] = []
    for finding, ids in found:
        mine = {s for i in ids for s in by_id.get(i, [])}
        problems_found += [
            f"finding {finding}: merges steps {', '.join(sorted(kept & mine))}, which the "
            f"flow-merge document keeps apart (| {' | '.join(NOT_MERGED)} |): drop it, or ask "
            "the owner in the summary"
            for kept in apart
            if len(kept & mine) >= A_MERGE
        ]
    return problems_found
