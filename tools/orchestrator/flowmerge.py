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
"""

from __future__ import annotations

import re
from collections.abc import Collection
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
