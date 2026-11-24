"""The machine check of the flow-merge document and of design choices (no model call).

The flow-merge document (owner 2026-11-24) puts every flow of a scope side by side, from the
functionalities: one row per step of ``| Flow | Step | Functionality | Does | Reads | Writes |``,
the rows of one flow in order. Two steps are the same step when they carry the same Step id.
Where two flows reach the same step their previous steps are a meeting point: merged (one id), or
listed in ``| Steps | Merged into | Why |`` or ``| Steps | Why not |``. A merge gives the previous
steps one id, so the next check asks one level up: the bottom-up loop.

A design choice is compared in ``| Choice | Option | Lines of code | Lines of config | Cost to
add one variant | Maintenance | Chosen |``: at least 2 options, whole numbers of lines, exactly
one chosen ``yes``, whose config is not longer than the code of an option it replaces.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from itertools import combinations
from pathlib import Path

from tools.orchestrator import skeleton

FLOWS = ("Flow", "Step", "Functionality", "Does", "Reads", "Writes")
MERGES = ("Steps", "Merged into", "Why")
NOT_MERGED = ("Steps", "Why not")
DESIGN = (
    "Choice",
    "Option",
    "Lines of code",
    "Lines of config",
    "Cost to add one variant",
    "Maintenance",
    "Chosen",
)
_NONE = ("", "-")
MIN_OPTIONS = 2  # a design choice compares this many options at least


def _ids(cell: str) -> list[str]:
    """Return the ids a cell lists (comma or space separated; ``-`` for none)."""
    return [i for i in re.split(r"[,\s]+", cell) if i not in _NONE]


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
    said = [set(_ids(c[0])) for t in (MERGES, NOT_MERGED) for c in skeleton.table(doc, t)]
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
    return list(dict.fromkeys(found)) + design_problems(doc)


def design_problems(doc: Path) -> list[str]:
    """Return where the design choices table of ``doc`` breaks its rules (none: it passes)."""
    choices: dict[str, list[list[str]]] = {}
    for cells in skeleton.table(doc, DESIGN):
        row = [*cells, *[""] * len(DESIGN)][: len(DESIGN)]
        choices.setdefault(row[0], []).append(row)
    found: list[str] = []
    for name, options in choices.items():
        where = f"design choice {name}"
        if len(options) < MIN_OPTIONS:
            found.append(f"{where}: {len(options)} option, at least {MIN_OPTIONS} are compared")
        found += [
            f"{where}: option {o[1]}: {DESIGN[i]} is no number"
            for o in options
            for i in (2, 3)
            if not o[i].isdigit()
        ]
        chosen = [o for o in options if o[6].casefold() == "yes"]
        if len(chosen) != 1:
            found.append(f"{where}: {len(chosen)} options are chosen yes, exactly one must be")
            continue
        pick = chosen[0]
        longer = [
            o
            for o in options
            if o is not pick and o[2].isdigit() and pick[3].isdigit() and int(pick[3]) > int(o[2])
        ]
        found += [
            f"{where}: option {pick[1]}: config longer than the code it replaces "
            f"({pick[3]} lines of config, {o[2]} lines of code of {o[1]})"
            for o in longer
        ]
    return found
