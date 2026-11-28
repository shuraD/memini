"""Which queue entries may start now: dependencies merged, no path overlap, free slots.

Pure functions, no I/O: ``run-queue --workers N`` feeds them the queue and the state.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from tools.orchestrator.state import paths_overlap

ORDER = "Order"  # the part ``Order: <n>.<n>...`` of a ticket the approved split queues
_ORDER = re.compile(rf"(?<![\w-]){ORDER}:\s*(\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class Candidate:
    """A queue entry that is neither merged nor running."""

    task_id: str
    paths: tuple[str, ...]
    depends_on: tuple[str, ...]
    order: tuple[int, ...] = ()  # the ticket's ``Order:`` label (``order_key``); () for none


def order_key(text: str) -> tuple[int, ...]:
    """Return a ticket text's ``Order:`` label as numbers (``2.05.03``: (2, 5, 3)); () if none."""
    found = _ORDER.search(text)
    return tuple(int(n) for n in found[1].split(".")) if found else ()


def pick(
    candidates: Sequence[Candidate],
    *,
    merged: Collection[str],
    running: Mapping[str, Sequence[str]],
    free: int,
    max_wave: int = 0,
) -> list[str]:
    """Return the task ids to start now: of the ready entries, the lowest ``Order:`` label first.

    An entry starts when every ``depends_on`` is merged and its paths overlap neither a running
    slice nor one picked earlier in this round, while slots are free. Labelled entries (the
    approved split's tickets) go in their label's order, whatever their place in the queue file;
    unlabelled entries follow them in queue order.
    """
    taken = [tuple(p) for p in running.values()]
    out: list[str] = []
    for c in sorted(candidates, key=lambda c: (not c.order, c.order)):
        if len(out) >= free:
            break
        if max_wave and (not c.order or c.order[0] > max_wave):
            continue  # owner 2026-11-28: only the first waves run until the pipeline is fixed
        if any(d not in merged for d in c.depends_on):
            continue
        if any(paths_overlap(c.paths, other) for other in taken):
            continue
        out.append(c.task_id)
        taken.append(c.paths)
    return out
