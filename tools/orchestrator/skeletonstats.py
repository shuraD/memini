"""The skeleton stage's numbers in one summary (``skeleton-stats``; no model call).

Every number is counted from real table rows of the documents: the skeleton's function rows,
the schema document's item rows, the library review's verdict rows, the reuse review's
findings and past merges. ``--compare DIR`` counts the same-named documents of DIR as the
baseline; a number a document does not have (no document) is ``None``. One row per step says
whether it is done and how many problems its check finds now. What each number means comes
from ``[skeleton.stats]``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from tools.orchestrator import reviewdocs, schemausage, skeleton
from tools.orchestrator.config import Config

HEADER = ("Name", "Pipeline", "Baseline", "What the number means")
NONE = "None"
Counts = dict[str, int]  # stat name -> number


def _skeleton(verdict: re.Pattern[str], doc: Path) -> Counts:
    rows, _ = skeleton.read(doc)
    found = {
        "Functions": len(rows),
        "Files": len({r.file for r in rows}),
        "Cards covered": len({c for r in rows for c in r.cards}),
        "Top callers": sum(r.top for r in rows),
        "Functions with no card": sum(not r.cards for r in rows),
    }
    verdicts = Counter(m[1] for r in rows if (m := verdict.search(r.note)))
    return found | {f"Functionality verdict {v}": n for v, n in verdicts.items()}


def _schema(doc: Path) -> Counts:
    rows = skeleton.table(doc, schemausage.HEADER)
    at = schemausage.HEADER.index("Verdict")
    verdicts = Counter(r[at] for r in rows if len(r) > at and r[at])
    return {"Schema item rows": len(rows)} | {f"Schema verdict {v}": n for v, n in verdicts.items()}


def _library(doc: Path) -> Counts:
    rows = skeleton.table(doc, reviewdocs.LIBRARY)
    verdict, saved = reviewdocs.LIBRARY.index("Verdict"), reviewdocs.LIBRARY.index("Lines saved")
    cells = [[*r, *[""] * len(reviewdocs.LIBRARY)] for r in rows]
    named = [
        next((v for v in reviewdocs.VERDICTS if c[verdict].startswith(v)), c[verdict])
        for c in cells
    ]
    lines = sum(int(m[0]) for c in cells if (m := re.match(r"\d+", c[saved].strip())))
    found = {"Library functions reviewed": len(rows), "Library lines saved": lines}
    return found | {f"Library verdict {v}": n for v, n in Counter(named).items() if v}


def _reuse(doc: Path) -> Counts:
    return {
        "Reuse open findings": len(skeleton.table(doc, reviewdocs.FINDINGS)),
        "Reuse past merges": len(skeleton.table(doc, reviewdocs.OLD_FUNCTIONS)),
    }


# the document kinds counted after the skeleton, and how ([skeleton] documents)
COUNTERS: dict[str, Callable[[Path], Counts]] = {
    "schema": _schema,
    "libraries": _library,
    "reuse": _reuse,
}


def counts(cfg: Config, folder: Path, scope: str, verdict: re.Pattern[str]) -> Counts:
    """Return the numbers of the scope's documents in ``folder`` (a missing document: none).

    ``verdict`` finds a skeleton row's functionality verdict in its Note.
    """
    sk = cfg.skeleton
    found: Counts = {}
    counters: dict[str, Callable[[Path], Counts]] = {
        "skeleton": partial(_skeleton, verdict),
        **COUNTERS,
    }
    for kind, count in counters.items():
        doc = folder / sk.doc(kind, scope).name if kind in sk.documents else None
        if doc is not None and doc.is_file():
            found |= count(doc)
    return found


def _meaning(cfg: Config, name: str) -> str:
    """Return what the stat ``name`` means: its own text, or its family's with the value."""
    texts = cfg.skeleton.stats
    if texts.get(name):
        return texts[name]
    family, _, value = name.rpartition(" ")
    while family and not texts.get(family):
        family, _, more = family.rpartition(" ")
        value = f"{more} {value}"
    if not family:
        msg = f"[skeleton.stats] has no text for {name!r}"
        raise ValueError(msg)
    return texts[family].format(value=value)


def write(
    cfg: Config,
    scope: str,
    steps: Sequence[tuple[str, str]],
    verdict: re.Pattern[str],
    compare: Path | None = None,
) -> Path:
    """(Re)write the scope's stats document; return its path.

    ``steps`` are the (name, value) rows of the steps, written after the counts.
    """
    sk = cfg.skeleton
    mine = counts(cfg, sk.dir, scope, verdict)
    base = counts(cfg, compare, scope, verdict) if compare else {}
    names = list(dict.fromkeys([*mine, *base]))
    lines = [f"# Skeleton stats: {scope}", "", "| " + " | ".join(HEADER) + " |"]
    lines.append("|" + "---|" * len(HEADER))
    for name in names:
        cells = [str(mine.get(name, NONE)), str(base.get(name, NONE))]
        lines.append(f"| {name} | {' | '.join(cells)} | {_meaning(cfg, name)} |")
    for name, value in steps:
        lines.append(f"| {name} | {value} | {NONE} | {_meaning(cfg, name)} |")
    out = sk.dir / sk.stats_document.format(scope=scope)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
