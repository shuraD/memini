"""The skeleton stage's numbers in one summary (``skeleton-stats``; no model call).

Every number is counted from real table rows of the documents: the skeleton's function rows,
the schema document's item rows, the library review's verdict rows, the reuse review's
findings and past merges. ``--compare DIR`` counts the same-named documents of DIR as the
baseline, in today's tables or, where it has none, in the tables of a reference written by hand
(``OLD_SCHEMA``, ``OLD_LIBRARY``, numbered finding headings); a number a document does not have
(no document) is ``None``. Top callers are also counted by the interface group (``[skeleton]
interface_groups``) of the old or new interface their function serves, the rest as ``other``.
One row per step says whether it is done and how many problems its check finds now. What each
number means comes from ``[skeleton.stats]``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from tools.orchestrator import inventory, reviewdocs, schemausage, skeleton
from tools.orchestrator.config import Config

HEADER = ("Name", "Pipeline", "Baseline", "What the number means")
NONE = "None"
OTHER = "other"  # the group of a top caller that serves no grouped interface
Counts = dict[str, int]  # stat name -> number
# the tables of a reference written by hand before today's tables
OLD_SCHEMA = ("Item", "Written by", "Read by", "Entry points that need it", "Old-code evidence")
OLD_LIBRARY = ("Function", "What it does", "What the stack provides (where seen)", "Verdict")
_FINDING = re.compile(r"^#{2,}\s*\d+\.\s", re.MULTILINE)  # "### 3. ...": one finding
_VERDICT_WORDS = re.compile(r"[A-Z][A-Z-]*(?:\s+[A-Z+][A-Z-]*)*")


def interface_groups(cfg: Config) -> dict[str, str]:
    """Return interface name -> its group, from the repository's and the old code's scan."""
    groups = {k: g for g, kinds in cfg.skeleton.interface_groups.items() for k in kinds}
    old = cfg.skeleton.old_code
    scans = [inventory.interfaces(cfg)]
    if old is not None and old.is_dir():
        scans.append(inventory.interfaces(cfg, old, cfg.skeleton.old_code_skip))
    return {
        n: groups.get(kind, OTHER) for scan in scans for kind, names in scan.items() for n in names
    }


def _group(function: str, groups: dict[str, str]) -> str:
    """Return the group of the interface a top caller's function serves (``other``: none)."""
    for name, group in groups.items():
        own = name.replace("-", "_")
        if function == own or function.endswith(f"_{own}"):
            return group
    return OTHER


def _skeleton(verdict: re.Pattern[str], groups: dict[str, str], doc: Path) -> Counts:
    rows, _ = skeleton.read(doc)
    served = Counter(_group(r.name.rpartition(".")[2], groups) for r in rows if r.top)
    found = {
        "Functions": len(rows),
        "Files": len({r.file for r in rows}),
        "Cards covered": len({c for r in rows for c in r.cards}),
        "Top callers": sum(r.top for r in rows),
        "Functions with no card": sum(not r.cards for r in rows),
    }
    verdicts = Counter(m[1] for r in rows if (m := verdict.search(r.note)))
    found |= {f"Top callers serving {g}": n for g, n in served.items()}
    return found | {f"Functionality verdict {v}": n for v, n in verdicts.items()}


def _schema(doc: Path) -> Counts:
    rows = skeleton.table(doc, schemausage.HEADER)
    at = schemausage.HEADER.index("Verdict")
    verdicts = Counter(r[at] for r in rows if len(r) > at and r[at])
    if not rows:  # a reference by hand: the verdict is the first capitals of its last cell
        rows = skeleton.table(doc, OLD_SCHEMA)
        words = [_VERDICT_WORDS.match(r[-1].strip("` ")) for r in rows]
        verdicts = Counter(w[0] for w in words if w)
    return {"Schema item rows": len(rows)} | {f"Schema verdict {v}": n for v, n in verdicts.items()}


def _named(cell: str) -> str:
    """Return the library verdict a cell gives: one of today's, also by its first word."""
    first = (re.findall(r"[A-Z]+", cell) or [""])[0]
    return next(
        (v for v in reviewdocs.VERDICTS if cell.startswith(v)),
        next((v for v in reviewdocs.VERDICTS if first and v.split()[0] == first), cell),
    )


def _library(doc: Path) -> Counts:
    header = reviewdocs.LIBRARY
    rows = skeleton.table(doc, header)
    if not rows and skeleton.table(doc, OLD_LIBRARY):  # a reference by hand: no Id column
        header, rows = ("", *header[1:]), [["", *r] for r in skeleton.table(doc, OLD_LIBRARY)]
    verdict, saved = header.index("Verdict"), header.index("Lines saved")
    cells = [[*r, *[""] * len(header)] for r in rows]
    named = [_named(c[verdict]) for c in cells]
    lines = sum(int(m[0]) for c in cells if (m := re.search(r"\d+", c[saved])))
    found = {"Library functions reviewed": len(rows), "Library lines saved": lines}
    return found | {f"Library verdict {v}": n for v, n in Counter(named).items() if v}


def _reuse(doc: Path) -> Counts:
    findings = len(skeleton.table(doc, reviewdocs.FINDINGS))
    return {
        "Reuse open findings": findings or len(_FINDING.findall(doc.read_text(encoding="utf-8"))),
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
        "skeleton": partial(_skeleton, verdict, interface_groups(cfg)),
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
