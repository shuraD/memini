"""The skeleton stage's numbers in one summary (``skeleton-stats``; no model call).

Every number is counted from real table rows of the documents: the skeleton's function rows,
the schema document's item rows, the library review's verdict rows, the reuse review's
findings and past merges. ``--compare DIR`` counts the same-named documents of DIR as the
baseline, in today's tables or, where it has none, in the tables of a reference written by hand
(``OLD_SCHEMA``, ``OLD_LIBRARY``, numbered finding headings); a number a document does not have
(no document) is ``None``; a reference's own verdict words count as ``[skeleton]
reference_verdicts`` says, and its row for a group of functions (``(n)``) counts n functions.
Top callers are also counted by the interface group (``[skeleton] interface_groups``) their
file's top callers serve most (old or new interfaces), the rest as ``other``. One row per step
says whether it is done and how many problems its check finds now. A second table applies the
owner's rule per node label and relationship type: its properties kept (KEEP + ADD), proposed
for removal, with a lost reader, waiting, and the baseline's kept properties, with totals per
kind. A third lists every item with a lost reader: its old readers and why no new one reads it.
With ``--compare`` a fourth compares by functionality: the rows per card in both skeletons, a row
with no card counting for the cards it inherits through Used by (``skeleton.served``). The old
code's functions per card are not counted: no table of the documents gives them. A last table
lists every design choice of the documents: its chosen option and the cheapest one, by lines of
code + lines of config, computed by the machine (``flowmerge.cheapest``). With a flow-merge
pre-step on, the flow steps are counted and a table lists the skeleton rows per flow step.
What each number means comes from ``[skeleton.stats]``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

from tools.orchestrator import (
    flowmerge,
    inventory,
    reviewdocs,
    schemadesign,
    schemausage,
    skeleton,
    skeletonsteps,
)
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


def _served(function: str, groups: dict[str, str]) -> list[str]:
    """Return the groups of the interfaces a function's name serves (none: no interface).

    The interface's name, or ``_<name>`` at the function's end (the longest such name wins);
    else the function's name at the interface's end (``ask`` of the tool ``memini_ask``).
    """
    named = {name.replace("-", "_"): group for name, group in groups.items()}
    strong = [n for n in named if function == n or function.endswith(f"_{n}")]
    if strong:
        longest = max(map(len, strong))
        return [named[n] for n in strong if len(n) == longest]
    return [g for n, g in named.items() if n.endswith(f"_{function}")]


def file_groups(rows: Sequence[skeleton.Row], groups: dict[str, str]) -> dict[str, str]:
    """Return file -> the group its top callers serve most (``other``: none).

    The interface rows of one file serve one kind of interface, so every top caller of a file
    (its ``main`` too) counts in the file's group.
    """
    votes: dict[str, Counter[str]] = {}
    for r in rows:
        if r.top:
            votes.setdefault(r.file, Counter()).update(_served(r.name.rpartition(".")[2], groups))
    return {f: (c.most_common(1)[0][0] if c else OTHER) for f, c in votes.items()}


def _skeleton(verdict: re.Pattern[str], groups: dict[str, str], doc: Path) -> Counts:
    rows, _ = skeleton.read(doc)
    by_file = file_groups(rows, groups)
    served = Counter(by_file[r.file] for r in rows if r.top)
    found = {
        "Functions": len(rows),
        "Files": len({r.file for r in rows}),
        "Cards covered": len({c for r in rows for c in r.cards}),
        "Cards covered (with inherited)": len(set[str]().union(*skeleton.served(rows))),
        "Top callers": sum(r.top for r in rows),
        "Functions with no card": sum(not r.cards for r in rows),
    }
    verdicts = Counter(m[1] for r in rows if (m := verdict.search(r.note)))
    found |= {f"Top callers serving {g}": n for g, n in served.items()}
    return found | {f"Functionality verdict {v}": n for v, n in verdicts.items()}


def _schema_rows(doc: Path) -> list[tuple[str, str, int]]:
    """Return (item, verdict, items it stands for) of each item row of a schema document.

    A group row stands for its members (``<n> items:`` in its Old reader / writer cell); a
    reference by hand gives its verdict as the first capitals of its last cell.
    """
    at, old = schemausage.HEADER.index("Verdict"), schemausage.HEADER.index("Old reader / writer")
    cells = [[*r, *[""] * len(schemausage.HEADER)] for r in skeleton.table(doc, schemausage.HEADER)]
    if cells:
        return [
            (c[0], c[at], int(m[1]) if (m := re.match(r"(\d+) items:", c[old])) else 1)
            for c in cells
        ]
    words = [
        (r[0], _VERDICT_WORDS.match(r[-1].strip("` "))) for r in skeleton.table(doc, OLD_SCHEMA)
    ]
    return [(item, w[0] if w else "", 1) for item, w in words]


def _schema(doc: Path) -> Counts:
    if schemadesign.is_design(doc):  # the schema design document: no item rows
        return schemadesign.counts(doc)
    rows = _schema_rows(doc)
    verdicts = Counter(v for _, v, _ in rows if v)
    return {"Schema item rows": len(rows)} | {f"Schema verdict {v}": n for v, n in verdicts.items()}


LABEL_HEADER = (
    "Label / type",
    "Properties kept (KEEP + ADD)",
    "PROPOSE REMOVE",
    "LOST READER",
    "WAITING",
    "Baseline properties",
)


def _column(verdict: str, verdicts: Mapping[str, str]) -> str:
    """Return the per-label column a property's verdict counts in ("": none).

    ``verdicts`` gives a reference's own verdict words as today's (``[skeleton]
    reference_verdicts``).
    """
    verdict = verdicts.get(verdict, verdict)
    if verdict in (schemausage.KEEP, schemausage.ADD):
        return LABEL_HEADER[1]
    if verdict == schemausage.LOST:
        return LABEL_HEADER[3]
    if verdict.startswith(schemausage.WAITING):
        return LABEL_HEADER[4]
    return LABEL_HEADER[2] if verdict.startswith(schemausage.REMOVE) else ""


def per_label(
    doc: Path,
    verdicts: Mapping[str, str] | None = None,
    census: Mapping[str, schemausage.Item] | None = None,
) -> dict[str, Counter[str]]:
    """Return label or type -> column -> properties, from the schema document's item rows.

    A property is ``<owner>.<name>`` (an allowed value is not counted); a group row
    ``old-only:<owner>`` counts its members under its verdict (with the kept ``census``: its
    members that are properties, not the label itself). A row of a reference by hand
    that names its item in words counts one property for each label or type of the document it
    names (``Leiden's community id on Entity and Community``: two).
    """
    found: dict[str, Counter[str]] = {}
    rows = _schema_rows(doc) if doc.is_file() else []
    labels = {i for i, _, _ in rows if re.fullmatch(r"[A-Za-z_]\w*", i)}
    for item, verdict, n in rows:
        column = _column(verdict, verdicts or {})
        if " " in item.strip():
            for owner in dict.fromkeys(w for w in re.findall(r"\w+", item) if w in labels):
                found.setdefault(owner, Counter())[column] += n
            continue
        owner, dot, prop = item.removeprefix(schemausage.GROUP).partition(".")
        group = item.startswith(schemausage.GROUP)
        found.setdefault(owner, Counter())
        members = census[item].members if census and group and item in census else []
        stands = sum("." in m and "=" not in m for m in members) if members else n
        if (dot and "=" not in prop) or group:
            found[owner][column] += stands
    return found


def _kind(name: str, kinds: dict[str, str]) -> str:
    """Return node or relationship: the census kind, else the naming (an all-caps type)."""
    kind = kinds.get(name, "")
    return (
        kind if kind in ("node", "relationship") else ("relationship" if name.isupper() else "node")
    )


def _totals(labels: dict[str, Counter[str]], kinds: dict[str, str]) -> Counts:
    """Return the node labels, relationship types and properties kept."""
    kept = [n for n, c in labels.items() if c[LABEL_HEADER[1]]]
    return {
        "Node labels kept": sum(_kind(n, kinds) == "node" for n in kept),
        "Relationship types kept": sum(_kind(n, kinds) == "relationship" for n in kept),
        "Properties kept": sum(c[LABEL_HEADER[1]] for c in labels.values()),
    }


def label_table(cfg: Config, scope: str, compare: Path | None) -> tuple[list[str], Counts, Counts]:
    """Return the per-label table's lines and the totals of the pipeline and the baseline.

    The baseline column counts the kept properties of each label in ``compare``'s document.
    Without a schema document on either side there is no table and no total.
    """
    sk = cfg.skeleton
    if "schema" not in sk.documents:
        return [], {}, {}
    doc = sk.doc("schema", scope)
    base_doc = compare / doc.name if compare else None
    if not doc.is_file() and not (base_doc and base_doc.is_file()):
        return [], {}, {}
    if schemadesign.is_design(doc):  # its numbers are counts; it has no per-label item table
        return [], {}, {}
    kept = schemausage.load(cfg, scope)
    mine = per_label(doc, census=kept[0] if kept else None)
    base = per_label(base_doc, sk.reference_verdicts) if base_doc else {}
    kinds = {n: i.kind for n, i in (kept[0] if kept else {}).items()}
    lines = ["", "## Stored items per label and type", "", "| " + " | ".join(LABEL_HEADER) + " |"]
    lines.append("|" + "---|" * len(LABEL_HEADER))
    total: Counter[str] = Counter()
    for label in sorted({*mine, *base}):
        got = mine.get(label, Counter())
        total.update(got)
        baseline = str(base[label][LABEL_HEADER[1]]) if label in base else NONE
        lines.append(
            f"| {label} | {' | '.join(str(got[h]) for h in LABEL_HEADER[1:5])} | {baseline} |"
        )
    for title, kind in (
        ("Total node labels", "node"),
        ("Total relationship types", "relationship"),
    ):
        mine_kind = [c for n, c in mine.items() if _kind(n, kinds) == kind]
        base_kind = [c for n, c in base.items() if _kind(n, {}) == kind]
        got = sum(mine_kind, Counter())
        kept_base = str(sum(c[LABEL_HEADER[1]] for c in base_kind)) if base else NONE
        lines.append(
            f"| {title} | {' | '.join(str(got[h]) for h in LABEL_HEADER[1:5])} | {kept_base} |"
        )
    base_total = str(sum(c[LABEL_HEADER[1]] for c in base.values())) if base else NONE
    lines.append(
        f"| Total | {' | '.join(str(total[h]) for h in LABEL_HEADER[1:5])} | {base_total} |"
    )
    base_found = base_doc is not None and base_doc.is_file()
    return (
        lines,
        _totals(mine, kinds) if doc.is_file() else {},
        _totals(base, {}) if base_found else {},
    )


LOST_HEADER = ("Item", "Old reader (file:function)", "Why no new reader")


def _functions(uses: Sequence[str]) -> str:
    """Return old uses (``file:line function``) as their distinct ``file:function``."""
    named = [f"{u.partition(' ')[0].rpartition(':')[0]}:{u.partition(' ')[2]}" for u in uses]
    return ", ".join(dict.fromkeys(named)) or "-"


def lost_readers(cfg: Config, scope: str) -> list[str]:
    """Return the lines of the list of every property with a lost reader, for the owner.

    One line per property of the schema document with the verdict PROPOSE REMOVE + LOST READER
    (a group row: one per member), the properties the LOST READER column counts: its old
    readers from the kept census, and why it has no new reader (the skeleton rows that write
    it, and the review's What it is for).
    """
    sk = cfg.skeleton
    doc = sk.doc("schema", scope) if "schema" in sk.documents else None
    if doc is None or not doc.is_file():
        return []
    kept = schemausage.load(cfg, scope)
    items = kept[0] if kept else {}
    lines = ["", "## Properties with a lost reader", "", "| " + " | ".join(LOST_HEADER) + " |"]
    lines.append("|" + "---|" * len(LOST_HEADER))
    for name, row in schemausage.doc_rows(doc).items():
        if row["Verdict"] != schemausage.LOST:
            continue
        item = items.get(name, schemausage.Item(""))
        review = row["What it is for"].strip(" -")
        for member in [m for m in item.members or [name] if "." in m and "=" not in m]:
            if item.members:
                readers = item.member_readers.get(member, item.old_readers)
                why = f"no skeleton row reads or writes it (an old-only item of {name})"
            else:
                readers = item.old_readers
                writers = row["New writer"].strip(" -")
                why = (
                    f"no skeleton row reads it; written by {writers}"
                    if writers
                    else "no skeleton row reads or writes it"
                )
            why += f"; review: {review}" if review else ""
            lines.append(f"| {member} | {_functions(readers)} | {schemausage._cell(why)} |")
    return lines


def _named(cell: str) -> str:
    """Return the library verdict a cell gives: one of today's, also by its first word."""
    first = (re.findall(r"[A-Z]+", cell) or [""])[0]
    return next(
        (v for v in reviewdocs.VERDICTS if cell.startswith(v)),
        next((v for v in reviewdocs.VERDICTS if first and v.split()[0] == first), cell),
    )


_GROUPED = re.compile(r"\((\d+)\)\W*$")  # a row for a group of functions: "`a`, `b` (2)"


def _library(doc: Path) -> Counts:
    """Count the library review's functions: a row for a group counts the functions it names."""
    header = reviewdocs.LIBRARY
    rows = skeleton.table(doc, header)
    if not rows and skeleton.table(doc, OLD_LIBRARY):  # a reference by hand: no Id column
        header, rows = ("", *header[1:]), [["", *r] for r in skeleton.table(doc, OLD_LIBRARY)]
    verdict, saved = header.index("Verdict"), header.index("Lines saved")
    function = header.index("Function")
    cells = [[*r, *[""] * len(header)] for r in rows]
    weights = [int(m[1]) if (m := _GROUPED.search(c[function])) else 1 for c in cells]
    named: Counter[str] = Counter()
    for c, n in zip(cells, weights, strict=True):
        named[_named(c[verdict])] += n
    lines = sum(int(m[0]) for c in cells if (m := re.search(r"\d+", c[saved])))
    found = {"Library functions reviewed": sum(weights), "Library lines saved": lines}
    return found | {f"Library verdict {v}": n for v, n in named.items() if v}


def _reuse(doc: Path) -> Counts:
    findings = len(skeleton.table(doc, reviewdocs.FINDINGS))
    return {
        "Reuse open findings": findings or len(_FINDING.findall(doc.read_text(encoding="utf-8"))),
        "Reuse past merges": len(skeleton.table(doc, reviewdocs.OLD_FUNCTIONS)),
    }


CARD_HEADER = ("Card", "Pipeline rows", "Reference rows")


def _per_card(doc: Path) -> Counter[str]:
    """Return card -> the skeleton rows that serve it, inherited cards too."""
    rows, _ = skeleton.read(doc)
    return Counter(c for cards in skeleton.served(rows) for c in cards)


def card_table(doc: Path, reference: Path | None) -> tuple[list[str], Counts]:
    """Return the rows-per-card table's lines and its summary counts (none: no reference).

    ``doc`` is the pipeline's skeleton document, ``reference`` the same-named one of --compare.
    """
    if reference is None or not doc.is_file() or not reference.is_file():
        return [], {}
    mine, ref = _per_card(doc), _per_card(reference)
    lines = ["", "## Rows per card", "", "| " + " | ".join(CARD_HEADER) + " |"]
    lines.append("|" + "---|" * len(CARD_HEADER))
    lines += [f"| {c} | {mine[c]} | {ref[c]} |" for c in sorted({*mine, *ref})]
    return lines, {
        "Cards same row count": sum(mine[c] == ref[c] for c in mine.keys() & ref.keys()),
        "Cards only in pipeline": len(mine.keys() - ref.keys()),
        "Cards only in reference": len(ref.keys() - mine.keys()),
    }


DESIGN_HEADER = ("Choice", "Chosen", "Chosen total", "Cheapest option", "Cheapest total", "Why")


def design_table(docs: Sequence[Path]) -> tuple[list[str], Counts]:
    """Return the design choices table's lines and its counts (none: no design choice).

    One row per design choice of ``docs`` (a missing document has none): its chosen option and
    the cheapest one with their lines of code + config, and the chosen row's Why.
    """
    costs = [c for d in docs for c in flowmerge.cheapest(d)]
    if not costs:
        return [], {}
    lines = ["", "## Design choices", "", "| " + " | ".join(DESIGN_HEADER) + " |"]
    lines.append("|" + "---|" * len(DESIGN_HEADER))
    for c in costs:
        cells = [c.choice, c.chosen, c.chosen_total, c.cheapest, c.cheapest_total, c.why]
        lines.append(
            "| " + " | ".join(str(x) if x not in ("", None) else "-" for x in cells) + " |"
        )
    return lines, {
        "Design choices": len(costs),
        "Design choices not the cheapest": sum(c.dearer for c in costs),
    }


STEP_HEADER = ("Step", "Rows")


def step_table(doc: Path, skeleton_doc: Path) -> tuple[list[str], Counts]:
    """Return the functions per flow step table's lines and its counts (none: no flow step).

    ``doc`` is the flow-merge document, ``skeleton_doc`` the skeleton that follows it: one row
    per step with the skeleton rows that implement it, inherited ones too (``flowmerge.per_step``).
    """
    if not doc.is_file() or not skeleton_doc.is_file():
        return [], {}
    rows, _ = skeleton.read(skeleton_doc)
    per = flowmerge.per_step(doc, rows)
    if not per:
        return [], {}
    named = {s for r in rows for s in flowmerge.row_steps(r)}
    lines = ["", "## Functions per flow step", "", "| " + " | ".join(STEP_HEADER) + " |"]
    lines.append("|" + "---|" * len(STEP_HEADER))
    lines += [f"| {s} | {', '.join(ids) or '-'} |" for s, ids in per.items()]
    return lines, {
        "Flow steps": len(per),
        "Flow steps implemented": len(named & per.keys()),
        "Skeleton extra merges": len(skeleton.table(skeleton_doc, flowmerge.EXTRA)),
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
    flow = skeletonsteps.flow_document(cfg, scope)
    if flow is not None:
        found |= step_table(folder / flow.name, folder / sk.doc("skeleton", scope).name)[1]
    return found | design_table([folder / sk.doc(k, scope).name for k in sk.documents])[1]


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
    labels, totals, base_totals = label_table(cfg, scope, compare)
    doc = sk.doc("skeleton", scope)
    per_card, card_counts = card_table(doc, compare / doc.name if compare else None)
    mine |= totals | card_counts
    base |= base_totals if base else {}
    names = list(dict.fromkeys([*mine, *base]))
    lines = [f"# Skeleton stats: {scope}", "", "| " + " | ".join(HEADER) + " |"]
    lines.append("|" + "---|" * len(HEADER))
    for name in names:
        cells = [str(mine.get(name, NONE)), str(base.get(name, NONE))]
        lines.append(f"| {name} | {' | '.join(cells)} | {_meaning(cfg, name)} |")
    for name, value in steps:
        lines.append(f"| {name} | {value} | {NONE} | {_meaning(cfg, name)} |")
    lines += labels
    lines += lost_readers(cfg, scope)
    lines += per_card
    lines += design_table([sk.doc(k, scope) for k in sk.documents])[0]
    flow = skeletonsteps.flow_document(cfg, scope)
    lines += step_table(flow, doc)[0] if flow is not None else []
    out = sk.dir / sk.stats_document.format(scope=scope)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
