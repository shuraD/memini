r"""The skeleton document of a version and its checks (FLOW-HYBRID.md steps 3 and 5; no model call).

The document is markdown. Every table whose header is

    | File | Function | Signature | Cards | Top caller | Note |

is read, one row per function: the file under ``src/``, the function's qualified name
(``Class.method`` for a method), its ``def`` line (a ``|`` inside it is written ``\|``), the card
ids it serves (``-`` for none), the top caller of its flow as ``<dotted.module>:<function>`` (a
row that names itself is a top caller; several callers are comma separated), and a note. A row
with no card that is not a top caller is "extra": its note must say why it exists (one whose
note names the rows that call it, "used by G03, V04", all rows of the document, is not extra).

A table may instead have the header

    | Id | File | Function | Signature | Cards | Top caller | Used by | Note |

where ``Id`` is a short unique id of the row (one token, e.g. ``F012``) and ``Used by`` is the
comma separated ids of the rows that call the function (``-`` for none: a top caller only).

The full form adds the stored items the function reads and writes (owner 2026-11-23):

    | Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |

each a comma separated list of ``Label``, ``Label.property``, ``REL_TYPE`` or
``REL_TYPE.property`` (``-`` for none); ``rw_problems`` refuses a row without them.

``check`` compares the rows with the cards of one version; ``compare`` compares them with code.
A row whose Note carries ``APPROVED-FIX`` is existing code that an approved fix changes: it may
differ from the code until the fix is merged (``unexplained``).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

HEADER = ("File", "Function", "Signature", "Cards", "Top caller", "Note")
HEADER_IDS = ("Id", *HEADER[:5], "Used by", "Note")
HEADER_RW = ("Id", *HEADER[:5], "Used by", "Reads", "Writes", "Note")
_ITEM = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?(?:=\S.*)?")
ROOT = "src"
FIX = "APPROVED-FIX"
OWNED = "(the skeleton's to fix)"  # marks a later step's problem only the skeleton author can fix
_CALLS = re.compile(r"\bcalls\s+([\w.-]+)")  # an interface row's Note: calls <core row id>
_CELL = re.compile(r"(?<!\\)\|")
_NONE = ("", "-")
_BODY = ast.dump(ast.parse("...").body[0])
_KINDS = {"property", "cached_property", "staticmethod", "classmethod"}  # change how it is called
_Def = ast.FunctionDef | ast.AsyncFunctionDef

# a Note naming the rows that call a function: "used by G03, V04" (row ids of the document)
CALLED_BY = re.compile(r"\bused by\s+([\w-]+(?:\s*,\s*[\w-]+)*)", re.IGNORECASE)


@dataclass(frozen=True)
class Row:
    """One function of the skeleton document."""

    line: int
    file: str
    name: str
    signature: str
    cards: tuple[str, ...]
    callers: tuple[str, ...]
    note: str
    id: str = ""
    used_by: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    rw: bool = False  # the row has its Reads and Writes cells (``-`` for none)

    @property
    def label(self) -> str:
        """Return the row as a problem or a list names it: its id when it has one, file, name."""
        return f"{self.id} {self.file} {self.name}".lstrip()

    @property
    def target(self) -> str:
        """Return the row as a top caller would name it: ``<dotted.module>:<function>``."""
        parts = PurePosixPath(self.file).with_suffix("").parts
        parts = parts[1:] if parts[:1] == (ROOT,) else parts
        parts = parts[:-1] if parts[-1:] == ("__init__",) else parts
        return f"{'.'.join(parts)}:{self.name}"

    @property
    def top(self) -> bool:
        """Return True when the row names itself as its top caller."""
        return self.target in self.callers


@dataclass
class Report:
    """What ``check`` found. ``counts`` maps each squad to (cards, mapped)."""

    counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    functions: int = 0
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return True when no card is missing and nothing is inconsistent."""
        return not self.missing and not self.problems


def _cells(line: str) -> list[str]:
    cells = [c.replace("\\|", "|").strip() for c in _CELL.split(line.strip())[1:-1]]
    return [c.strip("`").strip() for c in cells]


def _items(cell: str) -> tuple[str, ...]:
    return tuple(i.strip() for i in cell.split(",") if i.strip() not in _NONE)


def read(path: Path) -> tuple[list[Row], list[str]]:
    """Return the rows of the document, and the table rows that do not have its columns."""
    rows: list[Row] = []
    problems: list[str] = []
    header: tuple[str, ...] | None = None
    lines = path.read_text(encoding="utf-8").splitlines()
    filled = [i for i, x in enumerate(lines) if x.strip()]
    after = dict(zip(filled, [lines[i] for i in filled[1:]], strict=False))  # next line with text
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue  # a blank line does not end a table: rows after it are never dropped
        cells = _cells(line) if line.lstrip().startswith("|") else []
        folded = [c.casefold() for c in cells]
        heads = [h for h in (HEADER, HEADER_IDS, HEADER_RW) if folded == [x.casefold() for x in h]]
        nxt = after.get(n - 1, "")
        other = bool(cells) and nxt.lstrip().startswith("|") and _rule(_cells(nxt))
        if heads or not cells or (other and not _rule(cells)):  # another table's header ends it
            header = heads[0] if heads else None
        elif header and not all(set(c) <= set("-: ") for c in cells):
            if len(cells) != len(header):
                problems.append(f"line {n}: {len(cells)} cells, expected {len(header)}")
                continue
            ident, used, reads, writes = "", "", "", ""
            if header is HEADER_RW:
                reads, writes = cells.pop(-3), cells.pop(-2)
            if header in (HEADER_IDS, HEADER_RW):
                ident, used = cells.pop(0), cells.pop(-2)
                if ident in _NONE:
                    problems.append(f"line {n}: empty id")
                    ident = ""
            file, name, signature, cards, callers, note = cells
            note = "" if note in _NONE else note
            cards_, callers_ = _items(cards), _items(callers)
            rows.append(
                Row(
                    *(n, file, name, signature, cards_, callers_, note, ident, _items(used)),
                    reads=_items(reads),
                    writes=_items(writes),
                    rw=bool(reads and writes),
                )
            )
    return rows, problems


def core_row(row: Row, ids: Collection[str]) -> str | None:
    """Return the id of the core row a row's Note says it calls (``calls <row id>``; None: none)."""
    return next((m[1] for m in _CALLS.finditer(row.note) if m[1] in ids and m[1] != row.id), None)


def stub(row: Row, ids: Collection[str]) -> bool:
    """Return True when the row does no work of its own: it calls a core row, stores nothing."""
    return core_row(row, ids) is not None and not row.reads and not row.writes


def rw_problems(rows: Sequence[Row]) -> list[str]:
    """Return the rows that do not declare the stored items they read and write.

    Every row needs its Reads and Writes cells (``-`` for none), and each item is one name:
    ``Label``, ``Label.property``, ``REL_TYPE``, ``REL_TYPE.property`` (``=value`` for an
    allowed value).
    """
    found: list[str] = []
    for r in rows:
        where = f"line {r.line} {r.label}"
        if not r.rw:
            found.append(f"{where}: no Reads and Writes columns (the stored items; - for none)")
        found += [
            f"{where}: {item!r} is not one stored item (Label, Label.property, REL_TYPE ...)"
            for item in (*r.reads, *r.writes)
            if not _ITEM.fullmatch(item)
        ]
    return found


def _rule(cells: Sequence[str]) -> bool:
    """Return True for a table's separator line (``|---|:--|``)."""
    return bool(cells) and all(set(c) <= set("-: ") for c in cells)


def table(path: Path, header: Sequence[str]) -> list[list[str]]:
    """Return the rows of every table whose header starts with ``header`` (case ignored).

    A table ends at a line that is no table line, or at the header of another table (a line
    followed by a separator line).
    """
    want = [h.casefold() for h in header]
    rows: list[list[str]] = []
    inside = False
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    for n, line in enumerate(lines):
        cells = _cells(line) if line.lstrip().startswith("|") else []
        after = lines[n + 1] if n + 1 < len(lines) else ""
        head = bool(cells) and after.lstrip().startswith("|") and _rule(_cells(after))
        if not cells or head or [c.casefold() for c in cells[: len(want)]] == want:
            inside = bool(cells) and [c.casefold() for c in cells[: len(want)]] == want
        elif inside and not _rule(cells):
            rows.append(cells)
    return rows


def _parse(signature: str) -> _Def | None:
    """Return the parsed ``def`` line, or None when it is not exactly one Python ``def``."""
    try:
        body = ast.parse(signature.strip().rstrip(":") + ": ...").body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], _Def):
        return None
    return body[0] if [ast.dump(b) for b in body[0].body] == [_BODY] else None


def _contract(node: _Def) -> str:
    returns = ast.dump(node.returns) if node.returns else ""
    kinds = sorted({ast.unparse(d).rpartition(".")[2] for d in node.decorator_list} & _KINDS)
    return f"{kinds} {type(node).__name__} {ast.dump(node.args)} -> {returns}"


def _row_problems(rows: Sequence[Row]) -> list[str]:
    """Return what is inconsistent inside the document itself."""
    found: list[str] = []
    targets = {r.target for r in rows}
    ids = [r.id for r in rows if r.id]
    seen: set[tuple[str, str]] = set()
    for r in rows:
        where = f"line {r.line} {r.label}"
        path = PurePosixPath(r.file)
        if path.parts[:1] != (ROOT,) or ".." in path.parts or path.suffix != ".py":
            found.append(f"{where}: the file is not a Python file under {ROOT}/")
        if (str(path), r.name) in seen:
            found.append(f"{where}: duplicate row")
        seen.add((str(path), r.name))
        if not all(p.isidentifier() for p in r.name.split(".")):
            found.append(f"{where}: the function is not a qualified name")
        node = _parse(r.signature)
        if node is None:
            found.append(f"{where}: the signature is not a Python def: {r.signature}")
        elif node.name != r.name.rpartition(".")[2]:
            found.append(f"{where}: the signature defines {node.name}")
        if not r.callers:
            found.append(f"{where}: no top caller")
        found += [
            f"{where}: top caller {c} is not a row of the document"
            for c in r.callers
            if c not in targets
        ]
        if not r.cards and not r.top and not r.note:
            found.append(f"{where}: no card and no reason in the note")
        if not r.id:
            continue  # a row of the six-column table, or one already reported for its empty id
        if ids.count(r.id) > 1:
            found.append(f"{where}: duplicate id {r.id}")
        found += [
            f"{where}: used by {u} is not a row of the document" for u in r.used_by if u not in ids
        ]
        if r.id in r.used_by:
            found.append(f"{where}: the row names itself in Used by")
        if not r.top and not r.used_by:
            found.append(f"{where}: nothing calls it (not a top caller, no Used by)")
    return found


def inherited(
    rows: Sequence[Row],
    own: Sequence[Collection[str]],
    links: Callable[[Row], Iterable[str]],
) -> list[set[str]]:
    """Return, per row, its ``own`` items, else those of the rows ``links`` names (row ids).

    A row with none of its own inherits them transitively, through linked rows that have none
    either; the rows are read in order with ``own`` (``served``: cards through Used by).
    """
    by_id = {r.id: (r, set(o)) for r, o in zip(rows, own, strict=True) if r.id}
    found: list[set[str]] = []
    for r, mine in zip(rows, own, strict=True):
        items, todo, seen = set(mine), [] if mine else list(links(r)), {r.id}
        while todo:
            linked = by_id.get(todo.pop())
            if linked is None or linked[0].id in seen:
                continue
            seen.add(linked[0].id)
            items |= linked[1]
            todo += [] if linked[1] else list(links(linked[0]))
        found.append(items)
    return found


def served(rows: Sequence[Row]) -> list[set[str]]:
    """Return, per row, the cards it serves: its own, else those of its callers (Used by).

    A row with Cards ``-`` inherits the cards of the rows that call it, transitively through
    callers that have no card of their own either (owner 2026-11-24).
    """
    return inherited(rows, [r.cards for r in rows], lambda r: r.used_by)


def outside_table(path: Path, title: str) -> list[tuple[str, str]]:
    """Return the (card, file) pairs of the ``| Card | File | Why |`` table under ``title``.

    The section starts at the heading line that contains ``title`` and ends at the next heading.
    """
    pairs: list[tuple[str, str]] = []
    inside = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            inside = bool(title) and title.casefold() in line.casefold()
        elif inside and line.lstrip().startswith("|"):
            cells = _cells(line)
            if len(cells) >= 2 and not _rule(cells) and cells[0].casefold() != "card":  # noqa: PLR2004
                pairs.append((cells[0], cells[1]))
    return pairs


def outside_args(doc: Path, title: str, read: Callable[[str], str | None]) -> dict[str, Any]:
    """Return the ``check`` arguments for the section ``title`` of ``doc`` (``read``: file text)."""
    if not title or not doc.is_file():
        return {}
    return {"outside": outside_table(doc, title), "exists": lambda f: read(f) is not None}


def check(
    rows: Sequence[Row],
    version: str,
    versions: Mapping[str, str],
    squads: Mapping[str, str],
    *,
    outside: Sequence[tuple[str, str]] = (),
    exists: Callable[[str], bool] = lambda _file: False,
) -> Report:
    """Compare the rows with the cards of ``version``.

    ``versions`` maps every card that is to be built to its version; ``squads`` maps a card to
    its squad (a card without one is counted under ``-``). A row with an id serves a
    functionality: a card of its own or one inherited through Used by (``served``).
    ``outside`` lists (card, file) of cards served by a non-code file (deployment, config): such
    a card is served when ``exists(file)`` and no function row maps it, else it is a problem.
    """
    wanted = [c for c, v in versions.items() if v == version]
    if not wanted:
        known = ", ".join(sorted(set(versions.values())))
        msg = f"no card of version {version!r}; versions: {known}"
        raise ValueError(msg)
    report = Report(functions=len(rows), problems=_row_problems(rows))
    report.problems += [
        f"row {r.id} serves no functionality (no card, none inherited through Used by)"
        for r, cards in zip(rows, served(rows), strict=True)
        if r.id and not cards
    ]
    ids = {r.id for r in rows if r.id}
    mapped = {c for r in rows for c in r.cards}
    listed: set[str] = set()
    for card, file in outside:
        if card in mapped:
            report.problems.append(
                f"card {card} is listed as served by {file} and mapped to a function"
            )
        elif not exists(file):
            report.problems.append(
                f"card {card}: its file {file} does not exist in the code at HEAD"
            )
        else:
            listed.add(card)
    mapped |= listed
    for card in wanted:
        squad = squads.get(card, "-")
        cards, done = report.counts.get(squad, (0, 0))
        report.counts[squad] = (cards + 1, done + (card in mapped))
        if card not in mapped:
            report.missing.append(card)
    for r in rows:
        where = f"line {r.line} {r.label}"
        for card in r.cards:
            if card not in versions:
                report.problems.append(f"{where}: card {card} is unknown or not built")
            elif versions[card] != version:
                report.problems.append(f"{where}: card {card} is of version {versions[card]}")
        called = [i for m in CALLED_BY.finditer(r.note) for i in re.split(r"\s*,\s*", m[1])]
        if not r.cards and not r.top and not (called and set(called) <= ids):
            report.extra.append(f"{r.label}: {r.note or 'NO REASON'}")
    return report


def _defs(tree: ast.AST, prefix: str = "") -> dict[str, _Def]:
    """Return the functions of a module and the methods of its classes, by qualified name."""
    found: dict[str, _Def] = {}
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, _Def):
            found[prefix + node.name] = node
        elif isinstance(node, ast.ClassDef):
            found.update(_defs(node, f"{prefix}{node.name}."))
    return found


def compare(rows: Sequence[Row], source: Callable[[str], str | None]) -> list[str]:
    """Return where the code differs from the rows; ``source`` gives a file's text, or None.

    A difference is a file or function that is missing, a file that does not parse, a signature
    whose arguments, annotations, defaults or return annotation differ (text spacing does not
    count), a property or a static or class method (the document's ``def`` line carries no
    decorator, so it names a plain function), or a public function of a listed file that
    the document does not name.
    """
    found: list[str] = []
    for file in dict.fromkeys(r.file for r in rows):
        mine = {r.name: r for r in rows if r.file == file}
        text = source(file)
        if text is None:
            found.append(f"{file}: the file is missing ({len(mine)} functions)")
            continue
        try:
            defs = _defs(ast.parse(text))
        except SyntaxError as exc:
            found.append(f"{file}: the file does not parse: {exc}")
            continue
        for name, row in mine.items():
            want = _parse(row.signature)
            if name not in defs:
                found.append(f"{row.label}: the function is missing")
            elif want is not None and _contract(want) != _contract(defs[name]):
                line = ast.get_source_segment(text, defs[name]) or ""
                found.append(
                    f"{row.label}: the signature differs: document `{row.signature}`, "
                    f"code line {defs[name].lineno} `{line.splitlines()[0].strip()}`"
                )
        found += [
            f"{file} {name}: a public function the document does not name"
            for name in defs
            if name not in mine and not any(p.startswith("_") for p in name.split("."))
        ]
    return found


def unexplained(rows: Sequence[Row], found: Sequence[str], *, built: bool) -> list[str]:
    """Return the differences of ``compare`` that the document does not explain.

    A row marked ``APPROVED-FIX`` in its Note may differ. Before the skeleton is created in the
    code (not ``built``) a missing file or function is expected; afterwards nothing may be missing.
    """
    marked = tuple(f"{r.label}: " for r in rows if FIX in r.note)
    return [d for d in found if not d.startswith(marked) and (built or "is missing" not in d)]


def render(report: Report) -> str:
    """Return the coverage table and the lists as text."""
    lines = ["| Squad | cards | mapped | missing |", "|---|---|---|---|"]
    counts = report.counts.values()
    total = (sum(c for c, _ in counts), sum(d for _, d in counts))
    rows = [*sorted(report.counts.items()), ("all", total)]
    lines += [f"| {s} | {cards} | {done} | {cards - done} |" for s, (cards, done) in rows]
    lines.append(f"functions: {report.functions}, extra (no card): {len(report.extra)}")
    for title, items in (
        ("missing", [", ".join(report.missing)] if report.missing else []),
        ("extra", report.extra),
        ("problems", report.problems),
    ):
        count = len(report.missing) if title == "missing" else len(items)
        lines += [f"{title} ({count}):", *(f"  {i}" for i in items)]
    return "\n".join(lines)
