"""The schema usage proof of a scope: every stored item, who wrote it, who writes and reads it.

``schema-census`` (machine, no model call) builds the item list from the union of the schema
files of ``[schema_census] files``, the live store's census (``[inventory.stores.<store>]
census``, read-only, only on a local host; skipped with a note when it cannot be asked) and the
old code's query strings (``cypherscan``; an old label or type under its new name from
``[schema_census] renames``; only the uses inside the old files and functions the scope's card
evidence cites: an old item used only elsewhere is no row, a note counts them). An item the
skeleton declares in a Reads or Writes cell and no source knows is added with the source
``new``, unless the old code writes its owner's properties at run time (``<owner>.*``): it then
has that writer. An owner with ``group_old_only`` items or
more that only the old code knows and the skeleton does not declare gets one row
``old-only:<owner>`` for them (its members are kept in the census file). The list is kept in
``<state_dir>/schema-census/<scope>.json`` and written as the machine section of the schema
document, one row per item:

    | Item | Source | What it is for | Card | Old reader / writer | New reader | New writer
    | Reader kind | Verdict |

The machine fills Item, Source, Old reader / writer, New reader / New writer from the
skeleton's Reads and Writes (``<row id> <function>``), the Verdict (``verdict``) and the summary.
What it is for, Card and Reader kind are the review's; a re-run keeps them. A row of the table
the census does not list (an item no source knows and no skeleton row declares) is dropped,
never turned into an ADD. ``problems`` is ``schema-check``: the document against the census, the
skeleton and the cards. ``skeleton_problems`` is the skeleton check's part: a Note naming a stored
item its row does not declare, an item under an old name, and a written new item no row reads.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tools.orchestrator import cypherscan, docfix, inventory, skeleton
from tools.orchestrator.config import Config

HEADER = (
    "Item",
    "Source",
    "What it is for",
    "Card",
    "Old reader / writer",
    "New reader",
    "New writer",
    "Reader kind",
    "Verdict",
)
START = "<!-- schema-census: written by the machine; the review fills only its own cells -->"
END = "<!-- /schema-census -->"
SOURCES = ("schema", "live", "old", "new")
REVIEW_CELLS = ("What it is for", "Card", "Reader kind")
SUMMARY = ("Verdict", "Count")
KINDS = ("decides", "answers", "reports")  # a reader of kind decides or answers keeps the item
KEEP, ADD, WAITING = "KEEP", "ADD", "WAITING"
UNDECLARED = "UNDECLARED"  # a schema file item no skeleton row reads or writes: the skeleton's
REMOVE, LOST = "PROPOSE REMOVE", "PROPOSE REMOVE + LOST READER"
CLOSEST = 3  # an ADD names this many existing items it was compared with
_CLOSEST = re.compile(r"\bClosest:\s*([^;|]*)")
_SHOWN = 3  # old uses shown per role in a cell; the census file keeps them all


@dataclass
class Item:
    """One stored item of the census."""

    kind: str  # node, relationship, node property, relationship property, value
    sources: list[str] = field(default_factory=list)
    old_writers: list[str] = field(default_factory=list)
    old_readers: list[str] = field(default_factory=list)
    members: list[str] = field(default_factory=list)  # the items of a group row
    member_readers: dict[str, list[str]] = field(default_factory=dict)  # a member's old readers


GROUP = "old-only:"  # the item name of a group of old-only items: old-only:<owner>


def _add(items: dict[str, Item], name: str, kind: str, source: str) -> Item:
    item = items.setdefault(name, Item(kind))
    if source not in item.sources:
        item.sources.append(source)
    return item


def from_schema(cfg: Config) -> dict[str, str]:
    """Return item -> kind for every label, type, property and allowed value of the schema files."""
    c = cfg.census
    found: dict[str, str] = {}
    for path in c.files:
        if not path.is_file():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, kind in ((c.nodes_key, "node"), (c.relationships_key, "relationship")):
            for name, given in (data.get(key) or {}).items():
                found[str(name)] = kind
                spec = given if isinstance(given, Mapping) else {}
                for prop in spec.get(c.properties_key) or []:
                    found[f"{name}.{prop}"] = f"{kind} property"
                for prop, values in (spec.get(c.values_key) or {}).items():
                    found.update({f"{name}.{prop}={v}": "value" for v in values or []})
    return found


def from_store(cfg: Config, env: Mapping[str, str]) -> tuple[dict[str, str], str]:
    """Return item -> kind from the live store's census queries, and a note on how it went.

    Each census query returns rows with ``kind`` (node or relationship), ``name`` and
    ``property`` (null for none). The store is asked as the inventory asks it: only when its
    URI is set and on a local host; a store it cannot reach gives no item and a note.
    """
    store = next((s for s in cfg.inventory.stores if s.name == cfg.census.store), None)
    if store is None or not store.census:
        return {}, f"live store {cfg.census.store or '-'}: no census query configured"
    asked = inventory._ask(
        dataclasses.replace(store, queries=store.census),
        cfg.inventory.local_hosts,
        inventory.store_env(cfg, env),
    )
    found: dict[str, str] = {}
    for rows in asked.get("results", {}).values():
        for row in rows:
            if not isinstance(row, Mapping) or not row.get("name"):
                continue
            kind = "relationship" if str(row.get("kind")) == "relationship" else "node"
            found[str(row["name"])] = kind
            if row.get("property"):
                found[f"{row['name']}.{row['property']}"] = f"{kind} property"
    note = f"live store {store.name}: {asked['state']}"
    note += f" ({asked['error']})" if asked.get("error") else ""
    if asked["state"] != "reachable":
        note += " - the live store was NOT read: no item comes from it"
    return found, note


def declared(rows: Sequence[skeleton.Row], item: str) -> tuple[list[str], list[str]]:
    """Return the rows (``<id> <function>``) that read and that write ``item``.

    An allowed value (``Label.property=value``) is read and written by the rows of its property.
    """
    names = {item, item.partition("=")[0]}
    readers = [f"{r.id} {r.name}" for r in rows if names & set(r.reads)]
    writers = [f"{r.id} {r.name}" for r in rows if names & set(r.writes)]
    return readers, writers


def declarers(rows: Sequence[skeleton.Row], item: str) -> list[str]:
    """Return the rows that read or write ``item`` or one of its properties (a label's)."""
    base = item.partition("=")[0]
    return [
        f"{r.id} {r.name}"
        for r in rows
        if any(
            n.partition("=")[0] == base or n.startswith(f"{base}.") for n in (*r.reads, *r.writes)
        )
    ]


def census(
    cfg: Config,
    rows: Sequence[skeleton.Row],
    env: Mapping[str, str],
    evidence: str | None = None,
) -> tuple[dict[str, Item], list[str]]:
    """Return the scope's items (schema, live store, old code, declared new) and the notes.

    With ``evidence`` (the scope's card lines and their old-code evidence) an old use counts
    only inside an old file or function it cites; an old item with no such use is no item, and
    one note gives their number.
    """
    items: dict[str, Item] = {}
    for name, kind in from_schema(cfg).items():
        _add(items, name, kind, "schema")
    live, note = from_store(cfg, env)
    notes = [note]
    for name, kind in live.items():
        _add(items, name, kind, "live")
    old = cfg.skeleton.old_code
    if old is not None and old.is_dir():
        c = cfg.census
        uses = cypherscan.scan(old, cfg.skeleton.old_code_skip, c.writer_clauses, c.reader_clauses)
        files = cypherscan.cited(evidence) if evidence is not None else None
        outside = 0
        for name, u in uses.items():
            writers, readers = (
                [w for w in found if files is None or cypherscan.in_scope(w, files)]
                for found in (u.writers, u.readers)
            )
            if not writers and not readers:
                outside += 1
                continue
            item = _add(items, cypherscan.rename(name, c.renames), u.kind, "old")
            item.old_writers += [w for w in writers if w not in item.old_writers]
            item.old_readers += [w for w in readers if w not in item.old_readers]
        notes.append(f"old code {old}: {len(uses)} items in its query strings")
        if files is not None:
            notes.append(
                f"old code: {outside} items used only outside the old code the scope's cards "
                f"cite ({len(files)} files) are no rows"
            )
    else:
        notes.append("old code: none")
    for r in rows:
        for name in (*r.reads, *r.writes):
            if name not in items and name.partition("=")[0] not in items:
                dynamic = items.get(f"{name.partition('.')[0]}.{cypherscan.DYNAMIC}")
                if dynamic is None or "." not in name:
                    _add(items, name, "declared", "new")
                    continue
                item = _add(items, name, dynamic.kind, "old")
                item.old_writers += dynamic.old_writers
    named = {n.partition("=")[0] for r in rows for n in (*r.reads, *r.writes)}
    _group(items, named, cfg.census.group_old_only)
    for item in items.values():
        item.sources.sort(key=SOURCES.index)
    return dict(sorted(items.items())), notes


def _group(items: dict[str, Item], declared_names: set[str], least: int) -> None:
    """Put the old-only items of each owner with ``least`` of them or more into one group item."""
    owners: dict[str, list[str]] = {}
    for name, item in items.items():
        if item.sources == ["old"] and name.partition("=")[0] not in declared_names:
            owners.setdefault(re.split(r"[.=]", name)[0], []).append(name)
    for owner, names in owners.items() if least > 0 else ():
        if len(names) < least:
            continue
        group = Item("group", ["old"], members=sorted(names))
        for name in names:
            member = items.pop(name)
            group.old_writers += [w for w in member.old_writers if w not in group.old_writers]
            group.old_readers += [w for w in member.old_readers if w not in group.old_readers]
            group.member_readers[name] = member.old_readers
        items[f"{GROUP}{owner}"] = group


def path(cfg: Config, scope: str) -> Path:
    """Return the file that keeps the scope's census list."""
    return cfg.state_dir / "schema-census" / f"{scope}.json"


def save(cfg: Config, scope: str, items: Mapping[str, Item], notes: Sequence[str]) -> Path:
    """Keep the census list of ``scope``; return its file."""
    out = path(cfg, scope)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"notes": list(notes), "items": {n: dataclasses.asdict(i) for n, i in items.items()}}
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return out


def load(cfg: Config, scope: str) -> tuple[dict[str, Item], list[str]] | None:
    """Return the kept census list of ``scope`` and its notes (None: never taken)."""
    if not path(cfg, scope).is_file():
        return None
    data: dict[str, Any] = json.loads(path(cfg, scope).read_text(encoding="utf-8"))
    return {n: Item(**i) for n, i in data["items"].items()}, list(data["notes"])


def _old(item: Item) -> str:
    cells: list[str] = []
    if item.members:
        more = len(item.members) - _SHOWN
        shown = ", ".join(item.members[:_SHOWN]) + (f" +{more} more" if more > 0 else "")
        cells.append(f"{len(item.members)} items: {shown}")
    for tag, uses in (("W", item.old_writers), ("R", item.old_readers)):
        cells += [f"{tag} {u}" for u in uses[:_SHOWN]]
        cells += [f"{tag} +{len(uses) - _SHOWN} more"] if len(uses) > _SHOWN else []
    return "; ".join(cells) or "-"


def doc_rows(doc: Path) -> dict[str, dict[str, str]]:
    """Return the schema document's item rows: item -> column -> cell (first row of an item)."""
    if not doc.is_file():
        return {}
    found: dict[str, dict[str, str]] = {}
    for given in skeleton.table(doc, HEADER):
        cells = [*given, *[""] * len(HEADER)][: len(HEADER)]
        found.setdefault(cells[0], dict(zip(HEADER, cells, strict=True)))
    return found


def _cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").split())


def verdict(
    cfg: Config,
    item: Item | None,
    row: Mapping[str, str],
    readers: Sequence[str],
    by: Sequence[str] = (),
) -> str:
    """Return the machine's verdict of one item row.

    A Card cell naming an open decision is WAITING <decision>; an item no source knows is ADD;
    an item of the schema file no skeleton row reads or writes (``by``: ``declarers``; a label
    is declared by its properties) is UNDECLARED (the skeleton must declare it, the review
    cannot judge it); a new reader of kind decides or answers KEEPs it;
    an old reader with no new reader is PROPOSE REMOVE + LOST READER; readers that only report,
    or none, PROPOSE REMOVE.
    """
    open_decision = (
        re.search(cfg.census.decision, row.get("Card", "")) if cfg.census.decision else None
    )
    if open_decision:
        return f"{WAITING} {open_decision[0]}"
    if item is None or item.sources == ["new"]:
        return ADD
    if "schema" in item.sources and not by:
        return UNDECLARED
    kinds = set(re.findall(r"\w+", row.get("Reader kind", "")))
    if readers and kinds & set(KINDS[:2]):
        return KEEP
    return LOST if item.old_readers and not readers else REMOVE


def counts(table_rows: Iterable[Mapping[str, str]]) -> dict[str, int]:
    """Return the number of rows per verdict (WAITING without its decision id)."""
    found: dict[str, int] = {}
    for r in table_rows:
        key = WAITING if r["Verdict"].startswith(WAITING) else r["Verdict"]
        found[key] = found.get(key, 0) + 1
    return found


def table(
    cfg: Config,
    items: Mapping[str, Item],
    rows: Sequence[skeleton.Row],
    kept: Mapping[str, Mapping[str, str]],
) -> list[dict[str, str]]:
    """Return the section's rows: one per census item (a row of an item it lacks is dropped).

    The machine cells come from the census and the skeleton; the review's cells are kept.
    """
    out: list[dict[str, str]] = []
    for name, item in items.items():
        readers, writers = declared(rows, name)
        old = kept.get(name, {})
        row = {h: old.get(h, "") for h in HEADER}
        row["Item"] = name
        row["Source"] = ", ".join(item.sources)
        row["Old reader / writer"] = _old(item)
        row["New reader"] = ", ".join(readers) or "-"
        row["New writer"] = ", ".join(writers) or "-"
        row["Verdict"] = verdict(cfg, item, row, readers, declarers(rows, name))
        out.append(row)
    return out


def section(table_rows: Sequence[Mapping[str, str]], notes: Sequence[str]) -> str:
    """Return the machine section of the schema document as text."""
    lines = [START, "", "| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(_cell(r[h]) for h in HEADER) + " |" for r in table_rows]
    lines += ["", "Census notes:", *(f"- {n}" for n in notes)]
    lines += ["", "Summary (the machine counts the verdicts):", "", "| Verdict | Count |"]
    lines += ["|---|---|", *(f"| {v} | {n} |" for v, n in sorted(counts(table_rows).items()))]
    lines += ["", END]
    return "\n".join(lines)


def write(cfg: Config, scope: str, rows: Sequence[skeleton.Row]) -> Path:
    """Write the machine section of the schema document from the kept census list.

    Text outside the section is kept; a document without the section gets it at its end.
    """
    kept = load(cfg, scope)
    if kept is None:
        msg = f"no census of {scope}: run schema-census {scope}"
        raise ValueError(msg)
    items, notes = kept
    doc = cfg.skeleton.doc(cfg.census.document, scope)
    text = doc.read_text(encoding="utf-8") if doc.is_file() else f"# Schema usage: {scope}\n\n"
    new = section(table(cfg, items, rows, doc_rows(doc)), notes)
    head, start, rest = text.partition(START)
    tail = rest.partition(END)[2] if start else "\n"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(head.rstrip("\n") + "\n\n" + new + tail, encoding="utf-8")
    return doc


def take(
    cfg: Config, scope: str, env: Mapping[str, str], cards: Sequence[str] = ()
) -> tuple[dict[str, Item], list[str]]:
    """Take the census of ``scope`` (schema-census): keep it and write the document's section.

    The old code counts only where the scope's cards (``cards``: an explicit list) cite it.
    """
    sk_doc = cfg.skeleton.doc("skeleton", scope)
    if not sk_doc.is_file():
        msg = f"{sk_doc} is not written: the census reads the skeleton's Reads and Writes"
        raise ValueError(msg)
    rows, _ = skeleton.read(sk_doc)
    items, notes = census(cfg, rows, env, docfix.scope_evidence(cfg, scope, cards))
    save(cfg, scope, items, notes)
    write(cfg, scope, rows)
    return items, notes


def _cited(cell: str) -> list[tuple[str, str]]:
    """Return the ``<row id> <function>`` entries of a New reader or New writer cell."""
    entries = [e.split() for e in cell.split(",") if e.strip() not in ("", "-")]
    return [(e[0], " ".join(e[1:])) for e in entries]


def _row_problems(
    cfg: Config,
    name: str,
    row: Mapping[str, str],
    *,
    items: Mapping[str, Item],
    rows: Sequence[skeleton.Row],
    known: set[str],
) -> list[str]:
    """Return what is wrong with one item row of the document."""
    where = f"item {name}"
    found: list[str] = []
    readers, writers = declared(rows, name)
    by_id = {r.id: r for r in rows if r.id}
    for column, role, want in (("New reader", "reads", readers), ("New writer", "writes", writers)):
        cited = _cited(row[column])
        for row_id, function in cited:
            r = by_id.get(row_id)
            if r is None or r.name != function:
                found.append(f"{where}: {column} {row_id} {function} is not a skeleton row")
            elif f"{row_id} {function}" not in want:
                found.append(f"{where}: {column} {row_id} does not declare it in its {role}")
        found += [
            f"{where}: {column} misses {w}, which {role} it"
            for w in want
            if tuple(w.split(" ", 1)) not in cited
        ]
    if row["What it is for"].strip() in ("", "-"):
        found.append(f"{where}: What it is for is empty")
    ids = [c for c in re.split(r"[,\s]+", row["Card"]) if c and c != "-"]
    if not ids:
        found.append(f"{where}: no card (a card of the scope, a ticket or an open decision)")
    decision = cfg.census.decision
    found += [
        f"{where}: Card {c} is no card of the scope, no ticket and no open decision"
        for c in ids
        if c not in known and not (decision and re.fullmatch(decision, c))
    ]
    found += [
        f"{where}: Reader kind {k!r} is not one of {', '.join(KINDS)}"
        for k in re.findall(r"[^,\s]+", row["Reader kind"])
        if k not in (*KINDS, "-")
    ]
    item = items.get(name)
    want_verdict = verdict(cfg, item, row, readers, declarers(rows, name))
    if want_verdict == UNDECLARED:
        found.append(
            f"{where}: undeclared - an item of the schema file no skeleton row reads or writes "
            f"{skeleton.OWNED}"
        )
    if row["Verdict"] != want_verdict:
        found.append(
            f"{where}: the verdict is {row['Verdict']!r}, the machine's is {want_verdict!r}"
        )
    if want_verdict == ADD:
        if not readers:
            found.append(
                f"{where}: ADD needs a new reader (a skeleton row that reads it) {skeleton.OWNED}"
            )
        notes = [m[1] for cell in row.values() if (m := _CLOSEST.search(cell))]
        named = [c.strip() for note in notes for c in note.split(",")]
        existing = [c for c in named if c in items and items[c].sources != ["new"]]
        if len(existing) < CLOSEST:
            found.append(f"{where}: ADD needs a 'Closest:' note naming {CLOSEST} existing items")
    return found


def problems(cfg: Config, scope: str, rows: Sequence[skeleton.Row], known: set[str]) -> list[str]:
    """Return where the scope's schema document breaks its rules (schema-check; none: it passes).

    ``known`` is the card ids of the scope and the ticket ids. The item set must equal the
    census list (no row dropped, merged, or doubled; a cell holds one item); every new reader
    and writer cites a skeleton row that declares the item; What it is for is filled; Card cites
    a known id; the verdict and the summary counts are the machine's.
    """
    kept = load(cfg, scope)
    if kept is None:
        return [f"no census of {scope}: run schema-census {scope}"]
    items = kept[0]
    doc = cfg.skeleton.doc(cfg.census.document, scope)
    if not doc.is_file():
        return [f"{doc.name} is not written"]
    found: list[str] = []
    listed = [c[0] for c in skeleton.table(doc, HEADER)]
    for name in sorted({n for n in listed if listed.count(n) > 1}):
        found.append(f"item {name} has {listed.count(name)} rows")
    for name in listed:
        if re.search(r"[,;]|\s", name.partition("=")[0]):
            found.append(f"row {name!r}: one item per row")
    found += [
        f"item {n} of the census has no row (dropped or merged)" for n in items if n not in listed
    ]
    table_rows = doc_rows(doc)
    found += [
        f"item {n} is not in the census and no skeleton row declares it: a stale row, drop it"
        for n in table_rows
        if n not in items
    ]
    table_rows = {n: r for n, r in table_rows.items() if n in items}
    for name, row in table_rows.items():
        found += _row_problems(cfg, name, row, items=items, rows=rows, known=known)
    summary = {c[0]: c[1] for c in skeleton.table(doc, SUMMARY) if len(c) > 1}
    computed = counts(
        {**r, "Verdict": verdict(cfg, items[n], r, declared(rows, n)[0], declarers(rows, n))}
        for n, r in table_rows.items()
    )
    for key in sorted({*computed, *summary}):
        given, rows_give = summary.get(key, "0"), computed.get(key, 0)
        if given != str(rows_give):
            found.append(f"summary: {key} counts {given}, the rows give {rows_give}")
    return found


_MENTION = re.compile(r"(?<![\w./:])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?(?![\w(])")
_NAMED_KINDS = ("node property", "relationship property", "relationship")  # a Note names these


def note_items(cfg: Config, scope: str) -> dict[str, str]:
    """Return item -> kind of the items a Note may name: the schema files' and the census'.

    The scope's kept census gives its items (its new items left out, a group's members in).
    """
    found = dict(from_schema(cfg))
    kept = load(cfg, scope)
    for name, item in (kept[0] if kept else {}).items():
        if item.sources != ["new"]:
            found.setdefault(name, item.kind)
            found.update({m: "old" for m in item.members if m not in found})
    return found


def known_items(cfg: Config, scope: str) -> dict[str, str]:
    """Return item -> kind of every stored item a source knows, without asking the store.

    The items a Note may name (``note_items``) and the old code's query strings under their
    new names.
    """
    found = note_items(cfg, scope)
    old, c = cfg.skeleton.old_code, cfg.census
    if old is not None and old.is_dir():
        uses = cypherscan.scan(old, cfg.skeleton.old_code_skip, c.writer_clauses, c.reader_clauses)
        for name, u in uses.items():
            found.setdefault(cypherscan.rename(name, c.renames), u.kind)
    return found


def _existing(name: str, known: Mapping[str, str]) -> bool:
    base = name.partition("=")[0]
    dynamic = f"{base.partition('.')[0]}.{cypherscan.DYNAMIC}"
    return base in known or ("." in base and dynamic in known)


def skeleton_problems(cfg: Config, scope: str, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return the skeleton rows that do not declare the stored items they use (the stage check).

    A row's Note naming a property or relationship type (``Label.property``, ``REL_TYPE``) of
    the schema files or the census that its Reads and Writes do not list is refused (an
    interface row, which calls a core row, is not asked); an allowed value is no item, and a
    bare type name in a row that stores nothing (Reads and Writes ``-``) is prose. A Reads or
    Writes item under an old name of ``[schema_census] renames`` is refused with its new name.
    A Writes item no source knows that no row reads is added functionality without a reader:
    it is refused, naming the closest existing items.
    """
    known = known_items(cfg, scope)
    noted = note_items(cfg, scope)
    values = {n.partition("=")[2] for n in noted if "=" in n}
    ids = {r.id for r in rows if r.id}
    read = {n.partition("=")[0] for r in rows for n in r.reads}
    found: list[str] = []
    for r in rows:
        where = f"line {r.line} {r.label}"
        own = {n.partition("=")[0] for n in (*r.reads, *r.writes)}
        owners = {n.partition(".")[0] for n in own}
        if skeleton.core_row(r, ids) is None:
            named = dict.fromkeys(m[0] for m in _MENTION.finditer(r.note))
            found += [
                f"{where}: the Note names the stored item {m}, which its Reads and Writes do "
                "not list"
                for m in named
                if noted.get(m) in _NAMED_KINDS
                and m not in values
                and m not in own
                and not ("." not in m and (m in owners or not own))
            ]
        for name in (*r.reads, *r.writes):
            new = cypherscan.rename(name, cfg.census.renames)
            if new != name:
                found.append(
                    f"{where}: {name} is an old name ([schema_census] renames); the schema's "
                    f"name is {new}"
                )
        for name in r.writes:
            base = name.partition("=")[0]
            if _existing(name, known) or base in read:
                continue
            closest = difflib.get_close_matches(base, list(known), n=CLOSEST, cutoff=0)
            found.append(
                f"{where}: writes {name}, which neither the schema file nor the census knows "
                "and no row reads: added functionality without a reader; use an existing item "
                f"(closest: {', '.join(closest) or '-'}) or add the row that reads it"
            )
    return found
