"""The schema usage proof of a scope: every stored item, who wrote it, who writes and reads it.

``schema-census`` (machine, no model call) builds the item list from the union of the schema
files of ``[schema_census] files``, the live store's census (``[inventory.stores.<store>]
census``, read-only, only on a local host; skipped with a note when it cannot be asked) and the
old code's query strings (``cypherscan``). An item the skeleton declares in a Reads or Writes
cell and no source knows is added with the source ``new``. The list is kept in
``<state_dir>/schema-census/<scope>.json`` and written as the machine section of the schema
document, one row per item:

    | Item | Source | What it is for | Card | Old reader / writer | New reader | New writer
    | Reader kind | Verdict |

The machine fills Item, Source, Old reader / writer, and New reader / New writer from the
skeleton's Reads and Writes (``<row id> <function>``). The other cells are the review's; a
re-run keeps them, and keeps every row of the table the census does not list.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tools.orchestrator import cypherscan, inventory, skeleton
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
_SHOWN = 3  # old uses shown per role in a cell; the census file keeps them all


@dataclass
class Item:
    """One stored item of the census."""

    kind: str  # node, relationship, node property, relationship property, value
    sources: list[str] = field(default_factory=list)
    old_writers: list[str] = field(default_factory=list)
    old_readers: list[str] = field(default_factory=list)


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
        dataclasses.replace(store, queries=store.census), cfg.inventory.local_hosts, env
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
    return found, note + (f" ({asked['error']})" if asked.get("error") else "")


def declared(rows: Sequence[skeleton.Row], item: str) -> tuple[list[str], list[str]]:
    """Return the rows (``<id> <function>``) that read and that write ``item``.

    An allowed value (``Label.property=value``) is read and written by the rows of its property.
    """
    names = {item, item.partition("=")[0]}
    readers = [f"{r.id} {r.name}" for r in rows if names & set(r.reads)]
    writers = [f"{r.id} {r.name}" for r in rows if names & set(r.writes)]
    return readers, writers


def census(
    cfg: Config, rows: Sequence[skeleton.Row], env: Mapping[str, str]
) -> tuple[dict[str, Item], list[str]]:
    """Return the scope's items (schema, live store, old code, declared new) and the notes."""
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
        for name, u in uses.items():
            item = _add(items, name, u.kind, "old")
            item.old_writers += u.writers
            item.old_readers += u.readers
        notes.append(f"old code {old}: {len(uses)} items in its query strings")
    else:
        notes.append("old code: none")
    for r in rows:
        for name in (*r.reads, *r.writes):
            if name not in items and name.partition("=")[0] not in items:
                _add(items, name, "declared", "new")
    for item in items.values():
        item.sources.sort(key=SOURCES.index)
    return dict(sorted(items.items())), notes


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


def table(
    items: Mapping[str, Item], rows: Sequence[skeleton.Row], kept: Mapping[str, Mapping[str, str]]
) -> list[dict[str, str]]:
    """Return the section's rows: the census items, then every other row the document holds.

    The machine cells come from the census and the skeleton; the review's cells are kept.
    """
    out: list[dict[str, str]] = []
    for name in [*items, *(k for k in kept if k not in items)]:
        item = items.get(name)
        readers, writers = declared(rows, name)
        old = kept.get(name, {})
        row = {h: old.get(h, "") for h in HEADER}
        row["Item"] = name
        row["Source"] = ", ".join(item.sources) if item else old.get("Source", "") or "new"
        row["Old reader / writer"] = _old(item) if item else "-"
        row["New reader"] = ", ".join(readers) or "-"
        row["New writer"] = ", ".join(writers) or "-"
        out.append(row)
    return out


def section(table_rows: Iterable[Mapping[str, str]], notes: Sequence[str]) -> str:
    """Return the machine section of the schema document as text."""
    lines = [START, "", "| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(_cell(r[h]) for h in HEADER) + " |" for r in table_rows]
    lines += ["", "Census notes:", *(f"- {n}" for n in notes), "", END]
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
    new = section(table(items, rows, doc_rows(doc)), notes)
    head, start, rest = text.partition(START)
    tail = rest.partition(END)[2] if start else "\n"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(head.rstrip("\n") + "\n\n" + new + tail, encoding="utf-8")
    return doc


def take(cfg: Config, scope: str, env: Mapping[str, str]) -> tuple[dict[str, Item], list[str]]:
    """Take the census of ``scope`` (schema-census): keep it and write the document's section."""
    sk_doc = cfg.skeleton.doc("skeleton", scope)
    if not sk_doc.is_file():
        msg = f"{sk_doc} is not written: the census reads the skeleton's Reads and Writes"
        raise ValueError(msg)
    rows, _ = skeleton.read(sk_doc)
    items, notes = census(cfg, rows, env)
    save(cfg, scope, items, notes)
    write(cfg, scope, rows)
    return items, notes
