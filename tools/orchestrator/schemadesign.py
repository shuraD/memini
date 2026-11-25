"""The machine check of the schema design document (the ``schema-design`` step; no model call).

The document starts from the queries the skeleton's top callers send to the store and derives the
schema from them, in this order (each table is found by its header, ``skeleton.table``):

1. ``| Id | Name | Query | Read or Write | What flow | Top caller | Description | Complexity for
   space | Complexity for speed |``: one row per query. Id is the unique query id, Name a short
   name of what it does, Query the Cypher; Top caller lists the skeleton row ids that send it
   (``<row id>[, <row id>]``). Read or Write is read, add, update or delete, and the rows of one
   kind sit together.
2. ``| Node | Description | Queries |`` and ``| Relationship | From -> To | Description |
   Queries |``: only what the queries name.
3. ``| Owner | Property | Written by | Read by | Index | Verdict |``: a node or relationship
   property, the query ids that write and read it, ``yes: <kind>: <why>`` or ``no: <why>``,
   and the verdict: no reader PROPOSE REMOVE, a reader but no writer ADD WRITE, else KEEP.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from tools.orchestrator import flowmerge, skeleton

QUERY = (
    "Id",
    "Name",
    "Query",
    "Read or Write",
    "What flow",
    "Top caller",
    "Description",
    "Complexity for space",
    "Complexity for speed",
)
NODE = ("Node", "Description", "Queries")
RELATIONSHIP = ("Relationship", "From -> To", "Description", "Queries")
PROPERTY = ("Owner", "Property", "Written by", "Read by", "Index", "Verdict")
READ = "read"
KINDS = (READ, "add", "update", "delete")
KEEP, REMOVE, ADD_WRITE = "KEEP", "PROPOSE REMOVE", "ADD WRITE"
VERDICTS = (KEEP, REMOVE, ADD_WRITE)
_NONE = ("", "-")
_INDEX = {"yes": 3, "no": 2}  # an Index cell: its parts (yes + kind + why, no + why)
_INDEX_NEEDS = {"yes": "a kind and a why", "no": "a why"}
_ID = re.compile(r"^`?([A-Za-z][\w.-]*)`?$")
_NODE = re.compile(r"\(\s*\w*\s*:\s*`?([A-Za-z_]\w*)")
_REL = re.compile(r"\[\s*\w*\s*:\s*`?([A-Za-z_]\w*)")


@dataclass(frozen=True)
class Query:
    """One row of the query table."""

    id: str
    name: str
    text: str
    kind: str
    flow: str
    rows: tuple[str, ...]  # the skeleton rows (top callers) its Top caller cell names
    cells: tuple[str, ...]  # the row's cells, as written


def _cells(row: Sequence[str], n: int) -> list[str]:
    return [*row, *[""] * n][:n]


def _ids(cell: str) -> list[str]:
    return [i for i in re.split(r"[,\s]+", cell) if i not in _NONE]


def queries(doc: Path) -> list[Query]:
    """Return the rows of the query table of ``doc`` (none: no document or no table)."""
    if not doc.is_file():
        return []
    found: list[Query] = []
    for given in skeleton.table(doc, QUERY):
        cells = _cells(given, len(QUERY))
        named = _ID.match(cells[0].strip())
        found.append(
            Query(
                id=named[1] if named else cells[0].strip(),
                name=cells[1].strip(),
                text=cells[2].strip("` "),
                kind=cells[3].strip("` ").casefold(),
                flow=cells[4].strip("` "),
                rows=tuple(_ids(cells[5].replace("`", ""))),
                cells=tuple(cells),
            )
        )
    return found


def is_design(doc: Path) -> bool:
    """Return True when ``doc`` holds a query table (it is a schema design document)."""
    return bool(queries(doc))


def _named(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text) is not None


def _flows_by_row(flow_doc: Path, rows: Sequence[skeleton.Row]) -> dict[str, set[str]]:
    """Return each skeleton row (by id, else label) with the flows of the steps it implements."""
    where = flowmerge.steps(flow_doc)
    found: dict[str, set[str]] = {}
    for step, labels in flowmerge.per_step(flow_doc, rows).items():
        for label in labels:
            found.setdefault(label, set()).update(where[step])
    return found


def _query_problems(
    qs: Sequence[Query], flows: Collection[str] | None, by_row: dict[str, set[str]], ids: set[str]
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for n, q in enumerate(qs, 1):
        where = f"query row {n} ({q.id or '?'})"
        if not _ID.match(q.id):
            found.append(f"{where}: the Id cell {q.id!r} is not a query id (Q1, Q2, ...)")
        elif q.id in seen:
            found.append(f"{where}: the query id {q.id} is used twice")
        seen.add(q.id)
        found += [
            f"{where}: {QUERY[i]} is empty"
            for i, cell in enumerate(q.cells)
            if cell.strip(" `") in _NONE
        ]
        if q.kind and q.kind not in KINDS:
            found.append(f"{where}: Read or Write {q.kind!r} is not one of {', '.join(KINDS)}")
        if flows is not None and q.flow and q.flow not in flows:
            found.append(f"{where}: What flow {q.flow!r} is not a flow of the flow-merge document")
        if not q.rows:
            found.append(f"{where}: the Top caller cell names no skeleton row id")
        for r in q.rows:
            if r not in ids:
                found.append(f"{where}: the Top caller {r!r} is no skeleton row")
            elif by_row.get(r) and q.flow and q.flow not in by_row[r]:
                found.append(f"{where}: {q.flow} is not a flow of row {r} ({sorted(by_row[r])})")
    order = [q.kind for q in qs if q.kind in KINDS]
    for kind in KINDS:
        spots = [i for i, k in enumerate(order) if k == kind]
        if spots and spots[-1] - spots[0] + 1 != len(spots):
            found.append(f"the {kind} queries are not grouped: put the rows of one kind together")
    return found


def _coverage(
    qs: Sequence[Query], rows: Sequence[skeleton.Row], by_row: dict[str, set[str]]
) -> list[str]:
    """Return the top callers whose flow reads or writes the store but sends no query."""
    touching = {r.id or r.label for r in rows if r.reads or r.writes}
    store_flows = set[str]().union(*(by_row.get(t, set()) for t in touching))
    sent = {r for q in qs for r in q.rows}
    return [
        f"top caller {r.id} reads or writes the store (its flow does) but no query names it "
        "in a Top caller cell"
        for r in rows
        if r.id
        and r.top
        and r.id not in sent
        and ((r.id in touching) or (by_row.get(r.id, set()) & store_flows))
    ]


def _table(doc: Path, header: Sequence[str]) -> list[list[str]]:
    return [_cells(c, len(header)) for c in skeleton.table(doc, header)]


def _use_problems(
    where: str, name: str, cell: str, qs: dict[str, Query], kinds: Collection[str] | None
) -> list[str]:
    """Return where the query ids of ``cell`` are no query, or no query naming ``name``."""
    found: list[str] = []
    for qid in _ids(cell):
        q = qs.get(qid)
        if q is None:
            found.append(f"{where}: {qid} is not a query id of the query table")
        elif not _named(q.text, name):
            found.append(f"{where}: query {qid} does not name {name}")
        elif kinds is not None and (q.kind == READ) != (kinds == {READ}):
            need = "read" if kinds == {READ} else "write"
            found.append(f"{where}: query {qid} is a {q.kind}, it must {need}")
    return found


def _schema_problems(doc: Path, qs: Sequence[Query]) -> list[str]:
    by_id = {q.id: q for q in qs}
    nodes = _table(doc, NODE)
    rels = _table(doc, RELATIONSHIP)
    found: list[str] = []
    for header, table in ((NODE, nodes), (RELATIONSHIP, rels)):
        if not table:
            found.append(f"no rows in the {header[0]} table")
    for table, last in ((nodes, 2), (rels, 3)):
        for cells in table:
            where = f"{cells[0]}"
            if not _ids(cells[last]):
                found.append(f"{where}: no query uses it (Queries is empty)")
            found += [f"{where}: {c} is empty" for c in cells[1:last] if c.strip() in _NONE]
            found += _use_problems(where, cells[0], cells[last], by_id, None)
    named_nodes, named_rels = {c[0] for c in nodes}, {c[0] for c in rels}
    for q in qs:
        found += [
            f"query {q.id}: node {n} is not in the Node table"
            for n in dict.fromkeys(_NODE.findall(q.text))
            if n not in named_nodes
        ]
        found += [
            f"query {q.id}: relationship {n} is not in the Relationship table"
            for n in dict.fromkeys(_REL.findall(q.text))
            if n not in named_rels
        ]
    return found + _property_problems(doc, by_id, named_nodes | named_rels)


def _property_problems(doc: Path, by_id: dict[str, Query], owners: set[str]) -> list[str]:
    props = _table(doc, PROPERTY)
    found = [] if props else [f"no rows in the {PROPERTY[0]}/{PROPERTY[1]} table"]
    for owner, name, written, read, index, verdict in props:
        where = f"property {owner}.{name}"
        if owner not in owners:
            found.append(f"{where}: {owner} is neither a node nor a relationship of tables 2")
        writers, readers = _ids(written), _ids(read)
        if not writers and not readers:
            found.append(f"{where}: no query writes or reads it")
        found += _use_problems(where, name, written, by_id, set(KINDS) - {READ})
        found += _use_problems(where, name, read, by_id, {READ})
        found += _index_problems(where, index)
        want = REMOVE if not readers else (ADD_WRITE if not writers else KEEP)
        if verdict.strip() != want:
            found.append(
                f"{where}: verdict {verdict!r} must be {want} "
                f"({len(writers)} writing and {len(readers)} reading queries)"
            )
    return found


def _index_problems(where: str, index: str) -> list[str]:
    parts = [p.strip() for p in index.split(":")]
    head = parts[0].casefold()
    need = _INDEX.get(head)
    if need is None:
        return [f"{where}: Index {index!r} is not 'yes: <kind>: <why>' or 'no: <why>'"]
    if len(parts) < need or any(p in _NONE for p in parts[1:need]):
        return [f"{where}: Index {index!r} needs {_INDEX_NEEDS[head]}"]
    return []


def problems(doc: Path, rows: Sequence[skeleton.Row], flow_doc: Path | None) -> list[str]:
    """Return where the schema design document ``doc`` breaks its rules (none: it passes).

    ``rows`` are the skeleton rows; ``flow_doc`` is the flow-merge document (None: no flow-merge
    step is on, so What flow is not checked against flow ids; a document not yet written fails).
    """
    if not doc.is_file():
        return [f"{doc.name} is not written"]
    qs = queries(doc)
    if not qs:
        return [f"{doc.name} has no query table ({' | '.join(QUERY)})"]
    if flow_doc is not None and not flow_doc.is_file():
        return ["the flow-merge document is not written: What flow cannot be checked"]
    by_row = _flows_by_row(flow_doc, rows) if flow_doc else {}
    flows = flowmerge.flow_ids(flow_doc) if flow_doc else None
    found = _query_problems(qs, flows, by_row, {r.id for r in rows if r.id})
    found += _coverage(qs, rows, by_row)
    return found + _schema_problems(doc, qs)


def counts(doc: Path) -> dict[str, int]:
    """Return the numbers of a schema design document (none: it holds no query table)."""
    qs = queries(doc)
    if not qs:
        return {}
    props = _table(doc, PROPERTY)
    kinds = Counter(q.kind for q in qs)
    verdicts = Counter(p[5].strip() for p in props)
    found = {
        "Design queries": len(qs),
        "Design nodes": len(_table(doc, NODE)),
        "Design relationships": len(_table(doc, RELATIONSHIP)),
        "Design properties": len(props),
        "Design indexes": sum(p[4].strip().casefold().startswith("yes") for p in props),
    }
    found |= {f"Query kind {k}": kinds[k] for k in KINDS}
    return found | {f"Property verdict {v}": verdicts[v] for v in VERDICTS}
