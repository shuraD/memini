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
4. ``| Item | Modeled as | Alternatives considered | Why this one (the queries that need it) |
   Cost space | Cost speed |``: one row per node label and per relationship type of table 2,
   with how it is modeled (node, relationship, property, label), the alternatives and the cost.

``plan_problems`` checks the queries against the plans the store gives for them (a separate
function: the document check works without a store), ``citation_problems`` the inventory names
a Description cites.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tools.orchestrator import flowmerge, inventory, skeleton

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
MODELING = (
    "Item",
    "Modeled as",
    "Alternatives considered",
    "Why this one (the queries that need it)",
    "Cost space",
    "Cost speed",
)
FORMS = ("node", "relationship", "property", "label")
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


def _chain(row: skeleton.Row, rows: Sequence[skeleton.Row]) -> list[skeleton.Row]:
    """Return ``row`` and the rows it calls, transitively (Used by links, core row, top caller)."""
    ids = {r.id for r in rows if r.id}
    found: dict[int, skeleton.Row] = {}
    todo = [row]
    while todo:
        r = todo.pop()
        if id(r) in found:
            continue
        found[id(r)] = r
        core = skeleton.core_row(r, ids)
        todo += [
            c
            for c in rows
            if (r.id and r.id in c.used_by)
            or (c.id and c.id == core)
            or (r.top and r.target in c.callers)
        ]
    return list(found.values())


def _reaches_store(chain: Sequence[skeleton.Row], gateway: str) -> bool:
    """Return whether a call chain reads or writes the store (through ``gateway`` when named)."""
    if gateway and not any(c.name == gateway for c in chain):
        return False
    return any(c.reads or c.writes for c in chain)


def _coverage(qs: Sequence[Query], rows: Sequence[skeleton.Row], gateway: str = "") -> list[str]:
    """Return the top callers whose own call chain reads or writes the store but send no query.

    ``gateway`` names the one function through which a top caller opens the store: when set, a
    top caller reaches the store only if its chain holds a row of that name (rows reached
    without it do not count). Empty: any row of the chain that reads or writes counts.
    """
    sent = {r for q in qs for r in q.rows}
    return [
        f"top caller {r.id} reads or writes the store (its call chain does) but no query names "
        "it in a Top caller cell"
        for r in rows
        if r.id and r.top and r.id not in sent and _reaches_store(_chain(r, rows), gateway)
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


def _cited(cell: str, prefixes: set[str]) -> list[str]:
    """Return the query ids (``<prefix><number>``) a cell names."""
    if not prefixes:
        return []
    pattern = "|".join(re.escape(p) for p in sorted(prefixes))
    return re.findall(rf"(?<![\w])(?:{pattern})\d+(?![\w])", cell)


def modeling_problems(doc: Path) -> list[str]:
    """Return where the modeling decisions table does not justify every node and relationship."""
    qs = queries(doc)
    table = _table(doc, MODELING)
    items = [c[0] for c in (*_table(doc, NODE), *_table(doc, RELATIONSHIP)) if c[0].strip()]
    found: list[str] = [] if table else [f"no rows in the {MODELING[0]} / {MODELING[1]} table"]
    given = Counter(c[0].strip().strip("`") for c in table)
    found += [f"modeling: {i} has no row in the modeling table" for i in items if i not in given]
    found += [f"modeling: {i} has {n} rows" for i, n in given.items() if n > 1]
    found += [
        f"modeling: {i} is neither a node nor a relationship" for i in given if i not in items
    ]
    ids = {q.id for q in qs}
    prefixes = {m[0] for i in ids if (m := re.match(r"[A-Za-z]+", i))}
    for cells in table:
        where = f"modeling {cells[0].strip()}"
        found += [
            f"{where}: {h} is empty"
            for h, c in zip(MODELING, cells, strict=True)
            if c.strip(" `") in _NONE
        ]
        if cells[1].strip(" `").casefold() not in FORMS:
            found.append(f"{where}: Modeled as {cells[1]!r} is not one of {', '.join(FORMS)}")
        cited = _cited(" ".join(cells[2:4]), prefixes)
        found += [
            f"{where}: {q} is not a query id of the query table"
            for q in dict.fromkeys(cited)
            if q not in ids
        ]
        if not any(q in ids for q in _cited(cells[3], prefixes)):
            found.append(f"{where}: Why this one names no query id of the query table")
    return found


def citation_problems(inv: Mapping[str, object], doc: Path) -> list[str]:
    """Return the inventory names the queries' Description cells cite that the inventory lacks."""
    return [
        f"query {q.id}: cites {c}, which is not in the inventory"
        for q in queries(doc)
        for c in inventory.missing_citations(inv, q.cells[6])
    ]


def designed_indexes(doc: Path) -> list[tuple[str, str]]:
    """Return the (label, property) pairs the Properties table marks ``Index: yes``."""
    return [
        (c[0].strip(), c[1].strip())
        for c in _table(doc, PROPERTY)
        if c[4].strip().casefold().startswith("yes")
    ]


def missing_indexes(doc: Path, live: Collection[tuple[str, str]]) -> list[str]:
    """Return a note per designed index the store does not have yet (the ones to create)."""
    have = set(live)
    return [
        f"index {o}.{p} designed, not in the store yet: create it (ensure_schema)"
        for o, p in designed_indexes(doc)
        if (o, p) not in have
    ]


def _designed_missing(
    doc: Path,
    q: Query,
    error: str,
    codes: Collection[str],
    live: Collection[tuple[str, str]] | None,
) -> bool:
    """Tell whether a plan error is a missing index the design declares and the store lacks.

    The error line carries one of ``codes``. The index counts as declared when the name the store
    quotes (``'chunk_embedding'``) is the designed label and property joined (case and separators
    aside), or when the query names the designed label and property.
    """
    if not any(c in error for c in codes):
        return False
    quoted = {re.sub(r"[\W_]", "", n).casefold() for n in re.findall(r"'([^']+)'", error)}
    have = set(live) if live is not None else set()
    for o, p in designed_indexes(doc):
        if (o, p) in have:
            continue
        if f"{o}{p}".casefold() in quoted or (_named(q.text, o) and _named(q.text, p)):
            return True
    return False


def plan_problems(
    doc: Path,
    plans: Mapping[str, Sequence[inventory.Operator] | str],
    scans: Collection[str],
    products: Collection[str],
    live: Collection[tuple[str, str]] | None = None,
    *,
    notices: Mapping[str, Sequence[tuple[str, str]]] | None = None,
    deprecated: Collection[str] = (),
    index_missing: Collection[str] = (),
) -> list[str]:
    """Return where the store's plans of the queries break the rules (none: they pass).

    ``plans`` maps a query text to its operators (type, details) or to the store's error line
    (the text does not parse). A plan with a product operator is refused; so is a scan operator
    (``scans``) over a label (all nodes when its details give none) with an indexed property the
    query names: the Properties table marks it ``Index: yes``. ``live`` is the (label, property)
    pairs the store has an index on: a designed index not among them cannot be used by a plan
    yet, so its scan is no refusal (``missing_indexes`` notes it); None: unknown, all count.
    ``notices`` maps a query text to the (code, text) notifications of its plan: one whose code is
    in ``deprecated`` refuses the query and quotes the replacement the store names; any other
    notification (a missing label on an empty store, ...) is no problem. An error line with a
    code in ``index_missing`` on a designed index the store lacks is no refusal either
    (``missing_indexes`` notes it); on an index the design does not declare it stays one.
    """
    indexed = [(o, p) for o, p in designed_indexes(doc) if live is None or (o, p) in set(live)]
    found: list[str] = []
    for q in queries(doc):
        plan = plans.get(q.text)
        if plan is None:
            continue
        where = f"query {q.id}"
        found += [
            f"{where}: the store says it is deprecated: {text}"
            for code, text in (notices or {}).get(q.text, ())
            if code in deprecated
        ]
        if isinstance(plan, str):
            if _designed_missing(doc, q, plan, index_missing, live):
                continue
            found.append(f"{where}: the store does not parse it: {plan}")
            continue
        for kind, details in plan:
            op = kind.split("@")[0]
            if op in products:
                found.append(f"{where}: its plan has a {op} (a join with no shared key)")
            elif op in scans:
                labels = re.findall(r":\s*`?(\w+)", details)
                found += [
                    f"{where}: its plan scans {op} {details!r}, but {o}.{p} has an index"
                    for o, p in indexed
                    if (o in labels if labels else _named(q.text, o)) and _named(q.text, p)
                ]
    return found


def problems(
    doc: Path,
    rows: Sequence[skeleton.Row],
    flow_doc: Path | None,
    *,
    gateway: str = "",
) -> list[str]:
    """Return where the schema design document ``doc`` breaks its rules (none: it passes).

    ``rows`` are the skeleton rows; ``flow_doc`` is the flow-merge document (None: no flow-merge
    step is on, so What flow is not checked against flow ids; a document not yet written fails).
    ``gateway`` is the function name every top caller opens the store through ([skeleton]
    store_gateway; empty: not used, see ``_coverage``).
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
    found += _coverage(qs, rows, gateway)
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
