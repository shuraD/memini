"""The plan graph (a proof): VERSIONS, the skeleton, the split and the hold-out tests in one Neo4j.

Owner 2026-11-29: "Do the graph implementation first". It reads today's files and writes only to
the plan database (``PLAN_NEO4J_*``), which is never the dev/test database. ``plan-import``
loads it (MERGE on ids, so a re-import changes nothing), ``plan-check`` prints four gap checks,
``plan-export`` writes the skeleton's function table back from the graph and compares it.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from tools.orchestrator import schedule, skeleton, split
from tools.orchestrator.config import Config, Store, load_config
from tools.orchestrator.enqueue import table_cells

# Every label, key and relationship name of the model lives here.
VERSION, FUNCTION, FILE, TICKET, TEST = "VersionLine", "Function", "File", "Ticket", "Test"
KEY = {VERSION: "id", FUNCTION: "id", FILE: "path", TICKET: "id", TEST: "id"}
SERVES, IN, CALLS, IMPLEMENTED_BY, TESTS = "SERVES", "IN", "CALLS", "IMPLEMENTED_BY", "TESTS"
DEPENDS_ON, HARD, SOFT = "DEPENDS_ON", "hard", "soft"  # Ticket -> Ticket; kind on the edge
_SOFT_PART = re.compile(r"\bcalls:\s*([^;]*)")
COLUMNS = (
    "Id",
    "File",
    "Function",
    "Signature",
    "Cards",
    "Top caller",
    "Used by",
    "Reads",
    "Writes",
    "Note",
)
COLUMN_KEYS = ("id", "file", "name", "signature", "cards", "top", "used", "reads", "writes", "note")
TICKET_COLS = {
    "functions": 4,
    "cards": 5,
    "shared": 6,
    "db": 7,
    "depends": 8,
}  # split table columns
LIST_PROPS = ("libraries", "top_callers", "reads", "writes")  # Function properties that are lists
SET_PROPS = (  # the Function properties plan-set may change (id and file carry relationships)
    "name", "signature", "description", "type", "origin", "origin_path", *LIST_PROPS,
    "criteria", "dod",
)  # fmt: skip
VERSION_COLS = 4  # id, what, squad, status
_NONE = {"", "-"}
_ORIGIN = re.compile(r"\b(PORT|REUSE|NEW)\b(?:\s+([^\s;,)]+))?")
_LIBS = re.compile(r"library\s+([\w.-]+/[\w.:/-]+(?:,\s*[\w.-]+/[\w.:/-]+)*)")


def _items(cell: str) -> list[str]:
    return [i.strip() for i in cell.split(",") if i.strip() not in _NONE]


def _section(text: str, title: str) -> list[str]:
    parts = [p for p in re.split(r"^## ", text, flags=re.M) if p.startswith(title)]
    return parts[0].splitlines()[1:] if parts else []


def function_rows(text: str) -> list[dict[str, Any]]:
    """Return the rows of the "## Function rows" tables as dicts (the skeleton's columns)."""
    rows = []
    for line in _section(text, "Function rows"):
        c = table_cells(line) if line.startswith("|") else []
        if len(c) == len(COLUMNS) and c[0] != COLUMNS[0] and not set(c[0]) <= set("-: "):
            rows.append(
                dict(
                    zip(
                        (
                            "id",
                            "file",
                            "name",
                            "signature",
                            "cards",
                            "top",
                            "used",
                            "reads",
                            "writes",
                            "note",
                        ),
                        c,
                        strict=True,
                    )
                )
            )
    return rows


def _module(file: str) -> str:
    return re.sub(r"\.py$", "", file.removeprefix("src/")).replace("/", ".")


def parse(cfg: Config, version: str = "baseline") -> dict[str, list[Any]]:
    """Read the sources and return the nodes (by label) and relationship pairs (by name)."""
    out: dict[str, list[Any]] = {
        k: []
        for k in (
            VERSION,
            FUNCTION,
            FILE,
            TICKET,
            TEST,
            SERVES,
            IN,
            CALLS,
            IMPLEMENTED_BY,
            TESTS,
            DEPENDS_ON,
        )
    }
    current = ""
    for line in cfg.version_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
        c = table_cells(line) if line.startswith("|") else []
        if current and len(c) >= VERSION_COLS and re.fullmatch(r"[A-Za-z]+\d+", c[0]):
            out[VERSION].append(
                {"id": c[0], "what": c[1], "version": current, "squad": c[2], "status": c[3]}
            )
    skel = cfg.skeleton.dir / cfg.skeleton.documents["skeleton"].format(scope=version)
    rows = function_rows(skel.read_text(encoding="utf-8"))
    sp = split.document(cfg, version)
    cells = skeleton.table(sp, split.HEADER)
    lines = [split._line(sp, c) for c in cells]
    tops = {t for r in rows for t in _items(r["top"])} | {x.flow for x in lines}
    for r in rows:
        key = f"{_module(r['file'])}:{r['name']}"
        o = _ORIGIN.search(r["note"])
        libs = [x.strip().rstrip(".") for m in _LIBS.findall(r["note"]) for x in m.split(",")]
        out[FUNCTION].append(
            {
                "id": r["id"],
                "name": r["name"],
                "file": r["file"],
                "signature": r["signature"],
                "description": r["note"],
                "type": "top_caller" if key in tops else "function",
                "libraries": libs,
                "top_callers": _items(r["top"]),
                "reads": _items(r["reads"]),
                "writes": _items(r["writes"]),
                "origin": o[1] if o else "",
                "origin_path": (o[2] or "").rstrip(".`") if o else "",
            }
        )
        out[SERVES] += [(r["id"], v) for v in _items(r["cards"])]
        out[CALLS] += [(x, r["id"]) for x in _items(r["used"])]
    out[FILE] = [{"path": p} for p in dict.fromkeys(r["file"] for r in rows)]
    out[IN] = [(r["id"], r["file"]) for r in rows]
    for x, c in zip(lines, cells, strict=True):
        if not x.ticket:
            continue
        t = {
            "id": x.ticket,
            "name": x.name,
            "squad": x.squad,
            "order": x.label,
            "wave": x.wave,
            "flow": x.flow,
            "depends": c[TICKET_COLS["depends"]],
            "critical": "*" in c[0],
        }
        if not x.functions:
            t["cards"] = list(x.cards)  # a closing ticket has no function to serve the cards
        out[TICKET].append(t)
        out[DEPENDS_ON] += depends_edges(x.ticket, bool(x.functions), c[TICKET_COLS["depends"]])
        for col, i in ((n, TICKET_COLS[n]) for n in ("functions", "shared", "db")):
            out[IMPLEMENTED_BY] += [(f.split()[0], x.ticket, col) for f in split._items(c[i])]
    out[TICKET] = list({t["id"]: t for t in out[TICKET]}.values())
    by_ticket: dict[str, list[str]] = {}
    for f, t, _ in out[IMPLEMENTED_BY]:
        by_ticket.setdefault(t, []).append(f)
    for p in sorted(cfg.holdout_dir.glob("*/test_*.py")):
        if re.search(r"\.superseded-|\.old-|^retired-", p.parent.name):
            continue
        doc = (ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or "").splitlines()
        rel = f"{p.parent.name}/{p.name}"
        out[TEST].append({"id": rel, "title": doc[0] if doc else p.name, "path": str(p)})
        out[TESTS] += [(rel, f) for f in by_ticket.get(p.parent.name, [])]
    return out


def depends_edges(ticket: str, has_functions: bool, cell: str) -> list[tuple[str, str, str]]:
    """Return the (ticket, dependency, kind) edges of a Depends on cell.

    Owner-approved method (2026-11-26): only a closing ticket (no functions) waits HARD, for the
    tickets its cell lists; the ``calls:`` part of a coding ticket's cell is SOFT.
    """
    if not has_functions:
        return [(ticket, d, HARD) for d in _items(cell) if d != ticket]
    found = _SOFT_PART.search(cell)
    return [(ticket, d, SOFT) for d in _items(found[1]) if d != ticket] if found else []


_ENDS = {
    SERVES: (FUNCTION, VERSION),
    IN: (FUNCTION, FILE),
    CALLS: (FUNCTION, FUNCTION),
    IMPLEMENTED_BY: (FUNCTION, TICKET),
    TESTS: (TEST, FUNCTION),
    DEPENDS_ON: (TICKET, TICKET),
}


def cypher(name: str) -> str:
    # a relationship keeps pos (the cell order of its source) and col (a ticket's column)
    """Return the MERGE statement of a node label or relationship name (rows in ``$rows``)."""
    if name in KEY:
        # the graph is the source of truth (owner 2026-11-29): an import adds, never overwrites
        return (
            f"UNWIND $rows AS r MERGE (n:{name} {{{KEY[name]}: r.{KEY[name]}}}) "
            "ON CREATE SET n += r WITH n, r UNWIND keys(r) AS k WITH n, r, k "
            "WHERE n[k] IS NULL SET n[k] = r[k]"  # on a match: only what is null or missing
        )
    a, b = _ENDS[name]
    if name == DEPENDS_ON:  # the edge's kind rides in the row's third item
        return (
            f"UNWIND $rows AS x MATCH (a:{a} {{id: x.a}}) MATCH (b:{b} {{id: x.b}}) "
            f"MERGE (a)-[r:{name}]->(b) ON CREATE SET r.kind = x.col"
        )
    return (
        f"UNWIND $rows AS x MATCH (a:{a} {{{KEY[a]}: x.a}}) MATCH (b:{b} {{{KEY[b]}: x.b}}) "
        f"MERGE (a)-[r:{name}]->(b) ON CREATE SET r.pos = x.pos, r.col = x.col"
    )


def connect(env: Mapping[str, str], stores: Iterable[Store]) -> Any:
    """Return the plan database driver; refuse when it is unset or one of the dev/test stores.

    The user falls back to the dev store's user variable (never its password or URI).
    """
    uri = env.get("PLAN_NEO4J_URI", "")
    if not uri:
        raise SystemExit("plan graph: PLAN_NEO4J_URI is not set")
    dev = list(stores)
    if uri in {env.get(s.uri_env) for s in dev}:
        raise SystemExit("plan graph: PLAN_NEO4J_URI equals the dev database URI; use its own")
    user = env.get("PLAN_NEO4J_USER") or next((env.get(s.user_env, "") for s in dev), "")
    return GraphDatabase.driver(uri, auth=(user, env.get("PLAN_NEO4J_PASSWORD", "")))


def load(driver: Any, data: Mapping[str, list[Any]]) -> dict[str, int]:
    """MERGE every node and relationship; return the count of rows sent per name."""
    sent = {}
    with driver.session() as s:
        for name in (*KEY, *_ENDS):
            rows = (
                data[name]
                if name in KEY
                else [
                    {"a": e[0], "b": e[1], "pos": i, "col": (e[2:] or (None,))[0]}
                    for i, e in enumerate(data[name])
                ]
            )
            s.run(cypher(name), rows=rows)
            sent[name] = len(rows)
    return sent


_NO = "WHERE NOT {} RETURN {}.id AS id ORDER BY id"
CHECKS = (
    (
        "functions with no SERVES",
        f"MATCH (f:{FUNCTION}) " + _NO.format(f"(f)-[:{SERVES}]->()", "f"),
    ),
    (
        "functions with no IMPLEMENTED_BY (origin not REUSE)",
        f"MATCH (f:{FUNCTION}) WHERE f.origin <> 'REUSE' AND NOT (f)-[:{IMPLEMENTED_BY}]->() "
        "RETURN f.id AS id ORDER BY id",
    ),
    (
        "baseline version lines no function serves",
        f"MATCH (v:{VERSION} {{version: 'baseline'}}) " + _NO.format(f"()-[:{SERVES}]->(v)", "v"),
    ),
    ("functions with no TESTS", f"MATCH (f:{FUNCTION}) " + _NO.format(f"()-[:{TESTS}]->(f)", "f")),
)


def check(driver: Any) -> list[str]:
    """Run the four checks (read only); return the lines to print."""
    out = []
    with driver.session() as s:
        for title, q in CHECKS:
            ids = [r["id"] for r in s.run(q)]
            out.append(f"{title}: {len(ids)}" + (f" ({', '.join(ids[:20])})" if ids else ""))
    return out


def counts(driver: Any) -> list[str]:
    """Return the node and relationship counts of the plan graph."""
    with driver.session() as s:
        n = [
            f"{r['k']}: {r['n']}"
            for r in s.run("MATCH (n) RETURN labels(n)[0] AS k, count(*) AS n ORDER BY k")
        ]
        e = [
            f"{r['k']}: {r['n']}"
            for r in s.run("MATCH ()-[r]->() RETURN type(r) AS k, count(*) AS n ORDER BY k")
        ]
    return n + e


def _join(xs: Iterable[str]) -> str:
    return ", ".join(xs) or "-"


def _esc(text: str) -> str:
    return text.replace("|", "\\|")


def graph_rows(driver: Any) -> list[dict[str, str]]:
    """Return the Function rows of the graph, as the skeleton's cells (list cells in cell order)."""
    with driver.session() as s:
        fns = [dict(r["f"]) for r in s.run(f"MATCH (f:{FUNCTION}) RETURN f")]
        ends = {
            name: sorted(
                s.run(
                    f"MATCH (a:{FUNCTION})-[r:{name}]->(b) RETURN a.id AS a, b.id AS b, r.pos AS p"
                ),
                key=lambda r: (r["p"] is None, r["p"]),
            )
            for name in (SERVES, CALLS)
        }
    cards: dict[str, list[str]] = {}
    used: dict[str, list[str]] = {}
    for r in ends[SERVES]:
        cards.setdefault(r["a"], []).append(r["b"])
    for r in ends[CALLS]:
        used.setdefault(r["b"], []).append(r["a"])
    return [
        dict(zip(COLUMN_KEYS, (
            f["id"], f["file"], f["name"], f["signature"], _join(cards.get(f["id"], [])),
            _join(f["top_callers"]), _join(used.get(f["id"], [])),
            _join(f["reads"]), _join(f["writes"]), f["description"],
        ), strict=True))
        for f in fns
    ]  # fmt: skip


def rewrite(text: str, rows: list[dict[str, str]]) -> tuple[str, list[str]]:
    """Return the skeleton text with only the "## Function rows" table rows regenerated."""
    lines = {r["id"]: _row(r) for r in rows}
    return _rewrite(text, "Function rows", "Id", lines, lambda c: c[0])


def _rewrite(
    text: str, title: str, head: str, want: Mapping[str, str], ident: Callable[[list[str]], str]
) -> tuple[str, list[str]]:
    """Return ``text`` with the rows of the ``## <title>`` table replaced by ``want`` (by id).

    Every other line stays as it was. A row only the file has is kept and reported; a row only
    the graph has is added after the last row of the section and reported.
    """
    out: list[str] = []
    seen: set[str] = set()
    inside, last = False, 0

    def add_new() -> None:
        if inside and want.keys() - seen:
            out[last + 1 : last + 1] = [want[i] for i in sorted(want.keys() - seen)]

    for line in text.split("\n"):
        if line.startswith("## "):
            add_new()
            inside = line.startswith(f"## {title}")
        cells = table_cells(line) if inside and line.startswith("|") else []
        if len(cells) == len(COLUMN_KEYS) and cells[0] != head and not set(cells[0]) <= set("-: "):
            seen.add(ident(cells))
            if ident(cells) in want:
                line = want[ident(cells)]  # noqa: PLW2901
        if inside and len(cells) == len(COLUMN_KEYS):
            last = len(out)
        out.append(line)
    add_new()
    notes = [f"only in the file (kept): {', '.join(sorted(seen - want.keys())) or 'none'}"]
    notes.append(f"only in the graph (added): {', '.join(sorted(want.keys() - seen)) or 'none'}")
    return "\n".join(out), notes


def _row(r: dict[str, str]) -> str:
    return "| " + " | ".join(_esc(r[k]) for k in COLUMN_KEYS) + " |"


def _flat(text: str) -> list[str]:
    return [re.sub(r"\s*\|\s*", "|", x.strip()) for x in text.split("\n")]


def _report(out: Path, text: str, new: str, notes: list[str]) -> list[str]:
    differ = [
        i + 1 for i, (a, b) in enumerate(zip(_flat(text), _flat(new), strict=False)) if a != b
    ]
    first = f" (first: {', '.join(map(str, differ[:10]))})" if differ else ""
    return [
        f"export {out}: byte-identical {text == new}; lines differing (cell whitespace "
        f"ignored) {len(differ)}{first}",
        *notes,
    ]


def export(driver: Any, skeleton: Path, out: Path) -> list[str]:
    """Write a copy of ``skeleton`` with its function rows regenerated from the graph; compare."""
    text = skeleton.read_text(encoding="utf-8")
    new, notes = rewrite(text, graph_rows(driver))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new, encoding="utf-8")
    return _report(out, text, new, notes)


def ticket_cells(
    tickets: list[dict[str, Any]], impl: list[dict[str, Any]], cards: Mapping[str, list[str]]
) -> dict[str, list[str]]:
    """Return the ten cells of each ticket's row of the split table, by ticket id.

    The three function columns come from IMPLEMENTED_BY (by ``col``, in ``pos`` order). The
    Cards cell is not stored on a ticket with functions: it is its functions' SERVES in order.
    """
    out = {}
    for t in tickets:
        mine = sorted((e for e in impl if e["t"] == t["id"]), key=lambda e: e["p"])
        col = {c: [f"{e['f']} {e['n']}" for e in mine if e["col"] == c] for c in TICKET_COLS}
        fns = [e["f"] for e in mine]
        have = list(dict.fromkeys(c for f in fns for c in cards.get(f, [])))
        order = f"{t['order']} *" if t.get("critical") else t["order"]
        out[t["id"]] = [
            order, t["flow"], t["squad"] or "-", f"{t['id']}: {t['name']}", _join(col["functions"]),
            _join(have if fns else t.get("cards", [])), _join(col["shared"]), _join(col["db"]),
            t["depends"], str(t["wave"]),
        ]  # fmt: skip
    return out


def graph_tickets(driver: Any) -> dict[str, list[str]]:
    """Return the ten cells of every Ticket of the graph, by ticket id."""
    with driver.session() as s:
        tickets = [dict(r["t"]) for r in s.run(f"MATCH (t:{TICKET}) RETURN t")]
        impl = [
            dict(r)
            for r in s.run(
                f"MATCH (f:{FUNCTION})-[r:{IMPLEMENTED_BY}]->(t:{TICKET}) "
                "RETURN f.id AS f, f.name AS n, t.id AS t, r.col AS col, coalesce(r.pos, 0) AS p"
            )
        ]
        cards: dict[str, list[str]] = {}
        serves = s.run(
            f"MATCH (f:{FUNCTION})-[r:{SERVES}]->(v) RETURN f.id AS f, v.id AS v, r.pos AS p"
        )
        for r in sorted(serves, key=lambda r: (r["p"] is None, r["p"])):
            cards.setdefault(r["f"], []).append(r["v"])
    return ticket_cells(tickets, impl, cards)


def _ticket_row(cells: list[str]) -> str:
    return "| " + " | ".join(_esc(c) for c in cells) + " |"


def export_split(driver: Any, split_doc: Path, out: Path) -> list[str]:
    """Write a copy of ``split_doc`` with its "## Tickets" rows regenerated from the graph."""
    text = split_doc.read_text(encoding="utf-8")
    want = {i: _ticket_row(c) for i, c in graph_tickets(driver).items()}
    new, notes = _rewrite(
        text, "Tickets", split.HEADER[0], want, lambda c: c[3].partition(":")[0].strip()
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new, encoding="utf-8")
    return _report(out, text, new, notes)


def queue_lines(cfg: Config, driver: Any, version: str = "baseline") -> dict[str, str]:
    """Return each ticket's queue line (as ``enqueue`` writes it), its text rendered from the graph.

    The function rows and the ticket cells come from the graph; the text is made by the split's
    own ``_enqueue_args`` (its template), so a ticket reads as ``plan`` would queue it.
    """
    doc = cfg.skeleton.dir / cfg.skeleton.documents["skeleton"].format(scope=version)
    path = split.document(cfg, version)
    base, _ = rewrite(doc.read_text(encoding="utf-8"), graph_rows(driver))
    rows = graph_tickets(driver)
    lines = sorted(
        (split._line(path, c) for c in rows.values()),
        key=lambda x: schedule.order_key(f"{schedule.ORDER}: {x.label}"),
    )
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / doc.name
        copy.write_text(base, encoding="utf-8")
        for top in dict.fromkeys(x.flow for x in lines):
            args = split._enqueue_args(cfg, top, copy, path, [x for x in lines if x.flow == top])
            for tid, a in args.items():
                parts = (
                    tid,
                    a["module"],
                    ",".join(a["deps"]) or "-",
                    ",".join(a["sources"]),
                    a["text"],
                )
                out[tid] = " ".join(shlex.quote(x) for x in parts)
    return out


def compare_lines(made: Mapping[str, str], original: Path) -> list[str]:
    """Compare the made queue lines with an original queue file, by ticket id."""
    old = {shlex.split(x)[0]: x for x in original.read_text(encoding="utf-8").splitlines() if x}
    differ = sorted(i for i in old.keys() & made.keys() if old[i] != made[i])
    report = [
        f"against {original.name}: equal {len(old.keys() & made.keys()) - len(differ)}, "
        f"differ {len(differ)}, missing in the graph {len(old.keys() - made.keys())}, "
        f"only in the graph {len(made.keys() - old.keys())}"
    ]
    for i in differ[:3]:
        a, b = old[i], made[i]
        n = next(
            (k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
        )
        report.append(
            f"{i}: differ at char {n}: original {a[n - 20 : n + 40]!r} graph {b[n - 20 : n + 40]!r}"
        )
    return report


def set_property(driver: Any, fid: str, prop: str, value: str, words: str) -> tuple[Any, Any]:
    """Set one property of one Function; return (old, new). Refused without owner words."""
    if not words.strip():
        raise SystemExit("plan-set: --owner-words is required")
    if prop not in SET_PROPS:
        raise SystemExit(f"plan-set: unknown property {prop!r}; one of {', '.join(SET_PROPS)}")
    new: Any = _items(value) if prop in LIST_PROPS else value
    if prop == "criteria":  # one per line: a criterion holds commas
        new = [c.strip() for c in value.splitlines() if c.strip()]
    with driver.session() as s:
        found = s.run(f"MATCH (f:{FUNCTION} {{id: $id}}) RETURN f[$p] AS old", id=fid, p=prop)
        rows = list(found)
        if not rows:
            raise SystemExit(f"plan-set: no function {fid!r}")
        s.run(f"MATCH (f:{FUNCTION} {{id: $id}}) SET f[$p] = $v", id=fid, p=prop, v=new)
    return rows[0]["old"], new


def replay_changes(ledger: Path) -> list[dict[str, Any]]:
    """Return the latest ``plan_set`` of each (function, property) in the ops ledger, in order."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line) if line.strip() else {}
        if rec.get("action") == "plan_set":
            d = rec["details"]
            latest[(d["id"], d["property"])] = {
                "id": d["id"], "property": d["property"], "new": d["new"], "words": rec["reason"],
            }  # fmt: skip
    return list(latest.values())


def replay(driver: Any, changes: list[dict[str, Any]]) -> list[str]:
    """Set each change again (owner words kept); return one line per change."""
    out = []
    with driver.session() as s:
        for c in changes:
            s.run(
                f"MATCH (f:{FUNCTION} {{id: $id}}) SET f[$p] = $v",
                id=c["id"],
                p=c["property"],
                v=c["new"],
            )
            out.append(f"{c['id']}.{c['property']} <- {c['words']}")
    return out


def _fetch(ticket_id: str) -> list[dict[str, Any]]:
    """Return the Functions a Ticket is implemented by, each with its cards and called Functions."""
    cfg = load_config(Path(__file__).resolve().parents[2], env=os.environ)
    driver = connect(os.environ, cfg.inventory.stores)
    out = []
    with driver.session() as s:
        found = s.run(
            f"MATCH (f:{FUNCTION})-[i:{IMPLEMENTED_BY}]->(:{TICKET} {{id: $t}}) "
            "RETURN f, coalesce(i.pos, 0) AS p ORDER BY p, f.id",
            t=ticket_id,
        )
        for r in list(found):
            f = dict(r["f"])
            f["cards"] = [
                x["v"]
                for x in s.run(
                    f"MATCH (:{FUNCTION} {{id: $f}})-[r:{SERVES}]->(v) RETURN v.id AS v "
                    "ORDER BY coalesce(r.pos, 0)",
                    f=f["id"],
                )
            ]
            f["calls"] = [
                dict(x)
                for x in s.run(
                    f"MATCH (:{FUNCTION} {{id: $f}})-[r:{CALLS}]->(g:{FUNCTION}) "
                    f"OPTIONAL MATCH (g)-[:{IMPLEMENTED_BY}]->(o:{TICKET}) "
                    "RETURN g.id AS id, g.signature AS signature, o.id AS ticket "
                    "ORDER BY coalesce(r.pos, 0)",
                    f=f["id"],
                )
            ]
            out.append(f)
    driver.close()
    return out


def ticket_functions_text(ticket_id: str) -> str:
    """Return the plan graph's data of every Function the Ticket implements, as plain text."""
    blocks = []
    for f in _fetch(ticket_id):
        calls = "; ".join(  # a callee another ticket builds is faked, never tested (B-075)
            f"{c['id']} {c['signature']}"
            + (
                f" [built by {c['ticket']}: fake it through this signature; never test it]"
                if c.get("ticket") and c["ticket"] != ticket_id
                else ""
            )
            for c in f["calls"]
        )
        blocks.append(
            "\n".join(
                (
                    f"Function {f['id']}",
                    f"  file: {f['file']}",
                    f"  name: {f['name']}",
                    f"  signature: {f['signature']}",
                    f"  description: {f['description']}",
                    f"  type: {f['type']}",
                    f"  libraries: {_join(f['libraries'])}",
                    f"  reads: {_join(f['reads'])}",
                    f"  writes: {_join(f['writes'])}",
                    f"  serves: {_join(f['cards'])}",
                    f"  calls: {calls or '-'}",
                    f"  top callers: {_join(f['top_callers'])}",
                )
            )
        )
    return "\n\n".join(blocks)


def prompt_section(ticket_id: str) -> str:
    """Return the prompt block of a ticket's Functions, or "" when the plan graph is not set."""
    if not os.environ.get("PLAN_NEO4J_URI"):
        return ""
    text = ticket_functions_text(ticket_id) or "none"
    head = "Functions of this ticket (from the plan graph; the requirement is the card lines):"
    return f"\n{head}\n-----\n{text}\n-----\n"
