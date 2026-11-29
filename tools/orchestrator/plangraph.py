"""The plan graph (a proof): VERSIONS, the skeleton, the split and the hold-out tests in one Neo4j.

Owner 2026-11-29: "Do the graph implementation first". It reads today's files and writes only to
the plan database (``PLAN_NEO4J_*``), which is never the dev/test database. ``plan-import``
loads it (MERGE on ids, so a re-import changes nothing), ``plan-check`` prints four gap checks,
``plan-export`` writes the skeleton's function table back from the graph and compares it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from tools.orchestrator import split
from tools.orchestrator.config import Config, Store
from tools.orchestrator.enqueue import table_cells

# Every label, key and relationship name of the model lives here.
VERSION, FUNCTION, FILE, TICKET, TEST = "VersionLine", "Function", "File", "Ticket", "Test"
KEY = {VERSION: "id", FUNCTION: "id", FILE: "path", TICKET: "id", TEST: "id"}
SERVES, IN, CALLS, IMPLEMENTED_BY, TESTS = "SERVES", "IN", "CALLS", "IMPLEMENTED_BY", "TESTS"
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
LIST_PROPS = ("libraries", "top_callers", "reads", "writes")  # Function properties that are lists
SET_PROPS = (  # the Function properties plan-set may change (id and file carry relationships)
    "name", "signature", "description", "type", "origin", "origin_path", *LIST_PROPS,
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
        for k in (VERSION, FUNCTION, FILE, TICKET, TEST, SERVES, IN, CALLS, IMPLEMENTED_BY, TESTS)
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
    _, _, lines = split.read(split.document(cfg, version))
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
    for x in lines:
        if x.ticket:
            out[TICKET].append(
                {
                    "id": x.ticket,
                    "name": x.name,
                    "squad": x.squad,
                    "order": x.label,
                    "wave": x.wave,
                    "status": "unknown",
                }
            )
            out[IMPLEMENTED_BY] += [(f, x.ticket) for f in x.functions]
    out[TICKET] = list({t["id"]: t for t in out[TICKET]}.values())
    by_ticket: dict[str, list[str]] = {}
    for f, t in out[IMPLEMENTED_BY]:
        by_ticket.setdefault(t, []).append(f)
    for p in sorted(cfg.holdout_dir.glob("*/test_*.py")):
        if re.search(r"\.superseded-|\.old-|^retired-", p.parent.name):
            continue
        doc = (ast.get_docstring(ast.parse(p.read_text(encoding="utf-8"))) or "").splitlines()
        rel = f"{p.parent.name}/{p.name}"
        out[TEST].append({"id": rel, "title": doc[0] if doc else p.name, "path": str(p)})
        out[TESTS] += [(rel, f) for f in by_ticket.get(p.parent.name, [])]
    return out


_ENDS = {
    SERVES: (FUNCTION, VERSION),
    IN: (FUNCTION, FILE),
    CALLS: (FUNCTION, FUNCTION),
    IMPLEMENTED_BY: (FUNCTION, TICKET),
    TESTS: (TEST, FUNCTION),
}


def cypher(name: str) -> str:
    """Return the MERGE statement of a node label or relationship name (rows in ``$rows``)."""
    if name in KEY:
        return f"UNWIND $rows AS r MERGE (n:{name} {{{KEY[name]}: r.{KEY[name]}}}) SET n += r"
    a, b = _ENDS[name]
    return (
        f"UNWIND $rows AS x MATCH (a:{a} {{{KEY[a]}: x.a}}) MATCH (b:{b} {{{KEY[b]}: x.b}}) "
        f"MERGE (a)-[r:{name}]->(b) SET r.pos = x.pos"  # pos: the cell order of the skeleton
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
                else [{"a": a, "b": b, "pos": i} for i, (a, b) in enumerate(data[name])]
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
    """Return the skeleton text with only the "## Function rows" table rows regenerated.

    Every other line stays as it was. A row only the skeleton has is kept and reported; a row only
    the graph has is added after the last row of the section and reported.
    """
    want = {r["id"]: r for r in rows}
    out: list[str] = []
    seen: set[str] = set()
    inside, last = False, 0
    for line in text.split("\n"):
        if line.startswith("## "):
            if inside and want.keys() - seen:  # the section ends: add the graph-only rows
                out[last + 1 : last + 1] = [_row(want[i]) for i in sorted(want.keys() - seen)]
            inside = line.startswith("## Function rows")
        cells = table_cells(line) if inside and line.startswith("|") else []
        if len(cells) == len(COLUMN_KEYS) and cells[0] in want:
            seen.add(cells[0])
            line = _row(want[cells[0]])  # noqa: PLW2901
        if inside and len(cells) == len(COLUMN_KEYS):
            last = len(out)
        out.append(line)
    old = {r["id"] for r in function_rows(text)}
    notes = [f"only in the skeleton (kept): {', '.join(sorted(old - want.keys())) or 'none'}"]
    notes.append(f"only in the graph (added): {', '.join(sorted(want.keys() - old)) or 'none'}")
    return "\n".join(out), notes


def _row(r: dict[str, str]) -> str:
    return "| " + " | ".join(_esc(r[k]) for k in COLUMN_KEYS) + " |"


def _flat(text: str) -> list[str]:
    return [re.sub(r"\s*\|\s*", "|", x.strip()) for x in text.split("\n")]


def export(driver: Any, skeleton: Path, out: Path) -> list[str]:
    """Write a copy of ``skeleton`` with its function rows regenerated from the graph; compare."""
    text = skeleton.read_text(encoding="utf-8")
    new, notes = rewrite(text, graph_rows(driver))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new, encoding="utf-8")
    differ = [
        i + 1 for i, (a, b) in enumerate(zip(_flat(text), _flat(new), strict=False)) if a != b
    ]
    same_rows = function_rows(text) == function_rows(new)
    first = f" (first: {', '.join(map(str, differ[:10]))})" if differ else ""
    return [
        f"export {out}: function rows equal {same_rows}; lines differing (cell whitespace "
        f"ignored) {len(differ)}{first}",
        *notes,
    ]  # fmt: skip


def set_property(driver: Any, fid: str, prop: str, value: str, words: str) -> tuple[Any, Any]:
    """Set one property of one Function; return (old, new). Refused without owner words."""
    if not words.strip():
        raise SystemExit("plan-set: --owner-words is required")
    if prop not in SET_PROPS:
        raise SystemExit(f"plan-set: unknown property {prop!r}; one of {', '.join(SET_PROPS)}")
    new: Any = _items(value) if prop in LIST_PROPS else value
    with driver.session() as s:
        found = s.run(f"MATCH (f:{FUNCTION} {{id: $id}}) RETURN f[$p] AS old", id=fid, p=prop)
        rows = list(found)
        if not rows:
            raise SystemExit(f"plan-set: no function {fid!r}")
        s.run(f"MATCH (f:{FUNCTION} {{id: $id}}) SET f[$p] = $v", id=fid, p=prop, v=new)
    return rows[0]["old"], new
