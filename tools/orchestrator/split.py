"""The Planner's split of a version: flows, an order, waves and small tickets with their squads.

Owner 2026-11-26: "we need someone responsible to split the job in groups ... it should be part
of the planner ... and I want the file that I can see it". The method is the owner-approved
"Flow-Closure Waves" (research approved-split-method-20261126T112730Z, owner 2026-11-26):

1. Wave 1 is the walking skeleton: the thinnest flow through every layer (``[split.layers]``)
   that needs no data from another flow. Each next flow is the ready one (its data is in place)
   with the least new work.
2. Outside-in: a flow's first ticket holds its top caller (and its failing end-to-end test). A
   flow takes only the shared-layer and DB functions it reaches (owner decision 1).
3. Small tickets: one file, at most ``ticket_max_lines`` estimated lines and
   ``ticket_max_functions`` functions, callers before callees.
4. Balance: a ticket goes to its home squad unless that squad passes ``balance`` x its fair
   share of the wave; then to the least-loaded squad (cross-squad calls accepted, decision 3).
5. Waves overlap: a ticket's tests may fake a callee that is still a stub (decision 2), so no
   ticket waits for another; a wave closes when its flows' real end-to-end tests pass.
6. Code decides, the Planner explains: this module computes the closures, the order, the sizes,
   the tickets, the squads and the waves; the Planner (``[split] prompt``) only names each ticket
   and writes one Reason line per flow, and the tool checks it moved nothing.

``split --version <v>`` writes ``SPLIT-<version>.md`` next to the skeleton. ``split-approve``
records the owner's words with a snapshot and its SHA-256 under
``<state_dir>/split-history/<version>/approved-<UTC time>/``. ``plan --version --top-caller``
queues the flow's tickets (``plan_flow``), each to its own squad, only while the approved split
and the skeleton it was cut from are unchanged.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import heapq
import json
import re
import shutil
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from tools.orchestrator import (
    agent_inbox,
    config,
    docfix,
    engine,
    enqueue,
    layout,
    planner,
    skeleton,
    skeletonstage,
    state,
)
from tools.orchestrator import schedule as picking  # the runners' pick (``Order:`` labels)
from tools.orchestrator.config import Config

FLOW, SHARED, DB = "flow", "shared", "db"  # the layer of a function within a flow
HEADER = (
    "Order",
    "Flow (top caller)",
    "Squad",
    "Ticket",
    "Functions",
    "Cards",
    "Shared parts added",
    "DB functions",
    "Depends on",
    "Wave",
)
ORDER_HEADER = (
    "Order",
    "Flow (top caller)",
    "Wave",
    "New functions",
    "New lines",
    "Needs data of",
    "Green at",
    "Reason",
)
EARLIER_HEADER = ("Flow (top caller)", "Functions", "From flow")
_NONE = ("", "-")
_SKELETON = re.compile(r"^Skeleton: (\S+) sha256 ([0-9a-f]{64})\s*$", re.MULTILINE)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_Def = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Function:
    """One function of the skeleton as a flow needs it.

    ``lines`` is its estimated new lines: (the file's estimated lines - its lines on main) /
    the file's unbuilt rows, from the skeleton's size budget table (0 for a built function or a
    file without a size row). It is a proxy of agent time, good for comparing plans.
    """

    key: str  # the row id, or <file>:<function> for a row without one
    row: skeleton.Row
    kind: str  # FLOW, SHARED or DB
    stub: bool  # not built on main: missing, or its body only raises NotImplementedError
    cards: tuple[str, ...]  # the version's cards of its own row
    lines: int = 0

    @property
    def label(self) -> str:
        """Return the function as the split document names it: the key, then the name."""
        return f"{self.key} {self.row.name}" if self.row.id else self.key


@dataclass(frozen=True)
class Flow:
    """One flow: a top caller and every function it reaches (its dispatcher included)."""

    top: str
    head: skeleton.Row
    functions: tuple[Function, ...]

    def labels(self, kind: str) -> set[str]:
        """Return the stored labels (``Label`` of ``Label.property``) it ``reads`` or ``writes``."""
        return {i.split(".")[0] for f in self.functions for i in getattr(f.row, kind)}

    def props(self, kind: str) -> set[str]:
        """Return the stored properties (``Label.property``) it ``reads`` or ``writes``."""
        return {i for f in self.functions for i in getattr(f.row, kind)}


@dataclass(frozen=True)
class Ticket:
    """One ticket of the split: functions of one file, its squad, wave and the Planner's name."""

    id: str
    functions: tuple[Function, ...]  # none: the flow's closing ticket (``closing``)
    deps: tuple[str, ...] = ()  # queue deps: only a closing ticket has them (decision 2)
    squad: str = ""
    wave: int = 0
    name: str = ""
    module: str = ""  # a closing ticket's file: the top caller's
    label: str = ""  # its ``Order:`` label (``[split] order_label``): the runners pick by it
    card_ids: tuple[str, ...] = ()  # a closing ticket's cards: the top caller's

    @property
    def closing(self) -> bool:
        """Return True for a flow's closing ticket: its real end-to-end run, no fakes."""
        return not self.functions

    @property
    def cards(self) -> tuple[str, ...]:
        """Return the version's cards the ticket's functions serve, in order."""
        return self.card_ids or tuple(dict.fromkeys(c for f in self.functions for c in f.cards))

    @property
    def lines(self) -> int:
        """Return the ticket's estimated new lines."""
        return sum(f.lines for f in self.functions)

    @property
    def file(self) -> str:
        """Return the one file the ticket's functions live in."""
        return self.module or self.functions[0].row.file


@dataclass(frozen=True)
class Planned:
    """One flow of the split: order, wave, tickets, data needs; ``earlier``: key -> its flow."""

    order: int
    flow: Flow
    wave: int
    tickets: tuple[Ticket, ...]
    earlier: Mapping[str, str]
    needs: tuple[str, ...]  # the top callers of the flows whose data its end-to-end test needs
    walking: bool = False  # the walking skeleton
    after: tuple[str, ...] = ()  # the flows whose whole path it reuses (``contained``)
    green: int = 0  # when its closing ticket finishes in the schedule (estimated lines)
    reason: str = ""
    level: int = 0  # its bottom level in the flow data graph (``flow_levels``)

    @property
    def lines(self) -> int:
        """Return the flow's new lines (its tickets)."""
        return sum(t.lines for t in self.tickets)


@dataclass(frozen=True)
class Schedule:
    """The list schedule of the split's ticket graph and its bounds (estimated lines)."""

    finish: Mapping[str, int]  # ticket id -> its finish
    makespan: int
    critical: tuple[str, ...]  # the critical path over the hard edges (queue waits)
    critical_lines: int
    bound: int  # lower bound: max(critical path, total lines / slots)
    closes: Mapping[int, int]  # wave -> when its last closing ticket finishes
    calls: tuple[str, ...] = ()  # the longest call chain (soft edges: not blocking)
    calls_lines: int = 0


@dataclass(frozen=True)
class Line:
    """One row of the split document's ticket table, as ``plan`` reads it back."""

    order: int  # the flow's place in the split's order
    flow: str
    squad: str
    ticket: str  # "" for a flow with nothing left to build
    functions: tuple[str, ...]  # the keys of the Functions, Shared and DB columns
    cards: tuple[str, ...]
    deps: tuple[str, ...]  # queue deps: none from the method (decision 2)
    wave: int = 0
    name: str = ""
    depends: str = ""  # the Depends on cell, information only (``depends``)
    label: str = ""  # the Order cell: the ticket's ``Order:`` label


def task(version: str) -> str:
    """Return the id the split's ops rows carry."""
    return f"split-{version}"


def document(cfg: Config, version: str) -> Path:
    """Return the split document of ``version``: next to the skeleton documents."""
    return cfg.skeleton.dir / cfg.split.document.format(version=version)


def digest(path: Path) -> str:
    """Return the SHA-256 of a file's content."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: skeleton.Row) -> str:
    """Return the key a split names a row by: its id, or ``<file>:<function>``."""
    return row.id or f"{row.file}:{row.name}"


def _under(file: str, prefixes: Sequence[str]) -> str:
    """Return the prefix (a file or a folder) ``file`` lies under ("": none)."""
    return next((p for p in prefixes if file == p or file.startswith(p.rstrip("/") + "/")), "")


def is_stub(node: _Def) -> bool:
    """Return True when the body (after its docstring) only raises ``NotImplementedError``."""
    body = node.body
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
        body = body[1:] if isinstance(first.value.value, str) else body
    if len(body) != 1 or not isinstance(body[0], ast.Raise) or body[0].exc is None:
        return False
    exc = body[0].exc
    exc = exc.func if isinstance(exc, ast.Call) else exc
    return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"


def unbuilt(rows: Sequence[skeleton.Row], read: Callable[[str], str | None]) -> set[str]:
    """Return the keys of the rows not built in the code ``read`` gives (a file's text, or None).

    A row is not built when its file or function is missing, its file does not parse, or its
    body only raises ``NotImplementedError`` (a stub).
    """
    found: set[str] = set()
    for file in dict.fromkeys(r.file for r in rows):
        mine = [r for r in rows if r.file == file]
        text = read(file)
        try:
            defs = skeleton._defs(ast.parse(text)) if text is not None else {}
        except SyntaxError:
            defs = {}
        found |= {key(r) for r in mine if r.name not in defs or is_stub(defs[r.name])}
    return found


def budget(doc: Path) -> dict[str, tuple[int, int]]:
    """Return the size budget table of a skeleton: file -> (lines on main, estimated lines)."""
    on_main, estimate = layout.SIZE.index("Lines on main"), layout.SIZE.index("Estimated lines")
    out: dict[str, tuple[int, int]] = {}
    for cells in skeleton.table(doc, layout.SIZE):
        if len(cells) > estimate and cells[on_main].isdigit() and cells[estimate].isdigit():
            out[cells[0]] = (int(cells[on_main]), int(cells[estimate]))
    return out


def _sizes(
    rows: Sequence[skeleton.Row], stubs: set[str], sizes: Mapping[str, tuple[int, int]]
) -> dict[str, int]:
    """Return each unbuilt row's estimated lines: the file's new lines / its unbuilt rows."""
    count = Counter(r.file for r in rows if key(r) in stubs)
    out: dict[str, int] = {}
    for r in rows:
        main, estimate = sizes.get(r.file, (0, 0))
        out[key(r)] = round(max(estimate - main, 0) / count[r.file]) if key(r) in stubs else 0
    return out


def dispatchers(rows: Sequence[skeleton.Row]) -> set[str]:
    """Return the dispatchers' targets: top rows no row uses, that call another top row.

    A dispatcher (a program's ``main``) is the real outer caller of the flows it calls: each of
    them takes it in with what it reaches, and it is no flow of its own.
    """
    tops = [r for r in rows if r.top]
    called = {u for r in tops for u in r.used_by}
    return {r.target for r in tops if not r.used_by and r.id and r.id in called}


def reach(rows: Sequence[skeleton.Row], start: Sequence[skeleton.Row], outer: set[str]) -> set[str]:
    """Return the keys of the rows the ``start`` rows reach, the start rows included.

    A row reaches the rows it calls (their Used by names it) and, when it is a top row, the rows
    that name it as their top caller. A dispatcher (``outer``) reaches only the latter: it calls
    every flow, so its calls are no part of any one flow.
    """
    step = _steps(rows, outer)
    seen: set[str] = set()
    todo = list(start)
    while todo:
        r = todo.pop()
        if key(r) in seen:
            continue
        seen.add(key(r))
        todo += step(r)
    return seen


def _steps(
    rows: Sequence[skeleton.Row], outer: set[str]
) -> Callable[[skeleton.Row], list[skeleton.Row]]:
    """Return the rows one row reaches in one step of the skeleton's call graph (``reach``)."""
    callees: dict[str, list[skeleton.Row]] = {}
    named: dict[str, list[skeleton.Row]] = {}
    for r in rows:
        for u in r.used_by:
            callees.setdefault(u, []).append(r)
        for t in r.callers:
            named.setdefault(t, []).append(r)

    def step(r: skeleton.Row) -> list[skeleton.Row]:
        return [
            *(named.get(r.target, []) if r.top else []),
            *(callees.get(r.id, []) if r.id and r.target not in outer else []),
        ]

    return step


def planned_calls(rows: Sequence[skeleton.Row]) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Return the skeleton's planned call edges: ``(file, name)`` -> the ``(file, name)`` it calls.

    The edges are the ones ``flows`` walks: a row's one ``reach`` step, and from a flow's top row
    to the dispatchers that call it.
    """
    outer = dispatchers(rows)
    step = _steps(rows, outer)
    out: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for r in rows:
        nxt = step(r)
        if r.top and r.target not in outer:
            nxt += [d for d in rows if d.id in r.used_by and d.target in outer]
        out.setdefault((r.file, r.name), []).extend((n.file, n.name) for n in nxt)
    return out


def flows(
    cfg: Config,
    version: str,
    rows: Sequence[skeleton.Row],
    read: Callable[[str], str | None],
    sizes: Mapping[str, tuple[int, int]] | None = None,
) -> list[Flow]:
    """Return every flow of the skeleton rows, in document order, with the functions it reaches.

    A flow is a top row that is no dispatcher. It reaches (``reach``) what its top caller calls,
    and what the dispatchers that call it reach (``dispatchers``). A shared layer
    (``[split] shared_layers``) or the data store's code (``[split] db_paths``) adds only the
    rows the flow reaches (owner 2026-11-26). ``read`` gives a file's text on main (None: no
    such file); ``sizes`` is the skeleton's size budget (``budget``).
    """
    versions = docfix.versions(cfg)
    stubs = unbuilt(rows, read)
    lines = _sizes(rows, stubs, sizes or {})
    outer = dispatchers(rows)
    sp = cfg.split
    funcs: dict[str, Function] = {}
    for r in rows:
        kind = SHARED if _under(r.file, sp.shared_layers) else FLOW
        kind = DB if kind == FLOW and _under(r.file, sp.db_paths) else kind
        mine = tuple(c for c in r.cards if versions.get(c) == version)
        funcs[key(r)] = Function(key(r), r, kind, key(r) in stubs, mine, lines[key(r)])
    out: list[Flow] = []
    for head in (r for r in rows if r.top and r.target not in outer):
        start = [head, *(r for r in rows if r.id in head.used_by and r.target in outer)]
        keys = reach(rows, start, outer)
        out.append(Flow(head.target, head, tuple(f for f in funcs.values() if f.key in keys)))
    return out


def open_functions(order: Sequence[Flow]) -> list[tuple[list[Function], dict[str, str]]]:
    """Return, per flow of ``order``, the unbuilt functions it builds and those an earlier one does.

    The second item maps a function's key to the top caller of the earlier flow that builds it.
    """
    claimed: dict[str, str] = {}
    out: list[tuple[list[Function], dict[str, str]]] = []
    for fl in order:
        stubs = [f for f in fl.functions if f.stub]
        mine = [f for f in stubs if f.key not in claimed]
        out.append((mine, {f.key: claimed[f.key] for f in stubs if f.key in claimed}))
        claimed.update(dict.fromkeys((f.key for f in mine), fl.top))
    return out


def _new(fl: Flow, claimed: set[str]) -> list[Function]:
    return [f for f in fl.functions if f.stub and f.key not in claimed]


def _lines(functions: Sequence[Function]) -> int:
    return sum(f.lines for f in functions)


def unmet(fl: Flow) -> set[str]:
    """Return the properties (``Label.property``) the flow needs another flow to write.

    A read is unmet when the flow's closure writes no property of its label: a flow that
    writes nodes of a label creates the nodes its own reads of that label find (an id or hash
    lookup before a write), so its end-to-end test runs on its own data.
    """
    own = fl.labels("writes")
    return {r for r in fl.props("reads") - fl.props("writes") if r.split(".")[0] not in own}


def data_needs(all_flows: Sequence[Flow]) -> dict[str, tuple[str, ...]]:
    """Return, per flow, the flows whose data its end-to-end test needs (the flow data DAG).

    Per property: a flow's unmet reads (``unmet``) are covered by a small set of other flows,
    taken by weighted greedy set cover: the fewest new lines (the flow's whole closure) per
    still-uncovered property it writes, then the most such properties, then the fewest unmet
    reads of its own; then a chosen flow whose properties the others also write is dropped
    (``_prune``). So a harness whose closure writes everything is not every reader's provider,
    and a flow that only updates a property a chosen flow also writes is never kept for it. A
    property no flow writes stays unmet.
    """
    own = {f.top: len(unmet(f)) for f in all_flows}
    writes = {f.top: f.props("writes") for f in all_flows}
    cost = {f.top: max(_lines(_new(f, set())), 1) for f in all_flows}
    out: dict[str, tuple[str, ...]] = {}
    for fl in all_flows:
        missing, found = unmet(fl), list[str]()
        while True:
            cands = [g for g in all_flows if g is not fl and writes[g.top] & missing]
            if not cands:
                break
            best = min(
                cands,
                key=lambda g: (
                    cost[g.top] / len(writes[g.top] & missing),
                    -len(writes[g.top] & missing),
                    own[g.top],
                ),
            )
            found.append(best.top)
            missing -= writes[best.top]
        out[fl.top] = _prune(found, unmet(fl), writes)
    return out


def _prune(
    found: Sequence[str], needed: set[str], writes: Mapping[str, set[str]]
) -> tuple[str, ...]:
    """Return the cover without a flow whose needed properties the other chosen flows write."""
    kept = list(found)
    for top in found:
        others = set().union(*(writes[g] for g in kept if g != top))
        if needed & writes[top] <= others:
            kept.remove(top)
    return tuple(kept)


def _touched(cfg: Config, fl: Flow) -> int:
    """Return how many walking-skeleton layers (``[split.layers]``) the flow runs through."""
    files = {f.row.file for f in fl.functions}
    return sum(any(_under(x, p) for x in files) for p in cfg.split.layers.values())


def contained(all_flows: Sequence[Flow]) -> dict[str, tuple[str, ...]]:
    """Return, per flow, the flows whose whole path it reuses: they are built and proven first.

    A flow's path is its closure minus the shared layers and the dispatchers. Flow A comes
    before flow B when A's path under its own top caller is inside B's path (B reuses all of
    A's work below A's command); equal paths keep the document order.
    """
    rows = list({f.key: f.row for fl in all_flows for f in fl.functions}.values())
    outer = dispatchers(rows)
    path = {
        fl.top: frozenset(
            f.key for f in fl.functions if f.kind != SHARED and f.row.target not in outer
        )
        for fl in all_flows
    }
    below = {fl.top: path[fl.top] - {key(fl.head)} for fl in all_flows}  # under its top caller
    index = {fl.top: n for n, fl in enumerate(all_flows)}
    return {
        b.top: tuple(
            a.top
            for a in all_flows
            if a is not b
            and below[a.top]
            and below[a.top] <= path[b.top]
            and (
                below[a.top] < below[b.top]
                or (below[a.top] == below[b.top] and index[a.top] < index[b.top])
            )
        )
        for b in all_flows
    }


def reuse_edges(
    needs: Mapping[str, Sequence[str]], reuses: Mapping[str, Sequence[str]]
) -> dict[str, tuple[str, ...]]:
    """Return the reused-path waits (``contained``) that keep the flow graph acyclic.

    The data edges come first and must be acyclic (``ValueError``); a reused-path edge that
    would close a cycle with them, or with the edges kept before it, is dropped: data wins.
    """
    edges = [(g, top) for top, gs in needs.items() for g in gs]
    if loop := cyclic(edges):
        msg = f"the flows' data needs have a cycle: {', '.join(sorted(loop))}"
        raise ValueError(msg)
    kept: dict[str, list[str]] = {top: [] for top in reuses}
    for top, gs in reuses.items():
        for g in gs:
            if not cyclic([*edges, (g, top)]):
                edges.append((g, top))
                kept[top].append(g)
    return {top: tuple(gs) for top, gs in kept.items()}


def walking_skeleton(
    cfg: Config, all_flows: Sequence[Flow], needs: Mapping[str, Sequence[str]]
) -> Flow:
    """Return the walking skeleton: needing no data, through the most layers, the thinnest."""
    free = [f for f in all_flows if not needs[f.top]] or list(all_flows)
    return min(free, key=lambda f: (-_touched(cfg, f), _lines(_new(f, set()))))


def _chain(fl: Flow) -> int:
    """Return the flow's longest call chain: estimated new lines from a caller down its callees."""
    by_id = {f.row.id: f for f in fl.functions if f.row.id}
    callees: dict[str, list[Function]] = {}
    for f in fl.functions:
        for u in f.row.used_by:
            if u in by_id:
                callees.setdefault(by_id[u].key, []).append(f)
    memo: dict[str, int] = {}

    def level(f: Function, seen: frozenset[str]) -> int:
        if f.key not in memo:
            down = [g for g in callees.get(f.key, []) if g.key not in seen]
            memo[f.key] = f.lines + max((level(g, seen | {f.key}) for g in down), default=0)
        return memo[f.key]

    return max((level(f, frozenset()) for f in fl.functions), default=0)


def flow_levels(all_flows: Sequence[Flow], needs: Mapping[str, Sequence[str]]) -> dict[str, int]:
    """Return each flow's bottom level in the flow graph (a flow -> the flows waiting for it).

    ``needs`` maps a flow to the flows it waits for (data and reused paths). The level is the
    flow's longest call chain (``_chain``) plus the highest level of the flows waiting for it:
    the length of the longest chain of work that starts with it.
    """
    chain = {f.top: _chain(f) for f in all_flows}
    users = {f.top: [g.top for g in all_flows if f.top in needs[g.top]] for f in all_flows}
    memo: dict[str, int] = {}

    def level(top: str, seen: frozenset[str]) -> int:
        if top not in memo:
            down = [u for u in users[top] if u not in seen]
            memo[top] = chain[top] + max((level(u, seen | {top}) for u in down), default=0)
        return memo[top]

    return {f.top: level(f.top, frozenset()) for f in all_flows}


def order_flows(
    cfg: Config,
    all_flows: Sequence[Flow],
    needs: Mapping[str, Sequence[str]],
    waits: Mapping[str, Sequence[str]],
    levels: Mapping[str, int],
) -> tuple[list[Flow], int]:
    """Return the flows in build order and how many of them form wave 1.

    Wave 1 is the walking skeleton (chosen by its data ``needs``) after the data-free flows
    whose whole path it reuses, smaller paths first. Then the next flow is a ready one (every
    flow it ``waits`` for, data or reused path, is ordered) with the highest bottom level
    (``flow_levels``); ties keep the document order. The flow graph is acyclic (``compute``).
    """
    if not all_flows:
        return [], 0
    walking = walking_skeleton(cfg, all_flows, needs)
    inner = [f for f in all_flows if f.top in waits[walking.top] and not needs[f.top]]
    order = [*sorted(inner, key=lambda f: len(waits[f.top])), walking]
    rest = [f for f in all_flows if f not in order]
    while rest:
        done = {f.top for f in order}
        ready = [f for f in rest if set(waits[f.top]) <= done]
        ready = ready or [min(rest, key=lambda f: len(set(waits[f.top]) - done))]
        nxt = max(ready, key=lambda f: levels[f.top])
        order.append(nxt)
        rest.remove(nxt)
    return order, len(inner) + 1


def flow_waves(
    order: Sequence[Flow],
    opens: Sequence[tuple[list[Function], dict[str, str]]],
    waits: Mapping[str, Sequence[str]],
    first: int,
) -> list[int]:
    """Return each flow's wave: its level in the graph of the closing tickets' queue waits.

    The first ``first`` flows (the walking skeleton and the paths it reuses) are wave 1; a flow
    is one wave after the latest flow its closing ticket waits for (``waits``: data and reused
    paths; the earlier flows that built part of its closure), and at least wave 2.
    """
    wave: dict[str, int] = {}
    for n, (fl, (_, earlier)) in enumerate(zip(order, opens, strict=True)):
        before = [wave[g] for g in (*waits[fl.top], *earlier.values()) if g in wave]
        wave[fl.top] = 1 if n < first else max([2, *(w + 1 for w in before)])
    return [wave[fl.top] for fl in order]


def _depths(fl: Flow) -> dict[str, int]:
    """Return each function's call depth in the flow: its longest caller chain from the top."""
    by_id = {f.row.id: f for f in fl.functions if f.row.id}
    memo: dict[str, int] = {}

    def depth(f: Function, seen: frozenset[str]) -> int:
        if f.key not in memo:
            up = [by_id[c] for c in f.row.used_by if c in by_id and by_id[c].key not in seen]
            memo[f.key] = 1 + max((depth(c, seen | {f.key}) for c in up), default=-1)
        return memo[f.key]

    return {f.key: depth(f, frozenset()) for f in fl.functions}


def cyclic(edges: Iterable[tuple[str, str]]) -> set[str]:
    """Return the nodes on or behind a cycle of the directed ``edges`` (none: acyclic)."""
    pairs = {(a, b) for a, b in edges if a != b}
    succ: dict[str, set[str]] = {n: set() for e in pairs for n in e}
    indeg = dict.fromkeys(succ, 0)
    for a, b in pairs:
        succ[a].add(b)
        indeg[b] += 1
    todo = [n for n, d in indeg.items() if not d]
    while todo:
        n = todo.pop()
        for m in succ.pop(n):
            indeg[m] -= 1
            if not indeg[m]:
                todo.append(m)
    return set(succ)


def _calls(functions: Sequence[Function]) -> list[tuple[str, str]]:
    """Return the (caller key, callee key) calls among ``functions`` (a callee's Used by)."""
    by_id = {f.row.id: f.key for f in functions if f.row.id}
    return [(by_id[u], f.key) for f in functions for u in f.row.used_by if u in by_id]


def cut(cfg: Config, fl: Flow, mine: Sequence[Function], ids: Callable[[int], str]) -> list[Ticket]:
    """Return a flow's tickets: one file each, callers first, within the size caps.

    Inside a file the functions go by call depth; a function joins the file's open ticket only
    while the caps allow it and the tickets' call graph stays acyclic (no function of another
    ticket sits between two of its functions on a call path). The top caller's file comes
    first; the tickets are then ordered callers first. ``ids`` gives the n-th ticket's id.
    """
    depth = _depths(fl)
    ordered = sorted(mine, key=lambda f: (f.row.file != fl.head.file, depth[f.key], f.row.line))
    calls = _calls(mine)
    sp = cfg.split
    group: dict[str, str] = {}  # function key -> its ticket's group name
    groups: list[list[Function]] = []
    for file in dict.fromkeys(f.row.file for f in ordered):
        current: list[Function] = []
        for f in (f for f in ordered if f.row.file == file):
            trial = {**group, f.key: f"#{len(groups) - 1}"}
            fits = (
                current
                and len(current) < sp.ticket_max_functions
                and _lines(current) + f.lines <= sp.ticket_max_lines
                and not cyclic((trial.get(a, a), trial.get(b, b)) for a, b in calls)
            )
            if not fits:
                current = []
                groups.append(current)
            group[f.key] = f"#{len(groups) - 1}"
            current.append(f)
    return [Ticket(ids(n), tuple(g)) for n, g in enumerate(callers_first(groups), 1)]


def callers_first(groups: Sequence[Sequence[Function]]) -> list[Sequence[Function]]:
    """Return the groups so that a group comes before every group whose functions it calls.

    Kahn's order on the groups' calls (a callee's Used by names its caller), ties kept in the
    given order (a cycle, which ``cut`` never makes, keeps the given order too).
    """
    group_of = {f.row.id: n for n, g in enumerate(groups) for f in g if f.row.id}
    callers = [
        {group_of[u] for f in g for u in f.row.used_by if group_of.get(u, n) != n}
        for n, g in enumerate(groups)
    ]
    out: list[int] = []
    while len(out) < len(groups):
        left = [n for n in range(len(groups)) if n not in out]
        ready = [n for n in left if callers[n] <= set(out)]
        out.append(ready[0] if ready else left[0])
    return [groups[n] for n in out]


def ticket_problems(planned: Sequence[Planned]) -> list[str]:
    """Return the cycles and order violations of the split's ticket call graph (none: valid).

    The ticket graph (calls and queue waits) must be acyclic, and inside a flow no ticket may
    come before a ticket that calls it (callers first).
    """
    edges = call_edges(planned)
    loop = cyclic([*edges, *queue_waits(planned)])
    found = [f"tickets on or behind a cycle: {', '.join(sorted(loop))}"] if loop else []
    seq = {t.id: (p.order, n) for p in planned for n, t in enumerate(p.tickets, 1)}
    found += [
        f"{b} comes before {a}, which calls it (callers first)"
        for a, b in edges
        if seq[a][0] == seq[b][0] and seq[b][1] < seq[a][1]
    ]
    return found


def queue_waits(planned: Sequence[Planned]) -> list[tuple[str, str]]:
    """Return the hard edges (before, after) of the ticket graph: the closing tickets' deps."""
    return [(d, t.id) for p in planned for t in p.tickets for d in t.deps]


def call_edges(planned: Sequence[Planned]) -> list[tuple[str, str]]:
    """Return the soft edges (caller, callee) of the ticket graph: they order, never block."""
    return [(a, b) for a, (down, _) in links(planned).items() for b in down]


def bottom_levels(weights: Mapping[str, int], edges: Iterable[tuple[str, str]]) -> dict[str, int]:
    """Return each node's bottom level: its weight plus the heaviest path after it (a DAG)."""
    succ: dict[str, set[str]] = {n: set() for n in weights}
    for a, b in edges:
        succ[a].add(b)
    memo: dict[str, int] = {}

    def level(n: str) -> int:
        if n not in memo:
            memo[n] = weights[n] + max((level(m) for m in succ[n]), default=0)
        return memo[n]

    return {n: level(n) for n in weights}


def critical_path(
    levels: Mapping[str, int], weights: Mapping[str, int], edges: Iterable[tuple[str, str]]
) -> tuple[str, ...]:
    """Return the chain of the highest bottom level: from its head, the heaviest successor on."""
    succ: dict[str, set[str]] = {n: set() for n in weights}
    for a, b in edges:
        succ[a].add(b)
    chain = [max(levels, key=levels.__getitem__)] if levels else []
    while chain and succ[chain[-1]]:
        chain.append(max(sorted(succ[chain[-1]]), key=levels.__getitem__))
    return tuple(chain)


def simulate(
    cfg: Config, planned: Sequence[Planned], priority: Mapping[str, int]
) -> tuple[dict[str, int], dict[str, int], dict[str, str]]:
    """Return each ticket's start, finish and squad: list scheduling (HLFET).

    Of the tickets whose queue waits are all scheduled, the one of the earliest wave with the
    highest ``priority`` (then the lowest id) goes next: a worker takes a next-wave
    ticket only when its wave has no ready one left (waves overlap). It starts when its waits
    have finished and a worker of its squad is free. The squad is the home squad (the role
    whose coding queue takes its file) while its load in the wave stays within ``balance`` x
    the fair share, else another squad: the one whose worker frees first, then the least
    loaded. A closing ticket takes no worker
    time (no size estimate).
    """
    sp = cfg.split
    tickets = {t.id: t for p in planned for t in p.tickets}
    total = Counter[int]()
    for t in tickets.values():
        total[t.wave] += t.lines
    load = Counter[tuple[int, str]]()
    free = {s: [0] * sp.workers for s in sp.squads}
    start: dict[str, int] = {}
    finish: dict[str, int] = {}
    squad: dict[str, str] = {}
    while len(finish) < len(tickets):
        ready = [i for i in tickets if i not in finish and set(tickets[i].deps) <= finish.keys()]
        tid = min(ready, key=lambda i: (tickets[i].wave, -priority[i], i))
        t = tickets[tid]
        at = max((finish[d] for d in t.deps), default=0)
        if t.closing:
            squad[tid] = t.squad or (squad[t.deps[0]] if t.deps else sp.squads[0])
            start[tid] = finish[tid] = at
            continue
        home = config.role_for_module(cfg, t.file)
        fair = sp.balance * total[t.wave] / len(sp.squads)
        if home in free and load[t.wave, home] + t.lines <= fair:
            s = home
        else:  # off the home squad: the other squad whose worker frees first, then least load
            s = min(
                (x for x in sp.squads if x != home or len(sp.squads) == 1),
                key=lambda x: (free[x][0], load[t.wave, x]),
            )
        start[tid] = max(at, heapq.heappop(free[s]))
        finish[tid] = start[tid] + t.lines
        heapq.heappush(free[s], finish[tid])
        load[t.wave, s] += t.lines
        squad[tid] = s
    return start, finish, squad


def _ids(pattern: str, version: str, flow: int) -> Callable[[int], str]:
    """Return the ticket ids of the ``flow``-th flow: n -> ``[split] ticket_id``."""
    return lambda n: pattern.format(version=version, flow=flow, ticket=n)


def _labelled(cfg: Config, version: str, planned: Sequence[Planned]) -> list[Planned]:
    """Return the flows with their closing tickets added."""
    ids = {p.flow.top: cfg.split.e2e_id.format(version=version, flow=p.order) for p in planned}
    return [
        dataclasses.replace(p, tickets=(*p.tickets, _closing(cfg, p, planned, ids)))
        for p in planned
    ]


def _cut_all(cfg: Config, version: str, all_flows: Sequence[Flow]) -> list[Planned]:
    """Return the flows in order, cut into tickets, with their waves (no squads yet).

    The flows are numbered in wave order (stable): a flow moved before another never shares an
    unbuilt function with it, so the claims of ``open_functions`` stay the same.
    """
    needs = data_needs(all_flows)
    after = reuse_edges(needs, contained(all_flows))
    waits = {f.top: tuple(dict.fromkeys((*needs[f.top], *after[f.top]))) for f in all_flows}
    levels = flow_levels(all_flows, waits)
    order, first = order_flows(cfg, all_flows, needs, waits, levels)
    opens = open_functions(order)
    waves = flow_waves(order, opens, waits, first)
    planned: list[Planned] = []
    for n, i in enumerate(sorted(range(len(order)), key=lambda i: (waves[i], i)), 1):
        fl, (mine, earlier) = order[i], opens[i]
        tickets = cut(cfg, fl, mine, _ids(cfg.split.ticket_id, version, n))
        planned.append(
            Planned(
                n,
                fl,
                waves[i],
                tuple(dataclasses.replace(t, wave=waves[i]) for t in tickets),
                earlier,
                tuple(needs[fl.top]),
                walking=i == first - 1,
                after=after[fl.top],
                level=levels[fl.top],
            )
        )
    return _labelled(cfg, version, planned)


def compute(cfg: Config, version: str, all_flows: Sequence[Flow]) -> tuple[list[Planned], Schedule]:
    """Return the split the method computes (no names, no reasons yet) and its schedule.

    One DAG of all tickets: weights are estimated lines; hard edges are the closing tickets'
    queue waits; call edges are soft (coded against the contract) but count for the priority.
    ``ValueError`` when the graph has a cycle or a flow's tickets are not callers first.
    """
    planned = _cut_all(cfg, version, all_flows)
    if problems := ticket_problems(planned):
        msg = "the split's ticket graph breaks the order: " + "; ".join(problems)[:2000]
        raise ValueError(msg)
    weights = {t.id: t.lines for p in planned for t in p.tickets}
    hard, edges = queue_waits(planned), [*queue_waits(planned), *call_edges(planned)]
    priority = bottom_levels(weights, edges)
    start, finish, squads = simulate(cfg, planned, priority)
    ranks = sorted(weights, key=lambda i: (start[i], -priority[i], i))
    label = {i: n for n, i in enumerate(ranks, 1)}  # the start order of the schedule
    fmt = cfg.split.order_label
    planned = [
        dataclasses.replace(
            p,
            tickets=tuple(
                dataclasses.replace(
                    t, squad=squads[t.id], label=fmt.format(wave=t.wave, rank=label[t.id])
                )
                for t in p.tickets
            ),
            green=finish[p.tickets[-1].id],
        )
        for p in planned
    ]
    blocking = bottom_levels(weights, hard)
    chain = critical_path(blocking, weights, hard)
    calls = critical_path(priority, weights, edges)
    slots = len(cfg.split.squads) * cfg.split.workers
    bound = max([*blocking.values(), -(-sum(weights.values()) // slots)])
    closes: dict[int, int] = {}
    for p in planned:
        closes[p.wave] = max(closes.get(p.wave, 0), p.green)
    run = Schedule(
        finish,
        max(finish.values(), default=0),
        chain,
        sum(weights[i] for i in chain),
        bound,
        closes,
        calls,
        sum(weights[i] for i in calls),
    )
    return planned, run


def _closing(cfg: Config, p: Planned, planned: Sequence[Planned], ids: Mapping[str, str]) -> Ticket:
    """Return a flow's closing ticket: its real end-to-end run, after what that run needs.

    Its queue deps are the flow's other tickets and the closing tickets of the earlier flows
    whose data it needs, whose whole path it reuses, or that built part of its closure. Its squad is
    the home squad of the top caller's file, else (empty here) the squad of its first dep.
    """
    before = {x.flow.top for x in planned if x.order < p.order}
    flows = [f for f in (*p.needs, *p.after, *p.earlier.values()) if f in before]
    deps = (*(t.id for t in p.tickets), *(ids[f] for f in dict.fromkeys(flows)))
    home = config.role_for_module(cfg, p.flow.head.file)
    head = next((f.cards for f in p.flow.functions if f.row is p.flow.head), ())
    return Ticket(
        ids[p.flow.top],
        (),
        deps,
        home if home in cfg.split.squads else "",
        p.wave,
        module=p.flow.head.file,
        card_ids=head,
    )


def _why(p: Planned) -> str:
    """Return the computed facts behind a flow's place in the order, for its Reason line."""
    if p.walking:
        return (
            "walking skeleton: needs no other flow's data, runs through the most layers, thinnest"
        )
    if not any(t.functions for t in p.tickets):
        return "acceptance only: everything it reaches is built on main or by an earlier flow"
    needs = f"needs the data of {', '.join(p.needs)}" if p.needs else "needs no other flow's data"
    needs += f"; reuses the whole path of {', '.join(p.after)}" if p.after else ""
    return (
        f"{needs}; highest bottom level ({p.level} lines of work start with it) among the flows "
        "whose data is in place; its wave is its level in the closing tickets' graph"
    )


def _prompt(
    cfg: Config, version: str, planned: Sequence[Planned], run: Schedule, problems: str
) -> str:
    """Return the Planner's prompt: the computed flows and tickets, to name and explain."""
    sp = cfg.split
    return engine.render(
        cfg,
        sp.prompt,
        version=version,
        method=(
            f"tickets of one file, at most {sp.ticket_max_lines} lines and "
            f"{sp.ticket_max_functions} functions; balance {sp.balance} x the fair share; "
            f"{len(sp.squads)} squads x {sp.workers} workers; "
            "waves = levels of the closing tickets' graph; "
            f"makespan {run.makespan}, lower bound {run.bound}"
        ),
        flows="\n".join(
            f"- {p.order}. {p.flow.top} | wave {p.wave} | {len(p.tickets)} tickets, {p.lines} "
            f"new lines | green at {p.green} | {_why(p)}"
            for p in planned
        ),
        tickets="\n".join(
            f"- {t.id} | flow {p.flow.top} | {t.file} | {_cell([f.label for f in t.functions])} "
            f"| {t.lines} lines | squad {t.squad}"
            for p in planned
            for t in p.tickets
        )
        or "none",
        problems=problems or "none (the first answer)",
    )


def _text(value: object) -> str:
    """Return a one-line table cell of the answer ("": not a usable one)."""
    ok = isinstance(value, str) and value.strip() and "|" not in value and "\n" not in value
    return value.strip() if ok and isinstance(value, str) else ""


def _named(items: object, field: str, text: str) -> dict[str, str] | None:
    """Return ``{item[field]: item[text]}`` of a JSON list, or None when it is not one."""
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        return None
    return {str(i.get(field)): _text(i.get(text)) for i in items}


def parse_answer(
    answer: str, planned: Sequence[Planned]
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Return the Planner's Reason per flow, name per ticket, and every rule the answer breaks.

    The answer is one JSON object ``{"flows": [{"top_caller", "reason"}], "tickets": [{"id",
    "name"}]}``. It names exactly the computed flows, in the computed order, and exactly the
    computed tickets: the Planner moves nothing. Each reason and name is one line without ``|``.
    """
    found = re.findall(r"\{.*\}", answer, re.DOTALL)
    try:
        data = json.loads(found[0]) if found else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return {}, {}, ["the answer is not one JSON object with flows and tickets"]
    reasons = _named(data.get("flows"), "top_caller", "reason")
    names = _named(data.get("tickets"), "id", "name")
    problems: list[str] = []
    tops = [p.flow.top for p in planned]
    ids = [t.id for p in planned for t in p.tickets]
    if reasons is None or [str(i.get("top_caller")) for i in data["flows"]] != tops:
        problems.append(
            f"flows must be the computed flows in the computed order: {', '.join(tops)}"
        )
    if names is None or sorted(names) != sorted(ids) or len(data["tickets"]) != len(ids):
        problems.append(
            f"tickets must be exactly the computed tickets, once each: {', '.join(ids)}"
        )
    problems += [
        f"flow {k}: the reason must be one line without '|'"
        for k, v in (reasons or {}).items()
        if not v
    ]
    problems += [
        f"ticket {k}: the name must be one line without '|'"
        for k, v in (names or {}).items()
        if not v
    ]
    return reasons or {}, names or {}, problems


def ask_split(
    cfg: Config,
    version: str,
    planned: Sequence[Planned],
    run: Schedule,
    ask: Callable[[str], str],
) -> list[Planned]:
    """Ask the Planner for the names and Reasons; one revision with the problems, then error."""
    problems: list[str] = []
    for _ in range(2):
        prompt = _prompt(cfg, version, planned, run, "\n".join(f"- {p}" for p in problems))
        reasons, names, problems = parse_answer(ask(prompt), planned)
        if not problems:
            return [
                dataclasses.replace(
                    p,
                    reason=reasons[p.flow.top],
                    tickets=tuple(dataclasses.replace(t, name=names[t.id]) for t in p.tickets),
                )
                for p in planned
            ]
    msg = "the Planner's split breaks the rules: " + "; ".join(problems)[:2000]
    raise ValueError(msg)


def _cell(items: Sequence[str]) -> str:
    return ", ".join(items) or "-"


def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _head(header: Sequence[str]) -> list[str]:
    return [_row(header), "|" + "---|" * len(header)]


def _order_table(planned: Sequence[Planned]) -> list[str]:
    out = ["## Order", "", *_head(ORDER_HEADER)]
    for p in planned:
        new = sum(len(t.functions) for t in p.tickets)
        cells = (
            p.order,
            p.flow.top,
            p.wave,
            new,
            p.lines,
            _cell(p.needs),
            p.green,
            p.reason or "-",
        )
        out.append(_row(cells))
    return out


def _ticket_table(planned: Sequence[Planned], critical: Collection[str] = ()) -> list[str]:
    """Return the Tickets table, sorted by the ``Order:`` label; ``*``: on the critical path."""
    out = ["## Tickets", "", *_head(HEADER)]
    calls = links(planned)
    rows = sorted(
        ((p, t) for p in planned for t in p.tickets),
        key=lambda pt: picking.order_key(f"{picking.ORDER}: {pt[1].label}"),
    )
    for p, t in rows:
        cols = [_cell([f.label for f in t.functions if f.kind == k]) for k in (FLOW, SHARED, DB)]
        ticket = f"{t.id}: {t.name}" if t.name else t.id
        order = f"{t.label} *" if t.id in critical else t.label  # *: on the critical path
        cells = (order, p.flow.top, t.squad, ticket, cols[0], _cell(t.cards), *cols[1:])
        out.append(_row((*cells, depends(p, t, calls), t.wave)))
    return out


def links(planned: Sequence[Planned]) -> dict[str, tuple[list[str], list[str]]]:
    """Return per ticket the tickets it calls and the tickets that call it.

    A ticket calls the ticket that builds a function one of its functions calls (the callee's
    Used by names the caller), in any flow; a function built on main has no ticket.
    """
    owner = {f.key: t.id for p in planned for t in p.tickets for f in t.functions}
    keys = {f.row.id: f.key for p in planned for f in p.flow.functions if f.row.id}
    out: dict[str, tuple[list[str], list[str]]] = {
        t.id: ([], []) for p in planned for t in p.tickets
    }
    for p in planned:
        for t in p.tickets:
            for f in t.functions:
                for caller in (owner.get(keys.get(u, "")) for u in f.row.used_by):
                    if caller and caller != t.id and t.id not in out[caller][0]:
                        out[caller][0].append(t.id)
                        out[t.id][1].append(caller)
    return out


def depends(p: Planned, t: Ticket, calls: Mapping[str, tuple[list[str], list[str]]]) -> str:
    """Return a ticket's Depends on cell.

    A closing ticket lists exactly its queue deps. A coding ticket waits for no ticket: it is
    coded against the frozen contract, a callee is a stub until built (owner 2026-11-26,
    decision 2). For information it shows ``calls: <tickets>`` (the tickets building what it
    calls), ``called by: <tickets>`` and ``data: <flows>`` (the flows whose data its flow's real
    end-to-end test needs).
    """
    if t.closing:
        return _cell(t.deps)
    down, up = calls.get(t.id, ([], []))
    parts = [
        f"{name}: {', '.join(items)}"
        for name, items in (("calls", down), ("called by", up), ("data", p.needs))
        if items
    ]
    return "; ".join(parts) or "-"


def _wave_table(cfg: Config, planned: Sequence[Planned], run: Schedule) -> list[str]:
    squads = cfg.split.squads
    out = [
        "## Waves x squads (tickets / lines)",
        "",
        *_head(("Wave", "Flows", *squads, "Closes at")),
    ]
    tickets = [t for p in planned for t in p.tickets]
    for w in dict.fromkeys(p.wave for p in planned):
        tops = [p.flow.top for p in planned if p.wave == w]
        load = [[t.lines for t in tickets if t.wave == w and t.squad == s] for s in squads]
        out.append(_row((w, _cell(tops), *(f"{len(x)} / {sum(x)}" for x in load), run.closes[w])))
    total = [[t.lines for t in tickets if t.squad == s] for s in squads]
    cells = (
        f"{len(planned)} flows, {len(tickets)} tickets",
        *(f"{len(x)} / {sum(x)}" for x in total),
    )
    out.append(_row(("Total", *cells, f"makespan {run.makespan}")))
    return out


def render(cfg: Config, version: str, planned: Sequence[Planned], run: Schedule, sk: Path) -> str:
    """Return the split document's text: the order, the tickets, the waves, the earlier table."""
    sp = cfg.split
    out = [
        f"# Split: {version}",
        "",
        f"Skeleton: {sk.name} sha256 {digest(sk)}",
        "",
        f"Written by `split --version {version}`: the tool computes the order, waves, tickets "
        "and squads; the Planner names each ticket and writes each Reason. Approve it with "
        f'`split-approve --version {version} --words "<the owner\'s words, date>"`; '
        f"`plan --version {version} --top-caller <flow>` queues a flow's tickets, each to its "
        "squad, only while this content is the approved one.",
        "",
        "Method: one DAG of all tickets; weights are estimated new lines (the size budget "
        "table, a proxy of agent time); hard edges are the closing tickets' queue waits, call "
        "edges are soft. The walking skeleton first, then the ready flow (its data in place) "
        "with the highest bottom level (critical path first); a flow's wave is its level in the "
        "closing tickets' graph. Tickets of one file, at most "
        f"{sp.ticket_max_lines} estimated lines and {sp.ticket_max_functions} functions, callers "
        "first, the ticket graph acyclic. List scheduling (HLFET: earliest wave, then highest "
        "bottom level first) "
        f"on {len(sp.squads)} squads x {sp.workers} workers honours the hard edges; a ticket "
        f"leaves its home squad above {sp.balance} x the wave's fair share, for the squad whose "
        "worker frees first. No ticket waits for another: its tests may "
        "fake a stub callee (calls = coded against the contract; only E2E rows are queue "
        "waits). Each flow ends with its closing ticket (its real end-to-end test, "
        "no fakes), queued after the flow's other tickets, the closing tickets of the flows it "
        "needs data from, and the closing tickets of the earlier flows that built part of its "
        "closure (coordinator 2026-11-26, accepted); a wave closes when its flows' closing "
        f"tickets pass. Every ticket carries `Order: {sp.order_label}` (wave, rank in the "
        "schedule's start order): the spec and coding runners start the ready ticket with the "
        "lowest one first. "
        "Shared "
        f"layers: {_cell(sp.shared_layers)}; DB code: {_cell(sp.db_paths)} (only what a flow "
        "reaches).",
        "",
        f"Critical path (hard edges: queue waits; marked * in the Tickets table): "
        f"{run.critical_lines} lines: {' -> '.join(run.critical) or '-'}. Lower bound: "
        f"{run.bound} (max of the critical path and total lines / "
        f"{len(sp.squads) * sp.workers} workers). Makespan of the schedule: {run.makespan}. "
        "The Order label is the schedule's start order: the runners start the ready ticket "
        "with the lowest one, so they follow the schedule. Note: longest call chain (not "
        f"blocking, coded against the contract): {run.calls_lines} lines: "
        f"{' -> '.join(run.calls) or '-'}.",
        "",
        *_order_table(planned),
        "",
        *_ticket_table(planned, run.critical),
        "",
        *_wave_table(cfg, planned, run),
        "",
        "## Functions a flow reaches that an earlier flow builds",
        "",
        *_head(EARLIER_HEADER),
    ]
    labels = {f.key: f.label for p in planned for f in p.flow.functions}
    for p in planned:
        for src in dict.fromkeys(p.earlier.values()):
            keys = [labels[k] for k, v in p.earlier.items() if v == src]
            out.append(_row((p.flow.top, _cell(keys), src)))
    return "\n".join([*out, ""])


def _keep(cfg: Config, version: str, path: Path, name: str, *, move: bool) -> Path:
    """Copy (or move) ``path`` into a new ``<history>/<version>/<name><UTC time>/`` folder."""
    when = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest = cfg.state_dir / cfg.split.history / version / f"{name}{when}"
    while dest.exists():  # an existing folder is never written into
        dest = dest.with_name(dest.name + "+")
    dest.mkdir(parents=True)
    (shutil.move if move else shutil.copy2)(path, dest / path.name)
    return dest


def write(cfg: Config, version: str, ask: Callable[[str], str] | None = None) -> Path:
    """Cut the approved skeleton of ``version`` into the split document; return its path.

    Refused (``ValueError``) when the skeleton is not approved in its current content or the
    Planner's answer breaks a rule after one revision. An existing split document is moved to
    the split history first, never overwritten.
    """
    sk = cfg.skeleton.doc(skeletonstage.KIND, version)
    if not skeletonstage.approved(cfg, version):
        msg = f"the skeleton {sk} is not approved in its current content (skeleton-approve)"
        raise ValueError(msg)
    rows, bad = skeleton.read(sk)
    if bad:
        msg = f"the skeleton {sk} has rows without its columns: " + "; ".join(bad)
        raise ValueError(msg)
    source = skeletonstage.source(cfg.repo, cfg.main_branch)
    planned, run = compute(cfg, version, flows(cfg, version, rows, source, budget(sk)))
    planned = ask_split(cfg, version, planned, run, ask or (lambda p: planner._ask(cfg, p)))
    path = document(cfg, version)
    if path.is_file():
        _keep(cfg, version, path, "", move=True)
    path.write_text(render(cfg, version, planned, run, sk), encoding="utf-8")
    sha = digest(path)
    tickets = sum(len(p.tickets) for p in planned)
    state.ops_log(
        cfg,
        task(version),
        "split_written",
        f"{tickets} tickets in {len(planned)} flows, makespan {run.makespan}: {path}",
        sha256=sha,
        document=str(path),
    )
    agent_inbox.notify(
        cfg,
        "vp-rnd",
        f"split of {version} for the owner's approval: {path} (content hash {sha}); "
        f'approve: split-approve --version {version} --words "<owner words, date>"',
        "planner",
    )
    return path


def _items(cell: str) -> tuple[str, ...]:
    return tuple(i.strip() for i in cell.split(",") if i.strip() not in _NONE)


def _line(path: Path, cells: Sequence[str]) -> Line:
    """Return one row of the ticket table; ``ValueError`` when it does not have its columns."""
    label = picking.order_key(f"{picking.ORDER}: {cells[0]}") if cells else ()
    if len(cells) != len(HEADER) or not label or not cells[-1].isdigit():
        msg = f"{path}: a row of the split table is not | {' | '.join(HEADER)} |: {list(cells)}"
        raise ValueError(msg)
    order_label, flow, squad, ticket, funcs, cards, shared, db, depends_on, wave = cells
    order_label = order_label.replace("*", "").strip()  # *: on the critical path
    keys = tuple(i.split()[0] for c in (funcs, shared, db) for i in _items(c))
    tid, _, name = ticket.partition(":")
    tid = "" if tid.strip() in _NONE else tid.strip()
    squad = "" if squad in _NONE else squad
    info = "" if depends_on in _NONE else depends_on
    deps = _items(depends_on) if tid and not keys else ()  # a closing ticket's queue deps
    return Line(
        0, flow, squad, tid, keys, _items(cards), deps, int(wave), name.strip(), info, order_label
    )


def read(path: Path) -> tuple[str, str, list[Line]]:
    """Return the skeleton's file name and hash the split was cut from, and its ticket rows.

    The ticket table is sorted by the Order labels (the schedule's start order); a flow's place
    in the order (``Line.order``) comes from the Order table.
    """
    text = path.read_text(encoding="utf-8")
    head = _SKELETON.search(text)
    if head is None:
        msg = f"{path} has no 'Skeleton: <file> sha256 <hash>' line"
        raise ValueError(msg)
    lines = [_line(path, cells) for cells in skeleton.table(path, HEADER)]
    rank = {c[1]: int(c[0]) for c in skeleton.table(path, ORDER_HEADER) if c[0].isdigit()}
    if missing := sorted({x.flow for x in lines} - rank.keys()):
        msg = f"{path}: flows of the ticket table missing in the Order table: {', '.join(missing)}"
        raise ValueError(msg)
    return head[1], head[2], [dataclasses.replace(x, order=rank[x.flow]) for x in lines]


def approved(cfg: Config, version: str) -> bool:
    """Return True when the owner approved the split document's current content."""
    path = document(cfg, version)
    rows = state.ops_rows(cfg, task(version), "split_approved")
    return path.is_file() and any(r["details"].get("sha256") == digest(path) for r in rows)


def coverage_problems(cfg: Config, version: str, lines: Sequence[Line] | None = None) -> list[str]:
    """Return the Version lines no ticket of the split serves (B-orchestrator-065).

    The lines a split must serve are the known Version lines not marked done. A split that names
    none of them belongs to another Version: it is not checked.
    """
    lines = read(document(cfg, version))[2] if lines is None else lines
    known = enqueue.cards(cfg)
    served = {c for x in lines for c in x.cards}
    if not served & known.keys():
        return []
    return [
        f"Version line {cid} has no ticket in the split"
        for cid, card in known.items()
        if not card.done and cid not in served
    ]


def ticket_row(cfg: Config, task_id: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Return ``(card ids, function names)`` of the ticket's approved split row, or None."""
    for sk, lines in _approved_splits(cfg):
        line = next((x for x in lines if x.ticket == task_id), None)
        if line is not None:
            by_key = {key(r): r for r in skeleton.read(sk)[0]}
            return line.cards, tuple(by_key[k].name for k in line.functions if k in by_key)
    return None


def approve(cfg: Config, version: str, words: str) -> str:
    """Record the owner's approval with a snapshot and its SHA-256; return the content hash."""
    if not _DATE.search(words):
        msg = "words must quote the owner and give the date (YYYY-MM-DD)"
        raise ValueError(msg)
    path = document(cfg, version)
    if not path.is_file():
        msg = f"no split document {path}: run split --version {version} first"
        raise ValueError(msg)
    name, sha_skeleton, lines = read(path)
    sk = cfg.skeleton.doc(skeletonstage.KIND, version)
    if not sk.is_file() or digest(sk) != sha_skeleton:
        msg = f"the skeleton {sk.name} changed since the split was written: run split again"
        raise ValueError(msg)
    if found := coverage_problems(cfg, version, lines):
        msg = f"the split {path.name} is refused:\n" + "\n".join(found)
        raise ValueError(msg)
    sha = digest(path)
    dest = _keep(cfg, version, path, "approved-", move=False)
    (dest / f"{path.name}.sha256").write_text(f"{sha}  {path.name}\n", encoding="utf-8")
    state.ops_log(
        cfg, task(version), "split_approved", words, sha256=sha, snapshot=str(dest), skeleton=name
    )
    return sha


def _approved(cfg: Config, version: str, doc: Path) -> list[Line]:
    """Return the approved split's ticket rows; ``ValueError`` when it may not be used."""
    path = document(cfg, version)
    if not approved(cfg, version):
        msg = (
            f"the split {path} is not approved in its current content: run split --version "
            f"{version}, then split-approve"
        )
        raise ValueError(msg)
    _, sha_skeleton, lines = read(path)
    if digest(doc) != sha_skeleton:
        msg = f"the skeleton {doc.name} changed since the split was written: run split again"
        raise ValueError(msg)
    return lines


@dataclass(frozen=True)
class Part:
    """A queued ticket's part of its approved split: what the reachability gate and Verifier read.

    ``functions``: ``<file> <name>`` of the functions it builds (a closing ticket: its flow's);
    ``others``: each of its cards -> the other coding tickets of the split that serve it too;
    ``calls``: the skeleton's planned call edges (``planned_calls``), none for a closing ticket:
    its real end-to-end run on real code checks real reachability.
    """

    functions: tuple[str, ...]
    others: Mapping[str, tuple[str, ...]]
    calls: Mapping[tuple[str, str], Sequence[tuple[str, str]]]


def _approved_splits(cfg: Config) -> list[tuple[Path, list[Line]]]:
    """Return ``(skeleton document, ticket rows)`` of every version whose split is usable."""
    out = []
    try:
        names = sorted(set(docfix.versions(cfg).values()))
    except OSError:
        return []
    for version in names:
        sk = cfg.skeleton.doc(skeletonstage.KIND, version)
        if not document(cfg, version).is_file() or not sk.is_file():
            continue
        try:
            out.append((sk, _approved(cfg, version, sk)))
        except (ValueError, OSError):
            continue  # not approved, or its skeleton changed: plan refuses it too
    return out


def part(cfg: Config, task_id: str) -> Part | None:
    """Return the ticket's part of its approved split, or None for a ticket of no split."""
    for sk, lines in _approved_splits(cfg):
        line = next((x for x in lines if x.ticket == task_id), None)
        if line is None:
            continue
        rows, _ = skeleton.read(sk)
        by_key = {key(r): r for r in rows}
        mine = [line] if line.functions else [x for x in lines if x.flow == line.flow]
        own = {x.ticket for x in mine}
        return Part(
            tuple(
                f"{by_key[k].file} {by_key[k].name}"
                for x in mine
                for k in x.functions
                if k in by_key
            ),
            {
                c: tuple(
                    x.ticket for x in lines if x.functions and c in x.cards and x.ticket not in own
                )
                for c in line.cards
            },
            planned_calls(rows) if line.functions else {},
        )
    return None


def built(cfg: Config, task_id: str) -> tuple[str, ...]:
    """Return the skeleton rows ``task_id``'s own split line builds, as ``"<file> <name>"``."""
    for sk, lines in _approved_splits(cfg):
        line = next((x for x in lines if x.ticket == task_id), None)
        if line is None:
            continue
        by_key = {key(r): r for r in skeleton.read(sk)[0]}
        return tuple(f"{by_key[k].file} {by_key[k].name}" for k in line.functions if k in by_key)
    return ()


_DEFINED = re.compile(r"\b(?:def\s+([A-Za-z]\w*)\s*\(|class\s+([A-Za-z]\w*))")


def off_skeleton(
    cfg: Config, task_id: str, interface: str, own_paths: Sequence[str] = ()
) -> list[str]:
    """Return the names and modules an interface uses that no skeleton row and no file on main has.

    B-orchestrator-049: baseline-01-04, -17-03 and -25-08 asked for names no ticket builds, and
    the coder could only dispute. A ticket of no split: none.
    """
    for sk, lines in _approved_splits(cfg):
        if not any(x.ticket == task_id for x in lines):
            continue
        rows, _ = skeleton.read(sk)
        names = {n for r in rows for n in r.name.split(".")}
        files = {r.file for r in rows}
        out = []
        for found in _DEFINED.finditer(interface):
            name = found.group(1) or found.group(2)
            if name not in names and not enqueue._on_main(cfg, name, path=False):
                out.append(
                    f"interface names {name}, which neither the approved skeleton nor main has: "
                    "use the skeleton's own names, or depend on the ticket that builds it"
                )
        mine = next(x for x in lines if x.ticket == task_id)
        by_key = {key(r): r for r in rows}
        own = {by_key[k].file for k in mine.functions if k in by_key} | set(own_paths)
        out += _unknown_modules(cfg, interface, files, own)
        return out
    return []


def stub_claims(cfg: Config, task_id: str, tests: Mapping[str, str]) -> list[str]:
    """Return the hidden tests that assert another ticket's skeleton row is still a stub.

    B-orchestrator-049 (baseline-01-03): a test that a function another ticket builds still
    raises NotImplementedError fails as soon as that ticket merges, whatever the coder does.
    """
    for sk, lines in _approved_splits(cfg):
        if not any(x.ticket == task_id for x in lines):
            continue
        rows, _ = skeleton.read(sk)
        by_key = {key(r): r for r in rows}
        theirs = {
            by_key[k].name.rsplit(".", 1)[-1]
            for x in lines
            if x.ticket != task_id
            for k in x.functions
            if k in by_key
        }
        out = []
        for rel, text in tests.items():
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue  # the lint step reports it
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                if "NotImplementedError" not in (ast.get_source_segment(text, node) or ""):
                    continue
                used = {
                    n.id
                    if isinstance(n, ast.Name)
                    else n.attr
                    if isinstance(n, ast.Attribute)
                    else str(n.value)
                    for n in ast.walk(node)
                    if isinstance(n, ast.Name | ast.Attribute)
                    or (isinstance(n, ast.Constant) and isinstance(n.value, str))
                }
                out += [
                    f"{rel}::{node.name} asserts that {name}, which another ticket builds, is "
                    "still a stub: test only what this ticket builds"
                    for name in sorted(used & theirs)
                ]
        return out
    return []


def _unknown_modules(
    cfg: Config, text: str, files: set[str], own: Collection[str] = ()
) -> list[str]:
    """Return a problem per dotted module of the package that is no file on main or in ``files``."""
    roots = [PurePosixPath(r.rstrip("/")).parent for r in cfg.module_roots]
    if not roots:
        return []
    package = roots[0]  # e.g. src/<package>: the folder that holds the module roots
    out = []
    for dotted in sorted(set(re.findall(rf"\b{re.escape(package.name)}(?:\.\w+)+", text))):
        parts = dotted.split(".")[1:]
        known = False
        for n in range(len(parts), 0, -1):
            base = package.joinpath(*parts[:n])
            candidates = (f"{base}.py", f"{base}/__init__.py")
            if any(c in files or enqueue._on_main(cfg, c, path=True) for c in candidates):
                known = True
                break
        if not known:
            out.append(
                f"interface names module {dotted}, which neither the approved skeleton nor main "
                "has: use the skeleton's files, or depend on the ticket that creates it"
            )
        elif n < len(parts) and parts[n].startswith("_") and own and f"{base}.py" not in own:
            out.append(  # baseline-01-04: memory._embed_whole in another ticket's file
                f"interface puts the private helper {dotted} in {base}.py, a file of another "
                "ticket: keep helpers in this ticket's own files"
            )
    return out


def card_tickets(cfg: Config) -> dict[str, set[str]]:
    """Return each card of the approved splits -> every ticket that lists it (closing ones too).

    A card is done only when all of them merged with it met (``docfix.cards_done``).
    """
    out: dict[str, set[str]] = {}
    for _, lines in _approved_splits(cfg):
        for x in lines:
            for c in x.cards if x.ticket else ():
                out.setdefault(c, set()).add(x.ticket)
    return out


def _queued(cfg: Config) -> set[str]:
    """Return the ids of the tickets queued or run already."""
    return {t.id for t in enqueue.read_tickets(cfg.stages[0].queue)} | state.State(cfg).task_ids()


def _in_order(cfg: Config, version: str, top: str, lines: Sequence[Line]) -> list[Line]:
    """Return the rows of flow ``top``; ``ValueError`` unless every earlier flow is queued.

    The flows are queued in the split's order: earlier waves first, and in a wave by order.
    """
    mine = [x for x in lines if x.flow == top]
    if not mine:
        msg = f"{top} is no flow of the approved split {document(cfg, version)}"
        raise ValueError(msg)
    queued = _queued(cfg)
    late = [
        x.flow for x in lines if x.order < mine[0].order and x.ticket and x.ticket not in queued
    ]
    if late:
        msg = (
            f"{top} is flow {mine[0].order} of the approved split: queue the earlier flows "
            f"first ({', '.join(dict.fromkeys(late))}); plan --version {version} --all queues "
            "every flow in order"
        )
        raise ValueError(msg)
    return mine


def plan_flow(
    cfg: Config, version: str, top: str, doc: Path, *, prefix: str = "", out: str = ""
) -> list[str]:
    """Queue the tickets of flow ``top`` as the approved split has them; return the summary.

    The skeleton's checks come first (``planner.flow_rows``). Refused (``ValueError``, nothing
    queued) when the split is not approved in its current content, the skeleton ``doc`` changed
    since the split was cut, ``top`` is no flow of the split, an earlier flow of the split's
    order is not queued yet, a ticket depends on a ticket that is not queued, or the ready gate
    refuses any ticket of the flow (all are gated before one is queued; tickets queued already
    are skipped, so a partly queued flow is completed). Each ticket
    carries its own squad from the split (``Squad: <role>``), which routes it to that role's
    coding queue; the tickets go in the split's order, callers first, the closing ticket last.
    """
    planner.flow_rows(cfg, version, doc, top)
    path = document(cfg, version)
    mine = _in_order(cfg, version, top, _approved(cfg, version, doc))
    tickets = [x for x in mine if x.ticket]
    squad = tickets[0].squad if tickets else ""
    brief = planner.flow_brief(cfg, version, doc, top, prefix=prefix, out=out, squad=squad)
    name = f"{prefix or task(version)}-{top.replace(':', '-')}.txt"
    (cfg.state_dir / "plans").mkdir(parents=True, exist_ok=True)
    (cfg.state_dir / "plans" / name).write_text(brief, encoding="utf-8")
    head = [f"# Flow plan: {top} {version}, wave {mine[0].wave} (approved split {path.name})", ""]
    if not tickets:
        return [*head, f"{top}: nothing to build (built on main or by an earlier flow)"]
    own = {x.ticket for x in tickets}
    queued = _queued(cfg)
    waiting = sorted({d for x in tickets for d in x.deps if d not in own and d not in queued})
    if waiting:
        msg = f"{top} needs tickets of an earlier flow that are not queued: {', '.join(waiting)}"
        raise ValueError(msg)
    todo = [x for x in tickets if x.ticket not in queued]  # a partly queued flow is completed
    args = _enqueue_args(cfg, top, doc, path, todo)
    # the ready gate sees every ticket first: one refusal queues nothing of the flow
    refused = {t: enqueue.enqueue(cfg, **a, dry=True)[1] for t, a in args.items()}
    if bad := {t: r for t, r in refused.items() if r}:
        msg = f"{top}: nothing queued, the ready gate refuses " + "; ".join(
            f"{t} ({'; '.join(r)})" for t, r in bad.items()
        )
        raise ValueError(msg)
    for x in tickets:
        if x.ticket not in args:
            head.append(f"- {x.ticket} {x.squad} queued already")
            continue
        _, late = enqueue.enqueue(cfg, **args[x.ticket])
        if late:
            msg = f"{top}: the ready gate refused {x.ticket} while queuing: {'; '.join(late)}"
            raise ValueError(msg)
        head.append(
            f"- {x.ticket} {x.squad} {args[x.ticket]['module']} functions {_cell(x.functions)}"
            + (f" after {', '.join(x.deps)}" if x.deps else "")
        )
    state.ops_log(cfg, task(version), "split_planned", f"{len(todo)} tickets of {top}")
    agent_inbox.notify(cfg, "vp-rnd", "flow plan from the approved split:\n" + "\n".join(head))
    return head


def _enqueue_args(
    cfg: Config, top: str, doc: Path, path: Path, tickets: Sequence[Line]
) -> dict[str, dict[str, Any]]:
    """Return the ``enqueue`` arguments of each ticket of flow ``top``, by ticket id."""
    rows = {key(r): r for r in skeleton.read(doc)[0]}
    files = {r.target: r.file for r in rows.values() if r.top}
    args: dict[str, dict[str, Any]] = {}
    for x in tickets:
        files_of = [rows[k].file for k in x.functions] or [files[top]]
        args[x.ticket] = {
            "task_id": x.ticket,
            "module": Counter(files_of).most_common(1)[0][0],
            "card_list": x.cards,
            "deps": x.deps,
            "sources": [str(path)],
            "text": _ticket_text(cfg, x, rows, top),
        }
    return args


def check_all(cfg: Config, version: str, doc: Path) -> list[str]:
    """Return every ready-gate refusal of the approved split's tickets not queued yet; queue none.

    One line per refused ticket (``<ticket> (<flow>): <reasons>``), so all of them are fixed
    before ``plan --all`` queues the first flow.
    """
    path = document(cfg, version)
    lines = sorted(_approved(cfg, version, doc), key=lambda x: x.order)
    queued = _queued(cfg)
    out: list[str] = []
    for top in dict.fromkeys(x.flow for x in lines):
        todo = [x for x in lines if x.flow == top and x.ticket and x.ticket not in queued]
        for t, a in _enqueue_args(cfg, top, doc, path, todo).items():
            if reasons := enqueue.enqueue(cfg, **a, dry=True)[1]:
                out.append(f"{t} ({top}): {'; '.join(reasons)}")
    return out


def plan_all(cfg: Config, version: str, doc: Path, *, prefix: str = "", out: str = "") -> list[str]:
    """Queue every flow of the approved split not queued yet, in the split's order.

    Each flow goes through ``plan_flow``; the first refusal stops the run (``ValueError``),
    with the flows before it queued.
    """
    lines = sorted(_approved(cfg, version, doc), key=lambda x: x.order)
    out_lines: list[str] = []
    for top in dict.fromkeys(x.flow for x in lines):
        queued = _queued(cfg)
        if all(x.ticket in queued for x in lines if x.flow == top and x.ticket):
            continue
        out_lines += [*plan_flow(cfg, version, top, doc, prefix=prefix, out=out), ""]
    return out_lines or [f"every flow of the approved split of {version} is queued already"]


def _ticket_text(cfg: Config, line: Line, rows: Mapping[str, skeleton.Row], top: str) -> str:
    """Return a split ticket's text; ``ValueError``: unknown names.

    A coding ticket uses ``[split] ticket_prompt``; a closing ticket (no functions) uses
    ``[split] e2e_prompt``, with its queue deps. Both carry the ticket's ``Order:`` label from
    the split's Order cell, which the runners pick by.
    """
    missing = [k for k in line.functions if k not in rows]
    if missing:
        msg = f"{line.ticket}: functions not in the skeleton: {', '.join(missing)}"
        raise ValueError(msg)
    sp = cfg.split
    text = engine.render(
        cfg,
        sp.ticket_prompt if line.functions else sp.e2e_prompt,
        title=line.name or line.ticket,
        # file and function only: a skeleton row id (T1, A3) reads as a card id (B-019)
        functions=", ".join(f"{rows[k].file} {rows[k].name}" for k in line.functions),
        cards=enqueue.card_lines(cfg, line.cards) or "none",
        after=_cell(line.deps),
        order=line.label,
        squad=line.squad,
        top_caller=top,
    )
    return " ".join(text.split())
