"""The Planner's split step, by the owner-approved Flow-Closure Waves method (2026-11-26).

Spec: research approved-split-method-20261126T112730Z (section 4) and the owner's decisions:
(1) a flow takes only the shared-layer and DB functions it reaches; (2) a ticket's tests may fake
a callee that is still a stub, a flow's real e2e test closes its wave (no queue deps); (3)
cross-squad calls are accepted for balance. Code decides order, closures, tickets, squads and
waves; the Planner only names tickets and writes one Reason per flow.

Pure: small synthetic skeletons in temporary folders, fake Planner answers, no git, no network.
"""

from __future__ import annotations

import ast
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tools.orchestrator import (
    cli,
    config,
    docfix,
    enqueue,
    planner,
    schedule,
    skeleton,
    skeletonstage,
    split,
    stages,
    state,
)

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v1"
SQUADS = ("dev1", "dev2", "dev3", "dev4")
CLI_FILE = "src/memini/cli.py"
LLM = "src/memini/infra/llm/"
DB = "src/memini/infra/graph/"
LAYERS = {"entry": (CLI_FILE,), "llm": (LLM,), "db": (DB,), "core": ("src/memini/core/",)}
MAIN = "memini.cli:main"  # the dispatcher: the real outer caller of every flow
ASK = "memini.core.query.api:ask"  # reads the units ADD writes
ADD = "memini.core.units.api:add"  # writes the units; needs no data

# Id, file, function, card, top caller, used by, reads, writes
ROWS = (
    ("X01", CLI_FILE, "main", "A01", MAIN, "-", "-", "-"),
    ("A1", "src/memini/core/query/api.py", "ask", "A01", ASK, "X01", "Unit.text", "-"),
    ("A2", f"{LLM}base.py", "complete", "A02", ASK, "A1", "-", "-"),
    ("A3", f"{DB}store.py", "get", "A01", ASK, "A1", "Unit.text", "-"),
    ("B1", "src/memini/core/units/api.py", "add", "A03", ADD, "X01", "-", "Unit.text"),
    ("B2", f"{DB}store.py", "put", "A03", ADD, "B1", "-", "Unit.text"),
    ("B3", f"{LLM}base.py", "embed", "A02", ADD, "B1", "-", "-"),
)
SIZES = (  # file, lines on main, estimated lines
    (CLI_FILE, 0, 20),
    ("src/memini/core/query/api.py", 0, 40),
    (f"{LLM}base.py", 0, 120),
    (f"{DB}store.py", 0, 100),
    ("src/memini/core/units/api.py", 0, 30),
)
SKELETON_TEXT = "\n".join(
    [
        "# Skeleton",
        "",
        "| " + " | ".join(skeleton.HEADER_RW) + " |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *(
            f"| {i} | {f} | {n} | `def {n}() -> None:` | {c} | {t} | {u} | {r} | {w} | n |"
            for i, f, n, c, t, u, r, w in ROWS
        ),
        "",
        "## Size budget",
        "",
        "| File | Why it exists | Rows | Lines on main | Estimated lines |",
        "|---|---|---|---|---|",
        *(f"| {f} | x | 1 | {m} | {e} |" for f, m, e in SIZES),
        "",
    ]
)
CARDS = "# versions\n\n## v1\n\n| A01 | one |\n| A02 | two |\n| A03 | three |\n"


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    base = config.load_config(ROOT, env={})
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "VERSIONS.md").write_text(CARDS, encoding="utf-8")
    stage0 = dataclasses.replace(base.stages[0], queue=tmp_path / "queue-spec.txt")
    return dataclasses.replace(
        base,
        state_dir=tmp_path / "state",
        version_file=tmp_path / "docs" / "VERSIONS.md",
        skeleton=dataclasses.replace(base.skeleton, dir=tmp_path / "docs"),
        stages=(stage0, *base.stages[1:]),
        # the owner's debug limits (one wave, one squad) are not what these tests test
        pause=dataclasses.replace(base.pause, max_wave=0, only_squad=""),
        split=dataclasses.replace(
            base.split,
            shared_layers=(LLM,),
            db_paths=(DB,),
            ticket_max_lines=150,
            ticket_max_functions=4,
            balance=1.15,
            squads=SQUADS,
            workers=2,
            layers=LAYERS,
        ),
    )


def _approved_skeleton(cfg: config.Config) -> Path:
    path = cfg.skeleton.doc(skeletonstage.KIND, VERSION)
    path.write_text(SKELETON_TEXT, encoding="utf-8")
    state.ops_log(
        cfg,
        skeletonstage.task(VERSION),
        "skeleton_approved",
        "owner 2026-11-26",
        sha256=skeletonstage.digest(cfg, VERSION),
    )
    return path


def _doc_rows(tmp_path: Path) -> tuple[list[skeleton.Row], Path]:
    doc = tmp_path / "sk.md"
    doc.write_text(SKELETON_TEXT, encoding="utf-8")
    rows, bad = skeleton.read(doc)
    assert bad == []
    return rows, doc


def _computed(cfg: config.Config) -> list[split.Planned]:
    """The split the tool computes from the approved skeleton (nothing built on main)."""
    sk = cfg.skeleton.doc(skeletonstage.KIND, VERSION)
    rows = skeleton.read(sk)[0]
    flows = split.flows(cfg, VERSION, rows, lambda f: None, split.budget(sk))
    return split.compute(cfg, VERSION, flows)[0]


def _answer(
    planned: list[split.Planned], edit: Callable[[dict[str, Any]], Any] | None = None
) -> str:
    """Return a good Planner answer for ``planned``, with ``edit`` applied to it."""
    data: dict[str, Any] = {
        "flows": [{"top_caller": p.flow.top, "reason": f"reason {p.order}"} for p in planned],
        "tickets": [{"id": t.id, "name": f"name {t.id}"} for p in planned for t in p.tickets],
    }
    if edit:
        edit(data)
    return "noise " + json.dumps(data) + " noise"


@pytest.fixture
def written(cfg: config.Config, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The split document of the synthetic skeleton, all its code missing on main."""
    _approved_skeleton(cfg)
    monkeypatch.setattr(skeletonstage, "source", lambda repo, rev: lambda f: None)
    planned = _computed(cfg)
    return split.write(cfg, VERSION, lambda p: _answer(planned))


# --- synthetic flows (Function / Flow built directly) ---------------------------------------


def _f(
    key: str,
    file: str,
    lines: int,
    *,
    line: int = 1,
    used_by: tuple[str, ...] = (),
    reads: tuple[str, ...] = (),
    writes: tuple[str, ...] = (),
) -> split.Function:
    row = skeleton.Row(line, file, key.lower(), "sig", (key,), (), "", key, used_by, reads, writes)
    return split.Function(key, row, split.FLOW, True, (key,), lines)


def _flow(*functions: split.Function) -> split.Flow:
    """A flow whose top caller is its first function."""
    head = functions[0].row
    return split.Flow(head.target, head, functions)


def _full(name: str, lines: int, **kw: Any) -> split.Flow:
    """A flow through every layer (core top, entry, llm, db) of ``lines`` new lines."""
    q = lines // 4
    return _flow(
        _f(f"{name}0", f"src/memini/core/{name}.py", lines - 3 * q, **kw),
        _f(f"{name}1", CLI_FILE, q),
        _f(f"{name}2", f"{LLM}{name}.py", q),
        _f(f"{name}3", f"{DB}{name}.py", q),
    )


def _core(name: str, lines: int, **kw: Any) -> split.Flow:
    """A flow of one core function only."""
    return _flow(_f(f"{name}0", f"src/memini/core/{name}.py", lines, **kw))


# --- closures --------------------------------------------------------------------------------


def test_a_flow_takes_only_the_shared_and_db_functions_it_reaches(
    cfg: config.Config, tmp_path: Path
) -> None:
    """Decision 1: a flow's closure is what its top caller (and its dispatcher) reaches.

    A2 and B3 share one LLM file, A3 and B2 one DB file: each flow takes only its own. The
    dispatcher (cli main) is in every flow it calls and is no flow of its own.
    """
    rows, _ = _doc_rows(tmp_path)
    flows = {f.top: f for f in split.flows(cfg, VERSION, rows, lambda f: None)}
    assert set(flows) == {ASK, ADD}
    assert {f.key: f.kind for f in flows[ASK].functions} == {
        "X01": split.FLOW,
        "A1": split.FLOW,
        "A2": split.SHARED,
        "A3": split.DB,
    }
    assert {f.key for f in flows[ADD].functions} == {"X01", "B1", "B2", "B3"}


# --- order and waves -------------------------------------------------------------------------


def test_the_walking_skeleton_is_the_thinnest_flow_through_all_layers_needing_no_data(
    cfg: config.Config,
) -> None:
    """Wave 1 is alone: the flow with the fewest new lines among those needing no data that
    run through every layer; not a thinner flow that misses a layer or needs data."""
    needy = _full("needy", 40, reads=("Unit.text",))
    big = _full("big", 400, writes=("Unit.text",))
    thin = _full("thin", 100)
    partial = _flow(_f("part0", "src/memini/core/part.py", 5), _f("part1", f"{DB}part.py", 5))
    planned, _ = split.compute(cfg, VERSION, [needy, big, partial, thin])
    assert planned[0].flow.top == thin.top and planned[0].walking
    assert [p.flow.top for p in planned if p.wave == planned[0].wave] == [thin.top]
    assert planned[0].wave == 1


def test_flows_go_by_earliest_wave_then_highest_bottom_level_once_their_data_is_ready(
    cfg: config.Config,
) -> None:
    """After the walking skeleton: of the data-ready flows, the earliest wave first, then the
    highest bottom level (longest weighted path to the end), not the fewest lines.

    c (20 lines) writes what d (100) reads: level(c) = 120, b = 50, a = 10; d needs c, so it
    is wave 3 although its level beats b and a. Expected: skel, c, b, a, d.
    """
    skel = _full("skel", 100)
    a, b = _core("a", 10), _core("b", 50)
    c = _core("c", 20, writes=("Unit.text",))
    d = _core("d", 100, reads=("Unit.text",))
    planned, _ = split.compute(cfg, VERSION, [d, a, b, c, skel])
    assert [p.flow.top for p in planned] == [x.top for x in (skel, c, b, a, d)]
    assert [p.wave for p in planned] == [1, 2, 2, 2, 3]


def test_a_flows_wave_is_the_level_of_its_e2e_in_the_data_and_closure_graph(
    cfg: config.Config,
) -> None:
    """The walking skeleton is alone in wave 1 (no flow's path is inside it); a flow is one
    wave after the latest flow whose data it needs or whose path it reuses, at least wave 2.

    w writes Unit (2); r reads it (3); s's path {r1, s1} holds r's {r1} (4); lone (2).
    """
    skel = _full("skel", 100)
    w = _core("w", 30, writes=("Unit.text",))
    r1 = _f("R1", "src/memini/core/r1.py", 5, used_by=("R0",))
    r = _flow(_f("R0", "src/memini/core/r.py", 10, reads=("Unit.text",)), r1)
    s_ = _flow(_f("S0", "src/memini/core/s.py", 1), r1, _f("S1", "src/memini/core/s1.py", 1))
    lone = _core("lone", 3)
    planned, _ = split.compute(cfg, VERSION, [s_, lone, r, w, skel])
    waves = {p.flow.top: p.wave for p in planned}
    assert waves == {skel.top: 1, w.top: 2, lone.top: 2, r.top: 3, s_.top: 4}
    assert [p.walking for p in planned if p.wave == 1] == [True]


def test_an_update_only_writer_is_never_the_data_provider(cfg: config.Config) -> None:
    """Data needs per property, by weighted set cover then pruning: the reader of Unit.id and
    Unit.text is provided by the flow that creates units, never by the cheaper delete flow
    that only updates Unit.text of units it finds."""
    skel = _full("skel", 100)
    create = _core("create", 200, writes=("Unit.id", "Unit.text"))
    delete = _core("delete", 5, reads=("Unit.id",), writes=("Unit.text",))
    reader = _core("reader", 10, reads=("Unit.id", "Unit.text"))
    flows = [reader, delete, create, skel]
    assert split.data_needs(flows)[reader.top] == (create.top,)
    assert split.data_needs(flows)[delete.top] == ()  # it writes Unit: its reads are its own


def test_a_flow_whose_path_another_reuses_comes_first_unless_data_says_otherwise(
    cfg: config.Config,
) -> None:
    """Reuse edges: A (path under its top {k1}) inside B's path {b0, k1, k2} goes first and B's
    E2E waits for A's, though B's bottom level is higher. When A needs B's data the reuse edge
    would close a cycle and is dropped: data wins. A data-only cycle is refused."""
    skel = _full("skel", 100)
    k1 = _f("K1", "src/memini/core/k1.py", 5, used_by=("A0", "B0"))
    a = _flow(_f("A0", "src/memini/core/a.py", 5), k1)
    b = _flow(
        _f("B0", "src/memini/core/b.py", 200),
        k1,
        _f("K2", "src/memini/core/k2.py", 200, used_by=("B0",)),
    )
    planned, _ = split.compute(cfg, VERSION, [b, a, skel])
    by = {p.flow.top: p for p in planned}
    assert [p.flow.top for p in planned] == [skel.top, a.top, b.top]
    assert by[a.top].tickets[-1].id in by[b.top].tickets[-1].deps
    a_reads = _flow(_f("A0", "src/memini/core/a.py", 5, reads=("Unit.text",)), k1)
    b_writes = _flow(
        _f("B0", "src/memini/core/b.py", 200, writes=("Unit.text",)),
        k1,
        _f("K2", "src/memini/core/k2.py", 200, used_by=("B0",)),
    )
    planned, _ = split.compute(cfg, VERSION, [a_reads, b_writes, skel])
    by = {p.flow.top: p for p in planned}
    assert [p.flow.top for p in planned] == [skel.top, b_writes.top, a_reads.top]
    assert by[a_reads.top].needs == (b_writes.top,)
    assert by[a_reads.top].tickets[-1].id not in by[b_writes.top].tickets[-1].deps
    with pytest.raises(ValueError, match="cycle"):
        split.reuse_edges({"x": ("y",), "y": ("x",)}, {"x": (), "y": ()})


# --- tickets ---------------------------------------------------------------------------------


def test_a_ticket_is_one_file_of_at_most_150_lines_and_4_functions_callers_first(
    cfg: config.Config,
) -> None:
    """Each new function is in one ticket; a ticket is one file, <= ticket_max_functions and
    <= ticket_max_lines (a single larger function stands alone); inside a file callers come
    before callees, whatever the row order."""
    q, c = "src/memini/core/query/b.py", "src/memini/core/query/c.py"
    chain = [  # b1 -> b2 -> ... -> b6, rows written deepest first
        _f(f"B{n}", q, 30, line=10 - n, used_by=("TOP",) if n == 1 else (f"B{n - 1}",))
        for n in range(1, 7)
    ]
    fl = _flow(
        _f("TOP", "src/memini/core/query/api.py", 40, line=9),
        _f("HELP", "src/memini/core/query/api.py", 40, line=1, used_by=("TOP",)),
        *chain,
        _f("C1", c, 200, used_by=("TOP",)),
        _f("C2", c, 100, line=2, used_by=("C1",)),
        _f("C3", c, 100, line=3, used_by=("C1",)),
    )
    (p,), _ = split.compute(cfg, VERSION, [fl])
    coding = [t for t in p.tickets if t.functions]  # the closing E2E ticket has none
    keys = [f.key for t in coding for f in t.functions]
    assert sorted(keys) == sorted(f.key for f in fl.functions)
    for t in coding:
        assert len({f.row.file for f in t.functions}) == 1, t.id
        assert len(t.functions) <= 4, t.id
        assert t.lines <= 150 or len(t.functions) == 1, t.id
    for f in fl.functions:
        for caller in f.row.used_by:
            same = next(g for g in fl.functions if g.key == caller).row.file == f.row.file
            assert not same or keys.index(caller) < keys.index(f.key), (caller, f.key)


@pytest.fixture
def planning(cfg: config.Config, written: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The written split, with the skeleton checks, card lines and the queue faked."""
    sk = cfg.skeleton.doc(skeletonstage.KIND, VERSION)
    rows = skeleton.read(sk)[0]

    def fake_rows(c: config.Config, v: str, doc: Path, top: str) -> Any:
        flow = [r for r in rows if top in r.callers]
        return next(r for r in rows if r.top and r.target == top), flow, ["A01"]

    calls: list[dict[str, Any]] = []
    deny: set[str] = set()  # ticket ids the fake ready gate refuses

    def fake_enqueue(c: config.Config, *, dry: bool = False, **kw: Any) -> Any:
        if kw["task_id"] in deny:
            return None, ["text: deny word"]
        if not dry:
            calls.append(kw)
        return None, []

    def queued(path: Path) -> list[SimpleNamespace]:
        return [SimpleNamespace(id=c["task_id"]) for c in calls]

    monkeypatch.setattr(planner, "flow_rows", fake_rows)
    monkeypatch.setattr(enqueue, "card_lines", lambda c, ids: "A01: one")
    monkeypatch.setattr(enqueue, "enqueue", fake_enqueue)
    monkeypatch.setattr(enqueue, "read_tickets", queued)
    return SimpleNamespace(cfg=cfg, sk=sk, doc=written, calls=calls, deny=deny)


def test_a_flows_first_ticket_holds_its_top_caller_and_its_closing_ticket_the_e2e(
    planning: SimpleNamespace,
) -> None:
    """Outside-in: the flow's first queued ticket holds its outermost new caller: the top caller,
    or the dispatcher calling it when this flow builds the dispatcher (its tests may fake stub
    callees); the flow's last ticket is its closing E2E ticket: no functions, a real e2e run."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    split.plan_all(planning.cfg, VERSION, planning.sk)
    lines = split.read(planning.doc)[2]
    assert "A1" in next(x for x in lines if x.flow == ASK).functions  # X01 built by ADD
    mine = [x for x in lines if x.flow == ADD]
    assert mine[0].functions == ("X01",) and "B1" in mine[1].functions  # X01 calls B1
    closing = planning.cfg.split.e2e_id.format(version=VERSION, flow=mine[0].order)
    assert mine[-1].ticket == closing and mine[-1].functions == ()
    texts = {c["task_id"]: c["text"] for c in planning.calls}
    first, last = texts[mine[0].ticket], texts[mine[-1].ticket]
    assert "end-to-end" in last and "no fakes" in last and "no fakes" not in first


def test_list_scheduling_honours_hard_edges_and_moves_off_an_over_share_home_squad(
    cfg: config.Config,
) -> None:
    """HLFET on squads x workers: no ticket starts before its hard predecessors (queue waits)
    finish; a coding ticket without waits starts as soon as a worker is free (waves overlap);
    a ticket goes to its home squad unless that passes balance x the wave's fair share.

    Wave 1: T1..T4, 40 lines each, all in dev1's home: fair share 1.15 x 160 / 4 = 46, so one
    stays on dev1 and the others go to the three other squads; E1 waits for T1..T4 (start 40).
    Wave 2: U1, 60 lines, no waits (start 0); E2 waits for U1 and E1 (start 60).
    """
    fl = _core("x", 1)
    ts = tuple(split.Ticket(f"T{n}", (_f(f"T{n}", f"{LLM}t{n}.py", 40),), wave=1) for n in "1234")
    e1 = split.Ticket("E1", (), tuple(t.id for t in ts), wave=1, module=f"{LLM}t1.py")
    u1 = split.Ticket("U1", (_f("U1", "src/memini/core/query/u.py", 60),), wave=2)
    e2 = split.Ticket("E2", (), ("U1", "E1"), wave=2, module="src/memini/core/query/u.py")
    planned = [
        split.Planned(1, fl, 1, (*ts, e1), {}, ()),
        split.Planned(2, fl, 2, (u1, e2), {}, ()),
    ]
    ids = [t.id for p in planned for t in p.tickets]
    start, finish, squad = split.simulate(cfg, planned, dict.fromkeys(ids, 0))
    assert set(finish) == set(ids)
    for p in planned:
        for t in p.tickets:
            assert all(start[t.id] >= finish[d] for d in t.deps), t.id
    assert (start["E1"], start["U1"], start["E2"]) == (40, 0, 60)
    assert sorted(squad[t.id] for t in ts) == sorted(SQUADS), squad


def test_only_a_flows_closing_ticket_has_queue_deps(cfg: config.Config) -> None:
    """Decision 2 + closing rule: coding tickets have no queue deps; a flow's E2E ticket waits
    for every other ticket of its flow, the E2E of each flow whose data it needs and the E2E of
    each earlier flow that built part of its closure, and nothing else. share's path is inside
    skel's, so share is built first, in wave 1 with the skeleton."""
    skel = _full("skel", 100)
    share = _flow(_f("share0", "src/memini/core/share.py", 20), skel.functions[2])
    lone = _core("lone", 50)
    writer = _core("writer", 300, writes=("Unit.text",))
    reader = _core("reader", 10, reads=("Unit.text",))
    planned, _ = split.compute(cfg, VERSION, [reader, writer, lone, share, skel])
    by = {p.flow.top: p for p in planned}

    def e2e(fl: split.Flow) -> str:
        return cfg.split.e2e_id.format(version=VERSION, flow=by[fl.top].order)

    assert [p.flow.top for p in planned if p.wave == 1] == [share.top, skel.top]
    extra = {skel.top: {e2e(share)}, share.top: set(), lone.top: set(), writer.top: set()}
    extra[reader.top] = {e2e(writer)}
    for top, more in extra.items():
        *coding, closing = by[top].tickets
        assert closing.id == e2e(by[top].flow) and closing.functions == ()
        assert all(t.deps == () for t in coding), top
        assert sorted(closing.deps) == sorted({t.id for t in coding} | more), top


def _parts(cell: str) -> dict[str, set[str]]:
    """Return a Depends on cell as {part name: its items}."""
    out: dict[str, set[str]] = {}
    for part in filter(None, cell.split("; ")):
        name, _, items = part.partition(": ")
        out[name] = set(items.split(", "))
    return out


def test_depends_on_shows_calls_called_by_data_and_the_closing_tickets_queue_deps(
    cfg: config.Config, written: Path
) -> None:
    """A coding ticket's cell is ``calls: <ids>; called by: <ids>; data: <tops>``, each part only
    when non-empty, ``-`` when all are (information only, no queue dep); the E2E row is the plain
    list of its queue deps. A ticket calls the ticket building a function its functions call."""
    planned = _computed(cfg)
    lines = {x.ticket: x for x in split.read(written)[2]}
    owner = {f.key: t.id for p in planned for t in p.tickets for f in t.functions}
    down: dict[str, set[str]] = {t: set() for t in owner.values()}
    up: dict[str, set[str]] = {t: set() for t in owner.values()}
    for i, _, _, _, _, used, _, _ in ROWS:
        callee = owner[i]
        for caller in (owner[u] for u in used.split(", ") if u in owner):
            if caller != callee:
                down[caller].add(callee)
                up[callee].add(caller)
    for p in planned:
        *coding, closing = p.tickets
        for t in coding:
            want = {"calls": down[t.id], "called by": up[t.id], "data": set(p.needs)}
            assert _parts(lines[t.id].depends) == {k: v for k, v in want.items() if v}, t.id
            assert lines[t.id].deps == ()
        assert lines[closing.id].deps == closing.deps
        assert lines[closing.id].depends == ", ".join(closing.deps)
    (lone,), _ = split.compute(cfg, VERSION, [_core("lone", 50)])
    assert split.depends(lone, lone.tickets[0], split.links([lone])) == "-"


def test_the_ticket_graph_is_cut_acyclic_and_a_bad_one_is_refused(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tickets of one file are cut by call depth so no call cycle runs between tickets: x1 (top
    of a.py) calls y (b.py), which calls x2 (bottom of a.py). A split whose ticket graph has a
    cycle, or puts a ticket before one that calls it, is refused by ``write``."""
    a, b = "src/memini/core/a.py", "src/memini/core/b.py"
    x1, y, x2 = _f("X1", a, 10), _f("Y", b, 10, used_by=("X1",)), _f("X2", a, 10, used_by=("Y",))
    fl = _flow(x1, y, x2)
    (p,), _ = split.compute(cfg, VERSION, [fl])
    owner = {f.key: n for n, t in enumerate(p.tickets) for f in t.functions}
    edges = {(owner[c], owner[f.key]) for f in fl.functions for c in f.row.used_by}
    assert owner["X1"] != owner["X2"]
    assert all(m < n for m, n in edges if m != n), (owner, edges)  # callers first: no cycle
    assert split.ticket_problems([p]) == []

    def planned(*groups: tuple[split.Function, ...]) -> list[split.Planned]:
        tickets = tuple(split.Ticket(f"T{n}", g) for n, g in enumerate(groups, 1))
        return [split.Planned(1, fl, 1, tickets, {}, ())]

    late = planned((y,), (x1,), (x2,))  # y's ticket before the ticket that calls it
    assert split.ticket_problems(late) != []


def test_one_ticket_dag_whose_hard_edges_are_the_e2e_waits_and_a_cycle_refuses_the_split(
    cfg: config.Config,
) -> None:
    """The split is one DAG of tickets: hard edges are exactly the closing tickets' queue
    waits; a cycle (calls or queue waits) is refused with "the split's ticket graph breaks the
    order: "."""
    skel = _full("skel", 100)
    reader = _core("reader", 10, reads=("Unit.text",))
    writer = _core("writer", 30, writes=("Unit.text",))
    planned, _ = split.compute(cfg, VERSION, [reader, writer, skel])
    waits = {(d, t.id) for p in planned for t in p.tickets for d in t.deps}
    assert set(split.queue_waits(planned)) == waits
    assert all(not t.functions for p in planned for t in p.tickets if t.deps)  # only E2E wait
    a, b = "src/memini/core/a.py", "src/memini/core/b.py"
    loop = _flow(_f("P", a, 10, used_by=("Q",)), _f("Q", b, 10, used_by=("P",)))
    with pytest.raises(ValueError, match=r"^the split's ticket graph breaks the order: "):
        split.compute(cfg, VERSION, [loop])
    e2e = [
        split.Planned(1, skel, 1, (split.Ticket("E1", (), ("E2",)),), {}, ()),
        split.Planned(2, reader, 2, (split.Ticket("E2", (), ("E1",)),), {}, ()),
    ]
    assert split.ticket_problems(e2e) != []


def test_the_order_label_is_wave_and_rank_in_the_schedules_start_order(
    cfg: config.Config,
) -> None:
    """``Order: {wave}.{rank:03d}``: rank = the schedule's start order, ties by bottom level
    then id. skel: 4 tickets of 25 (start 0, level 25), E2E at 25; a: 1 ticket of 10 (start
    0, level 10), E2E at 10."""
    planned, _ = split.compute(cfg, VERSION, [_core("a", 10), _full("skel", 100)])
    labels = {t.id: t.label for p in planned for t in p.tickets}
    assert labels == {
        "v1-01-01": "1.001",
        "v1-01-02": "1.002",
        "v1-01-03": "1.003",
        "v1-01-04": "1.004",
        "v1-02-01": "2.005",
        "v1-02-E2E": "2.006",
        "v1-01-E2E": "1.007",
    }


def test_the_document_shows_the_critical_path_lower_bound_makespan_and_call_chain(
    cfg: config.Config, written: Path
) -> None:
    """Hard critical path marked ``*`` in the Tickets table; lower bound = max(longest
    queue-wait chain, total lines / slots); the makespan; the longest call chain "not
    blocking". Synthetic skeleton: 310 lines / 8 slots = 39; the heaviest ticket (60) + E2Es =
    60; longest call chain X01 (20) -> A1 (40) -> A2 (60) = 120."""
    sk = cfg.skeleton.doc(skeletonstage.KIND, VERSION)
    flows = split.flows(cfg, VERSION, skeleton.read(sk)[0], lambda f: None, split.budget(sk))
    planned, run = split.compute(cfg, VERSION, flows)
    assert (run.critical_lines, run.bound, run.calls_lines) == (60, 60, 120)
    assert run.makespan >= run.bound
    waits = set(split.queue_waits(planned))
    assert all(pair in waits for pair in zip(run.critical, run.critical[1:], strict=False))
    text = written.read_text(encoding="utf-8")
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in text.splitlines()]
    tickets = [c for c in cells if len(c) == len(split.HEADER) and c[0] != split.HEADER[0]]
    starred = {c[3].split(":")[0] for c in tickets if c[0].endswith("*")}
    assert starred == set(run.critical)
    low = text.lower()
    for words, number in (("lower bound", run.bound), ("makespan", run.makespan)):
        assert words in low and str(number) in low.split(words, 1)[1][:80], words
    assert "not blocking" in low and "120" in low.split("not blocking", 1)[1][:120]


# --- the Planner's answer --------------------------------------------------------------------


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["flows"][0].pop("reason"),
        lambda d: d["tickets"][0].pop("name"),
        lambda d: d["tickets"].pop(),  # a ticket left out
        lambda d: d["flows"].reverse(),  # the computed order changed
    ],
    ids=["no-reason", "no-name", "ticket-missing", "order-moved"],
)
def test_parse_answer_refuses_a_missing_reason_or_name_or_a_moved_split(
    cfg: config.Config, edit: Callable[[dict[str, Any]], Any]
) -> None:
    """The Planner moves nothing: each computed flow gets a Reason, each ticket a name."""
    _approved_skeleton(cfg)
    planned = _computed(cfg)
    assert split.parse_answer(_answer(planned, edit), planned)[2] != []


def test_parse_answer_accepts_a_good_answer(cfg: config.Config) -> None:
    """A good answer gives a Reason per flow and a name per ticket, and no problem."""
    _approved_skeleton(cfg)
    planned = _computed(cfg)
    reasons, names, problems = split.parse_answer(_answer(planned), planned)
    assert problems == []
    assert reasons == {p.flow.top: f"reason {p.order}" for p in planned}
    assert names == {t.id: f"name {t.id}" for p in planned for t in p.tickets}


def test_ask_split_revises_once_with_the_problems_then_gives_up(cfg: config.Config) -> None:
    """A bad answer is asked again once with its problems; two bad answers: ValueError."""
    _approved_skeleton(cfg)
    planned = _computed(cfg)
    _, run = split.compute(cfg, VERSION, [_core("x", 1)])
    prompts: list[str] = []

    def good_second(prompt: str) -> str:
        prompts.append(prompt)
        return "garbage" if len(prompts) == 1 else _answer(planned)

    named = split.ask_split(cfg, VERSION, planned, run, good_second)
    assert len(prompts) == 2 and prompts[0] != prompts[1]
    assert [p.reason for p in named] == [f"reason {p.order}" for p in planned]
    prompts.clear()

    def bad(prompt: str) -> str:
        prompts.append(prompt)
        return "garbage"

    with pytest.raises(ValueError, match="breaks the rules"):
        split.ask_split(cfg, VERSION, planned, run, bad)
    assert len(prompts) == 2


# --- the document ----------------------------------------------------------------------------


def test_write_and_read_round_trip_the_computed_split(
    cfg: config.Config, written: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The document has the order table (Reason, Needs data of), the 10-column ticket table
    (Ticket ``<id>: <name>``, Wave) and the waves x squads table; read gives it back; a rewrite
    keeps the old document in the history."""
    text = written.read_text(encoding="utf-8")
    sk = cfg.skeleton.doc(skeletonstage.KIND, VERSION)
    assert "| " + " | ".join(split.HEADER) + " |" in text and len(split.HEADER) == 10
    assert "| " + " | ".join(split.ORDER_HEADER) + " |" in text
    assert {"Reason", "Needs data of"} <= set(split.ORDER_HEADER)
    assert split.HEADER[-1] == "Wave" and "| Wave | Flows | " + " | ".join(SQUADS) in text
    planned = _computed(cfg)
    name, sha, lines = split.read(written)
    assert (name, sha) == (sk.name, split.digest(sk))
    labels = {t.id: t.label for p in planned for t in p.tickets}
    assert {x.ticket: x.label.rstrip(" *") for x in lines} == labels
    keys = [schedule.order_key(f"Order: {x.label}") for x in lines]
    assert keys == sorted(keys)  # the table's first column is the Order label, sorted by it
    assert f"| {lines[0].label} | {lines[0].flow} |" in text
    want = {
        (
            p.order,
            p.flow.top,
            t.squad,
            t.id,
            f"name {t.id}",
            frozenset(f.key for f in t.functions),
            t.wave,
        )
        for p in planned
        for t in p.tickets
    }
    got = {
        (x.order, x.flow, x.squad, x.ticket, x.name, frozenset(x.functions), x.wave) for x in lines
    }
    assert got == want
    for p in planned:
        assert f"| {p.order} | {p.flow.top} | {p.wave} |" in text and f"reason {p.order}" in text
    again = split.write(
        cfg, VERSION, lambda p: _answer(planned, lambda d: d["flows"][0].update(reason="other"))
    )
    kept = list((cfg.state_dir / "split-history" / VERSION).glob("*/" + written.name))
    assert again == written and [k.read_text(encoding="utf-8") for k in kept] == [text]


def test_approve_holds_only_while_the_split_and_its_skeleton_are_unchanged(
    cfg: config.Config, written: Path
) -> None:
    """Approval needs dated owner words; it keeps a snapshot with its hash; an edit voids it;
    a skeleton changed since the split is refused."""
    with pytest.raises(ValueError, match="date"):
        split.approve(cfg, VERSION, "owner approves")
    sha = split.approve(cfg, VERSION, "owner 2026-11-26")
    assert sha == split.digest(written) and split.approved(cfg, VERSION)
    (snap,) = (cfg.state_dir / "split-history" / VERSION).glob("approved-*")
    assert (snap / f"{written.name}.sha256").read_text(encoding="utf-8").startswith(sha)
    written.write_text(written.read_text(encoding="utf-8") + "\nedit\n", encoding="utf-8")
    assert not split.approved(cfg, VERSION)
    sk = cfg.skeleton.doc(skeletonstage.KIND, VERSION)
    sk.write_text(SKELETON_TEXT + "\nchanged\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"skeleton .* changed"):
        split.approve(cfg, VERSION, "owner 2026-11-26")


# --- plan ------------------------------------------------------------------------------------


def test_plan_flow_refuses_an_unapproved_split_and_queues_each_ticket_to_its_squad(
    planning: SimpleNamespace,
) -> None:
    """Nothing is queued from an unapproved split; from an approved one each ticket carries
    its own squad from the split, and only the closing ticket has queue deps."""
    with pytest.raises(ValueError, match="not approved"):
        split.plan_flow(planning.cfg, VERSION, ADD, planning.sk)
    assert planning.calls == []
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    split.plan_flow(planning.cfg, VERSION, ADD, planning.sk)
    mine = {x.ticket: x for x in split.read(planning.doc)[2] if x.flow == ADD}
    assert sorted(c["task_id"] for c in planning.calls) == sorted(mine)
    assert len({x.squad for x in mine.values()}) > 1, mine
    for c in planning.calls:
        assert f"Squad: {mine[c['task_id']].squad}" in c["text"]
        assert bool(c["deps"]) == (not mine[c["task_id"]].functions)  # only the E2E waits


def test_plan_refuses_a_flow_before_an_earlier_flow_is_queued(planning: SimpleNamespace) -> None:
    """Enforce the order: a flow is refused while an earlier flow of the split is not queued;
    the refusal names the earlier flow and points to ``plan --version V --all``."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    with pytest.raises(ValueError, match=r"not queued|earlier flow") as refused:
        split.plan_flow(planning.cfg, VERSION, ASK, planning.sk)  # ASK is flow 2, after ADD
    assert ADD in str(refused.value) and f"plan --version {VERSION} --all" in str(refused.value)
    assert planning.calls == []
    split.plan_flow(planning.cfg, VERSION, ADD, planning.sk)
    split.plan_flow(planning.cfg, VERSION, ASK, planning.sk)
    assert {c["task_id"] for c in planning.calls} == {x.ticket for x in split.read(planning.doc)[2]}


def test_plan_all_queues_every_flow_in_order_with_its_order_label(
    planning: SimpleNamespace,
) -> None:
    """plan_all queues the flows in the split's order, each ticket carrying the ``Order:``
    label of its split row (the runners start the ready ticket with the lowest one)."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    split.plan_all(planning.cfg, VERSION, planning.sk)
    lines = {x.ticket: x for x in split.read(planning.doc)[2]}
    assert sorted(c["task_id"] for c in planning.calls) == sorted(lines)
    flows = [lines[c["task_id"]].order for c in planning.calls]
    assert flows == sorted(flows)
    for c in planning.calls:
        assert f"Order: {lines[c['task_id']].label.rstrip(' *')}" in c["text"], c["text"]


def test_plan_all_queues_nothing_of_a_flow_the_ready_gate_refuses_and_names_the_ticket(
    planning: SimpleNamespace,
) -> None:
    """B-orchestrator-029: a refused ticket stops plan_all at its own flow with the gate's
    reason, nothing of that flow queued; once it passes, a rerun completes the flow."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    first = next(x.ticket for x in split.read(planning.doc)[2] if x.flow == ADD and x.functions)
    planning.deny.add(first)
    with pytest.raises(ValueError, match=rf"{ADD}: nothing queued.*{first}.*deny word"):
        split.plan_all(planning.cfg, VERSION, planning.sk)
    assert planning.calls == []
    planning.deny.clear()
    split.plan_all(planning.cfg, VERSION, planning.sk)
    assert len(planning.calls) == len({x.ticket for x in split.read(planning.doc)[2] if x.ticket})


def test_check_all_lists_the_refusals_of_every_flow_and_queues_nothing(
    planning: SimpleNamespace,
) -> None:
    """plan --all --check: one line per refused ticket across all flows, none queued."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    coding = [x for x in split.read(planning.doc)[2] if x.functions]
    bad = {next(x.ticket for x in coding if x.flow == f) for f in {x.flow for x in coding}}
    planning.deny.update(bad)
    found = split.check_all(planning.cfg, VERSION, planning.sk)
    assert sorted(x.split(" ")[0] for x in found) == sorted(bad)
    assert len(bad) > 1
    assert planning.calls == []


class _Proc:
    """A launched task that ends at once, done."""

    def __init__(self, done: Callable[[], None]) -> None:
        self.done = done

    def poll(self) -> int:
        self.done()
        return 0


def test_runners_start_the_ready_ticket_with_the_lowest_order_label(
    cfg: config.Config,
) -> None:
    """Of the READY tickets the lowest ``Order:`` starts first, whatever the file order; a
    not-ready one waits; unlabelled tickets follow the labelled ones in file order. Checked on
    the coding pick (schedule.pick) and on the spec stage runner."""
    texts = {
        "U1": "no label",
        "L3": "x Order: 2.01.01",
        "BLOCKED": "x Order: 1.01.01",
        "L2": "x Order: 1.02.01",
        "U2": "no label either",
        "L1": "x Order: 1.01.02",
    }
    cands = [
        schedule.Candidate(
            i, (f"src/{i}.py",), ("missing",) if i == "BLOCKED" else (), schedule.order_key(t)
        )
        for i, t in texts.items()
    ]
    picked = schedule.pick(cands, merged=set(), running={}, free=10)
    assert picked == ["L1", "L2", "L3", "U1", "U2"]
    queue = cfg.stages[0].queue
    queue.write_text(
        "".join(f"{i} src/memini/x.py - - {t}\n" for i, t in texts.items() if i != "BLOCKED"),
        encoding="utf-8",
    )
    rec = stages.StageState(cfg, cfg.stages[0].name)
    started: list[str] = []

    def launch(item: stages.StageItem) -> _Proc:
        started.append(item.task_id)
        return _Proc(lambda: rec.set(item.task_id, stages.DONE))

    every_wave = dataclasses.replace(cfg, pause=dataclasses.replace(cfg.pause, max_wave=0))
    stages.run_stage(every_wave, cfg.stages[0].name, workers=1, launch=launch, pause=0.0)
    assert started == ["L1", "L2", "L3", "U1", "U2"]


# --- config ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"split": {"document": "SPLIT.md"}},
        {"split": {"ticket_id": "{version}-{other}"}},
    ],
)
def test_split_config_is_refused_with_wrong_patterns(
    override: dict[str, Any],
) -> None:
    """[split] document needs {version}; ticket_id takes only its parts."""
    config.load_config(ROOT, env={})
    with pytest.raises(config.ConfigError):
        config.load_config(ROOT, env={}, overrides=override)


# --- still valid from the first split step ---------------------------------------------------


def _def(src: str) -> ast.FunctionDef:
    node = ast.parse(src).body[0]
    assert isinstance(node, ast.FunctionDef)
    return node


@pytest.mark.parametrize(
    ("body", "stub"),
    [
        ("raise NotImplementedError", True),
        ('"""doc."""\n    raise NotImplementedError("x")', True),
        ("return 1", False),
        ("raise ValueError('x')", False),
        ("raise NotImplementedError\n    return 1", False),
    ],
)
def test_is_stub_only_for_a_body_that_raises_not_implemented(body: str, stub: bool) -> None:
    """A stub's body is only `raise NotImplementedError[(...)]`, after an optional docstring."""
    assert split.is_stub(_def(f"def f():\n    {body}\n")) is stub


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({}, {"a", "b"}),  # file missing
        ({"x.py": "def (:\n"}, {"a", "b"}),  # unparsable
        ({"x.py": "def a(): return 1\ndef b(): raise NotImplementedError\n"}, {"b"}),
        ({"x.py": "def a(): return 1\ndef b(): return 2\n"}, set()),
    ],
)
def test_unbuilt_rows_are_missing_unparsable_or_stubs(
    files: dict[str, str], expected: set[str]
) -> None:
    """A row is unbuilt when its file/function is missing, the file does not parse, or a stub."""
    rows = [skeleton.Row(1, "x.py", n, "sig", (), (), "", id=n) for n in ("a", "b")]
    assert split.unbuilt(rows, files.get) == expected


def test_the_squad_decides_the_coding_queue(cfg: config.Config, tmp_path: Path) -> None:
    """A squad's queue wins over the file map; unknown or empty squad falls back to the map;
    `Squad: <x>` must be a role with a coding queue."""
    queues = {
        n: dataclasses.replace(q, queue=tmp_path / f"q-{n}.txt") for n, q in cfg.code_queues.items()
    }
    cfg = dataclasses.replace(cfg, code_queues=queues)
    module = "src/memini/core/query/api.py"
    by_file = config.code_queue_for(cfg, module)
    dev4 = queues[cfg.roles["dev4"].queue].queue
    assert dev4 != by_file and config.code_queue_for(cfg, module, "dev4") == dev4
    for fallback in ("", "nobody", "qa"):
        assert config.code_queue_for(cfg, module, fallback) == by_file
    spec = dataclasses.replace(cfg.stages[0], next=config.CODE_STAGE)
    stages.handoff(cfg, spec, "T1 x", module, "dev4")
    assert dev4.read_text(encoding="utf-8").split() == ["T1", "x"]
    empty = tmp_path / "cards"
    empty.mkdir()
    cfg = dataclasses.replace(cfg, cards_dir=empty)
    base = "Context: c. Acceptance: a. Done: d. Squad: "
    for bad in ("qa", "nobody"):
        ticket = enqueue.Ticket("T1", module, (), "", base + bad)
        assert any("Squad" in p for p in enqueue.problems(cfg, ticket))


def test_cli_split_commands_exit_0_on_success_and_2_on_refusal(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """split and split-approve print and exit 0; a refusal exits 2."""
    monkeypatch.setattr(config, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(skeletonstage, "source", lambda repo, rev: lambda f: None)
    assert cli.main(["split", "--version", VERSION]) == 2  # skeleton not approved
    assert cli.main(["split-approve", "--version", VERSION, "--words", "owner 2026-11-26"]) == 2
    _approved_skeleton(cfg)
    planned = _computed(cfg)
    monkeypatch.setattr(planner, "_ask", lambda c, p: _answer(planned))
    assert cli.main(["split", "--version", VERSION]) == 0
    assert cli.main(["split-approve", "--version", VERSION, "--words", "no date"]) == 2
    assert cli.main(["split-approve", "--version", VERSION, "--words", "owner 2026-11-26"]) == 0


def test_a_dependency_missing_from_the_queue_blocks_until_merged(cfg: config.Config) -> None:
    """B-orchestrator-030: a closing ticket whose ticket is not queued (refused at enqueue) waits,
    and status names the missing ticket; once that ticket merges, the closing ticket starts."""
    queue = cfg.stages[0].queue
    queue.write_text(
        "A src/memini/a.py - - x Order: 1.001\nE2E src/memini/e.py A,GONE - x Order: 1.002\n",
        encoding="utf-8",
    )
    rec = stages.StageState(cfg, cfg.stages[0].name)
    started: list[str] = []

    def launch(item: stages.StageItem) -> _Proc:
        started.append(item.task_id)
        return _Proc(lambda: rec.set(item.task_id, stages.DONE))

    code = stages.run_stage(cfg, cfg.stages[0].name, workers=2, launch=launch, pause=0.0)
    assert (started, code) == (["A"], 3)
    assert "  E2E: waiting on GONE (not queued)" in stages.status_lines(cfg)
    state.State(cfg).mark_done("GONE")
    stages.run_stage(cfg, cfg.stages[0].name, workers=2, launch=launch, pause=0.0)
    assert started == ["A", "E2E"]


def test_a_split_ticket_gets_its_part_of_each_card_and_a_closing_ticket_no_planned_calls(
    planning: SimpleNamespace,
) -> None:
    """Owner 2026-11-27: the Verifier judges only the ticket's part of a card. ``part`` gives a
    coding ticket its own functions, the other coding tickets serving each of its cards and the
    skeleton's planned calls; a closing ticket gets its flow's functions and no planned calls;
    a ticket of no approved split gets nothing."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    lines = split.read(planning.doc)[2]
    rows = {split.key(r): r for r in skeleton.read(planning.sk)[0]}
    coding = [x for x in lines if x.functions]
    shared = next(x for x in coding if any(c in y.cards for y in coding if y != x for c in x.cards))
    got = split.part(planning.cfg, shared.ticket)
    assert got is not None
    assert got.functions == tuple(f"{rows[k].file} {rows[k].name}" for k in shared.functions)
    for card in shared.cards:
        want = {y.ticket for y in coding if card in y.cards and y.ticket != shared.ticket}
        assert set(got.others[card]) == want, card
    assert (f"{DB}store.py", "put") in got.calls[("src/memini/core/units/api.py", "add")]
    closing = next(x for x in lines if not x.functions and x.flow == ADD)
    whole = split.part(planning.cfg, closing.ticket)
    assert whole is not None and not whole.calls
    mine = [k for x in lines if x.flow == ADD for k in x.functions]
    assert whole.functions == tuple(f"{rows[k].file} {rows[k].name}" for k in mine)
    assert split.part(planning.cfg, "not-a-split-ticket") is None


def test_a_card_served_by_several_tickets_is_done_only_when_all_merged_it_met(
    planning: SimpleNamespace,
) -> None:
    """A card is proven by merges only when every ticket of the split that lists it merged with
    the card met (``split.card_tickets`` -> ``docfix.cards_done``)."""
    split.approve(planning.cfg, VERSION, "owner 2026-11-26")
    needs = split.card_tickets(planning.cfg)
    card, tickets = next((c, sorted(t)) for c, t in needs.items() if len(t) > 1)
    for n, ticket in enumerate(tickets):
        state.ops_log(planning.cfg, ticket, "cards_done", "merged", cards=[card], commit=f"{n:040}")
        proven = docfix.cards_done(planning.cfg, needs)[2]
        assert any(x.startswith(f"{card}:") for x in proven) == (n == len(tickets) - 1), n
