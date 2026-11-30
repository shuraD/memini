"""The plan graph (a proof): its parsing and its guard. No database: the driver is faked."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tools.orchestrator import config, engine, plangraph

ROOT = Path(__file__).resolve().parents[2]
HEAD = "| Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |"
SPLIT_HEAD = (
    "| Order | Flow (top caller) | Squad | Ticket | Functions | Cards | Shared parts added"
    " | DB functions | Depends on | Wave |"
)


def test_parse_builds_the_nodes_and_relationships(tmp_path: Path) -> None:
    caps = tmp_path / "caps"
    caps.mkdir()
    (caps / "VERSIONS.md").write_text(
        "## baseline\n\n| A1 | Embed. | dev1 | not done | - | - |\n"
        "| A2 | Two. | dev2 | done | G | m |\n"
    )
    (caps / "SKELETON-baseline.md").write_text(
        f"## Function rows\n\n{HEAD}\n|---|---|---|---|---|---|---|---|---|---|\n"
        "| X1 | src/a/m.py | run | def run(a: int \\| None) -> int | A1 | a.m:run | - |"
        " N.a, N.b | M.c |"
        " PORT old/x.py:run; library neo4j/neo4j:Session.run, stdlib/ast:parse. |\n"
        "| X2 | src/a/n.py | leaf | def leaf() -> None | A1, A2 | a.m:run | X1 | - | - |"
        " REUSE src/a/n.py:leaf (on main). |\n"
    )
    (caps / "SPLIT-baseline.md").write_text(
        "Skeleton: SKELETON-baseline.md sha256 " + "a" * 64 + "\n\n## Order\n\n"
        "| Order | Flow (top caller) | Wave | New functions | New lines | Needs data of | Green at"
        " | Reason |\n|---|---|---|---|---|---|---|---|\n"
        "| 1 | a.m:run | 1 | 2 | 9 | - | 1 | r |\n\n## Tickets\n\n"
        f"{SPLIT_HEAD}\n|---|---|---|---|---|---|---|---|---|---|\n"
        "| 1.001 | a.m:run | dev1 | t-01: Run it | X1 | A1 | X2 | - | - | 1 |\n"
    )
    hold = tmp_path / "hold"
    (hold / "t-01").mkdir(parents=True)
    (hold / "t-01" / "test_x.py").write_text('"""Run works.\n\nMore."""\n')
    (hold / "t-01.old-1").mkdir()
    (hold / "t-01.old-1" / "test_y.py").write_text("")
    base = config.load_config(ROOT, env={})
    cfg = replace(
        base,
        version_file=caps / "VERSIONS.md",
        holdout_dir=hold,
        skeleton=replace(base.skeleton, dir=caps),
    )
    d = plangraph.parse(cfg)
    assert [v["id"] for v in d["VersionLine"]] == ["A1", "A2"]
    run, leaf = d["Function"]
    assert run["signature"] == "def run(a: int | None) -> int"
    assert (run["type"], leaf["type"]) == ("top_caller", "function")
    assert (run["origin"], run["origin_path"]) == ("PORT", "old/x.py:run")
    assert run["libraries"] == ["neo4j/neo4j:Session.run", "stdlib/ast:parse"]
    assert (run["top_callers"], run["reads"], run["writes"]) == (
        ["a.m:run"],
        ["N.a", "N.b"],
        ["M.c"],
    )
    assert (leaf["origin"], leaf["origin_path"]) == ("REUSE", "src/a/n.py:leaf")
    assert d["CALLS"] == [("X1", "X2")]  # X2 is used by X1, so X1 calls X2
    assert d["SERVES"] == [("X1", "A1"), ("X2", "A1"), ("X2", "A2")]
    assert d["IMPLEMENTED_BY"] == [("X1", "t-01", "functions"), ("X2", "t-01", "shared")]
    assert [t["id"] for t in d["Test"]] == ["t-01/test_x.py"]
    assert d["Test"][0]["title"] == "Run works."
    assert d["TESTS"] == [("t-01/test_x.py", "X1"), ("t-01/test_x.py", "X2")]
    assert "MERGE (a)-[r:CALLS]->(b)" in plangraph.cypher("CALLS")


def test_the_guard_refuses_an_unset_uri_and_the_dev_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = config.load_config(ROOT, env={}).inventory.stores
    made: list[str] = []
    monkeypatch.setattr(plangraph.GraphDatabase, "driver", lambda uri, auth: made.append(uri))
    with pytest.raises(SystemExit, match="not set"):
        plangraph.connect({}, stores)
    with pytest.raises(SystemExit, match="equals the dev database URI"):
        plangraph.connect({"PLAN_NEO4J_URI": "x://h", "NEO4J_URI": "x://h"}, stores)
    plangraph.connect({"PLAN_NEO4J_URI": "x://p", "NEO4J_URI": "x://h"}, stores)
    assert made == ["x://p"]


def test_rewrite_regenerates_only_the_function_rows() -> None:
    row = "| X1 | f.py | run | def run() | A1, A2 | a:run | - | - | - | note |"
    x9 = "| X9 | g.py | z | def z() | - | - | - | - | - | n |"
    text = f"# T\n\n## Function rows\n\n{HEAD}\n|---|---|\n{row}\n{x9}\n\n## Flows\n\n{row}\n"
    rows = [
        dict(zip(plangraph.COLUMN_KEYS, c, strict=True))
        for c in (
            ["X1", "f.py", "run", "def run()", "A2, A1", "a:run", "-", "-", "-", "note"],
            ["X2", "h.py", "new", "def new()", "-", "-", "-", "-", "-", "m"],
        )
    ]
    new, notes = plangraph.rewrite(text, rows)
    assert "| X1 | f.py | run | def run() | A2, A1 | a:run | - | - | - | note |" in new
    assert new.count(row) == 1 and new.endswith(f"## Flows\n\n{row}\n")  # the Flows copy is kept
    assert "| X9 |" in new and "| X2 |" in new
    assert "only in the file (kept): X9" in notes[0] and "(added): X2" in notes[1]


def test_ticket_cells_rebuild_the_cards_from_the_functions_and_keep_a_closing_ticket_cards() -> (
    None
):
    base = {
        "flow": "a:run",
        "squad": "dev1",
        "wave": 1,
        "depends": "-",
        "name": "N",
        "order": "1.001",
    }
    tickets = [
        {**base, "id": "t-01", "critical": True},
        {**base, "id": "t-E2E", "order": "1.002", "squad": "", "cards": ["Z9"], "critical": False},
    ]
    impl = [
        {"f": "X2", "n": "b", "t": "t-01", "col": "shared", "p": 2},
        {"f": "X1", "n": "a", "t": "t-01", "col": "functions", "p": 1},
    ]
    cells = plangraph.ticket_cells(tickets, impl, {"X1": ["A1", "A2"], "X2": ["A2", "A3"]})
    assert cells["t-01"] == [
        "1.001 *", "a:run", "dev1", "t-01: N", "X1 a", "A1, A2, A3", "X2 b", "-", "-", "1",
    ]  # fmt: skip
    assert cells["t-E2E"][2:] == ["-", "t-E2E: N", "-", "Z9", "-", "-", "-", "1"]


def test_ticket_functions_text_renders_the_fields_and_the_coder_prompt_uses_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fn = {
        "id": "X1", "file": "src/a/m.py", "name": "run", "signature": "def run() -> int",
        "description": "Runs it.", "type": "top_caller", "libraries": ["neo4j/neo4j:Session.run"],
        "reads": ["N.a"], "writes": [], "top_callers": ["a.m:run"], "cards": ["A1"],
        "calls": [{"id": "X2", "signature": "def leaf() -> None"}],
    }  # fmt: skip
    monkeypatch.setattr(plangraph, "_fetch", lambda ticket_id: [fn])
    text = plangraph.ticket_functions_text("t-01")
    for want in (
        "Function X1", "file: src/a/m.py", "name: run", "signature: def run() -> int",
        "description: Runs it.", "type: top_caller", "libraries: neo4j/neo4j:Session.run",
        "reads: N.a", "writes: -", "serves: A1", "calls: X2 def leaf() -> None",
        "top callers: a.m:run",
    ):  # fmt: skip
        assert want in text
    monkeypatch.delenv("PLAN_NEO4J_URI", raising=False)
    assert plangraph.prompt_section("t-01") == ""
    monkeypatch.setenv("PLAN_NEO4J_URI", "bolt://plan")
    cfg = config.load_config(ROOT, env={})
    prompt = engine.render(cfg, "coder", graph_functions=plangraph.prompt_section("t-01"))
    assert "Function X1" in prompt


def test_a_callee_built_by_another_ticket_is_marked_to_fake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-orchestrator-075: a callee another ticket builds is marked to be faked, never tested."""
    keys = ("description", "type", "libraries", "reads", "writes", "top_callers", "criteria", "dod")
    fn = dict.fromkeys(keys, "") | {"id": "E2", "name": "embed_texts", "file": "f.py"}
    fn["signature"] = "def embed_texts() -> None"
    other = {"id": "G7", "signature": "def classify_error(e) -> str", "ticket": "baseline-01-05"}
    own = {"id": "G3", "signature": "def cache_lookup(k) -> str", "ticket": "baseline-01-04"}
    monkeypatch.setattr(
        plangraph, "_fetch", lambda _t: [{**fn, "cards": [], "calls": [other, own]}]
    )
    text = plangraph.ticket_functions_text("baseline-01-04")
    assert "classify_error(e) -> str [built by baseline-01-05: fake it" in text
    assert "cache_lookup(k) -> str [built by" not in text
