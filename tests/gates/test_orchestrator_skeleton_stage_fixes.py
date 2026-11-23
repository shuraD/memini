"""Skeleton-stage fixes found on the skeleton runs (2026-11-23).

A new skeleton move supersedes the task's older open ones and the reviewer's findings keep the
run's ``steps``; an agent run logs heartbeat rows; the old command check asks only for the
commands the scope's cards need and takes ``not in this version`` rows; a PORT verdict names a
function of the old code; the census reads only Cypher, drops names glued to f-string holes,
records ``SET v += $map`` writers, renames old labels and groups old-only items; USE THE LIBRARY
saves lines; ``skeleton-stats --compare`` reads a reference written by hand.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_old_interfaces import _cfg as interfaces_cfg
from tests.gates.test_orchestrator_review_docs import LIBRARY, _library
from tests.gates.test_orchestrator_schema_census import _cfg as census_cfg
from tests.gates.test_orchestrator_skeleton_old_code import HEAD, OLD_TABLE, _old, _top
from tests.gates.test_orchestrator_skeleton_old_code import _cfg as old_cfg
from tests.gates.test_orchestrator_skeleton_rw import HEAD_RW
from tests.gates.test_orchestrator_skeleton_steps_flow import STEPS, Flow
from tools.orchestrator import (
    cli,
    config,
    cypherscan,
    moves,
    planner,
    schemausage,
    skeleton,
    skeletonstage,
    skeletonstats,
    state,
)

TASK = skeletonstage.task("baseline")


def test_a_new_skeleton_move_or_a_tool_move_supersedes_the_open_skeleton_moves(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: a second skeleton-draft closes the first open draft move (status superseded, it
    names the newer move); a tool move for the task closes the open one too; nothing runs."""
    f = Flow(enqueue_cfg, monkeypatch)
    argv = ["--config-json", json.dumps(f.over)]
    assert cli.main(["skeleton-draft", "baseline", *argv]) == 0
    assert cli.main(["skeleton-draft", "baseline", *argv]) == 0
    first, second = moves.for_task(f.cfg, TASK, skeletonstage.KIND)
    assert (first["status"], first["result"]) == ("superseded", f"superseded by {second['id']}")
    assert second["status"] == "open"
    tool = ["move", TASK, "--to", "devops", "--kind", "tool", "--text", "fix the census"]
    assert cli.main([*tool, *argv]) == 0
    assert [m["status"] for m in moves.for_task(f.cfg, TASK, skeletonstage.KIND)] == [
        "superseded",
        "superseded",
    ]
    assert moves.serve(f.cfg, "architect", cli.HANDLERS["architect"], once=True) == 0
    assert f.runs == []


def test_the_reviewer_s_findings_keep_the_steps_of_the_run(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: with --steps one the review is sent only after the last step run by hand, and its
    findings go back with steps one."""
    f = Flow(enqueue_cfg, monkeypatch)
    argv = ["--config-json", json.dumps(f.over)]
    assert cli.main(["skeleton-draft", "baseline", "--steps", "one", *argv]) == 0
    assert moves.serve(f.cfg, "architect", cli.HANDLERS["architect"], once=True) == 1
    for step in STEPS:
        assert moves.open_for(f.cfg, "vp-rnd") == []
        cli.main([step, "baseline", *argv])
    (move,) = moves.open_for(f.cfg, "vp-rnd")
    answer = '{"verdict": "changes", "findings": ["F2 misses its card"]}'
    monkeypatch.setattr(planner, "_ask", lambda *_: answer)
    assert skeletonstage.review(f.cfg, move).startswith("findings: ")
    (back,) = moves.open_for(f.cfg, "architect")
    assert (back["kind"], back["payload"]["steps"]) == (skeletonstage.KIND, "one")


def test_a_running_agent_logs_heartbeat_rows(tmp_path: Path) -> None:
    """Rule: while the block runs an agent_heartbeat row is written every interval with the
    run's details and its minutes; an interval of 0 writes none."""
    (tmp_path / "r").mkdir()
    cfg = config.load_config(tmp_path / "r", overrides={"state_dir": str(tmp_path / "s")}, env={})
    assert cfg.skeleton.heartbeat_min == 3  # the shipped config
    with state.heartbeat(cfg, TASK, "run 1 schema-review", 0.001, run=1, step="schema-review"):
        time.sleep(0.3)
    rows = state.ops_rows(cfg, TASK, "agent_heartbeat")
    assert rows and rows[0]["reason"].startswith("run 1 schema-review: running for ")
    assert rows[0]["details"]["step"] == "schema-review" and "minutes" in rows[0]["details"]
    with state.heartbeat(cfg, "other", "run 2", 0):
        time.sleep(0.05)
    assert state.ops_rows(cfg, "other", "agent_heartbeat") == []


def test_only_old_commands_the_scope_needs_are_checked_and_later_ones_may_wait(
    tmp_path: Path,
) -> None:
    """Rule: with the scope's card text, only an old command it names needs a top caller; a
    row 'not in this version' with a reason serves a command, without a reason it does not."""
    cfg = old_cfg(tmp_path, None)
    doc = tmp_path / "skeleton.md"
    doc.write_text(HEAD + _top("F1", "cmd_mem"))
    rows, _ = skeleton.read(doc)
    text = "A1: syncs every scope (old code: src/old/cli.py:sync_all L30); update a unit"
    found = skeletonstage.old_command_problems(cfg, doc, rows, text)
    assert {p.split()[2] for p in found} == {"sync-all", "update"}
    later = "| update | not in this version | card A9 of a later version |\n"
    later += "| delete | not in this version |  |\n"
    found_all = _old(cfg, tmp_path, HEAD + _top("F1", "cmd_mem") + OLD_TABLE + later)
    assert "update" not in found_all and "delete" in found_all


def test_a_port_verdict_names_a_function_of_the_old_code(tmp_path: Path) -> None:
    """Rule: PORT <file>:<function> names a function defined in that file of the old code."""
    cfg, _ = interfaces_cfg(tmp_path)
    doc = tmp_path / "skeleton.md"
    for note, problem in (
        ("Adds a unit. PORT mcp_server_old/server.py:add", ""),
        ("Adds a unit. PORT mcp_server_old/server.py:nothing", "which is not in the old code"),
        ("Adds a unit. PORT the old add", "PORT needs the old function"),
    ):
        doc.write_text(HEAD + f"| F1 | src/a.py | add | def add(): | A1 | a:add | - | {note} |\n")
        rows, _ = skeleton.read(doc)
        found = skeletonstage.port_problems(cfg, rows)
        assert (len(found) == 1 and problem in found[0]) if problem else found == [], found
        assert skeletonstage.VERDICT.search(note)


def test_the_old_code_scan_reads_only_cypher_and_renames_old_labels(tmp_path: Path) -> None:
    """Rule: a docstring is no query; a name glued to an f-string hole is dropped; SET v +=
    $map records its writer as <label>.*; the shipped renames give old labels their new names."""
    old = tmp_path / "old"
    old.mkdir()
    (old / "store.py").write_text(
        '"""MATCH (d:FromDoc) RETURN d"""\n'
        "def save(tx, level):\n"
        '    tx.run(f"MATCH (c:Group_L{level}) RETURN c.name")\n'
        '    tx.run("MERGE (e:MemoryUnit {id: $id}) SET e += $props")\n'
    )
    uses = cypherscan.scan(old, [], ["MERGE", "SET"], ["MATCH", "RETURN"])
    assert set(uses) == {"MemoryUnit", "MemoryUnit.id", "MemoryUnit.*"}
    assert uses["MemoryUnit.*"].writers == ["store.py:4 save"]
    renames = config.load_config(tmp_path, env={}).census.renames
    assert cypherscan.rename("MemoryUnit.*", renames) == "Entity.*"
    assert cypherscan.rename("ArchRAG_Community_L1.title", renames) == "Community.title"
    assert cypherscan.rename("ArchRAG_Artifact", renames) == "Artifact"


def test_the_census_takes_run_time_properties_and_groups_old_only_items(tmp_path: Path) -> None:
    """Rule: a declared property of a label the old code writes with SET += is no new item; an
    owner with group_old_only (3) items only the old code knows gets one old-only:<owner> row."""
    cfg = census_cfg(tmp_path)
    assert cfg.skeleton.old_code is not None
    (cfg.skeleton.old_code / "pkg" / "more.py").write_text(
        'Q = "MERGE (e:Entity {id: $id}) SET e += $props"\nR = "MATCH (g:Gone) RETURN g.a, g.b"\n'
    )
    items, _ = schemausage.take(cfg, "v1", {})
    assert items["Entity.score"].sources == ["old"]  # declared by V01, written with SET +=
    group = items["old-only:Gone"]
    assert group.members == ["Gone", "Gone.a", "Gone.b"] and "Gone.a" not in items
    assert "Legacy.flag" in items  # two old-only items: below the group size
    row = schemausage.doc_rows(cfg.skeleton.doc(cfg.census.document, "v1"))["old-only:Gone"]
    assert row["Old reader / writer"].startswith("3 items: Gone, Gone.a, Gone.b")
    rows, _ = skeleton.read(cfg.skeleton.doc("skeleton", "v1"))  # the scope cites more.py only
    scoped, notes = schemausage.census(cfg, rows, {}, "A1: saves (old code: `pkg/more.py` L1)")
    assert "Legacy" not in scoped and "Entity.rank" not in scoped and "Entity.name" in scoped
    assert scoped["Entity.name"].sources == ["schema"]  # its old uses are outside the scope
    assert any("items used only outside the old code" in n for n in notes)


def test_use_the_library_needs_lines_saved(tmp_path: Path) -> None:
    """Rule: USE THE LIBRARY with 0 lines saved is refused (it replaces no hand-written code)."""
    text = LIBRARY.replace("| USE THE LIBRARY | 20 |", "| USE THE LIBRARY | 0 |")
    found = _library(tmp_path, text)
    assert any("row F2: USE THE LIBRARY replaces hand-written code" in p for p in found), found


def test_compare_reads_a_reference_written_by_hand(tmp_path: Path) -> None:
    """Rule: the baseline counts the reference's own tables (schema verdict tables, library
    tables without Id, numbered findings); PORT is counted; top callers split by group."""
    cfg, _ = interfaces_cfg(tmp_path)
    ref = tmp_path / "ref"
    ref.mkdir()
    sk = "| F1 | src/m.py | old_add | def old_add(): | A1 | m:old_add | - | x. PORT a.py:add |\n"
    sk += "| F2 | src/c.py | main | def main(): | A1 | c:main | - | x. NEW: none |\n"
    (ref / "SKELETON-baseline.md").write_text(HEAD + sk)
    (ref / "SCHEMA-USAGE-baseline.md").write_text(
        f"| {' | '.join(skeletonstats.OLD_SCHEMA)} | Verdict |\n|---|---|---|---|---|---|\n"
        "| `A` | x | y | z | e | KEEP |\n| `B` | x | y | z | e | ADD-READER (owner) |\n"
    )
    (ref / "LIBRARY-USAGE-baseline.md").write_text(
        f"| {' | '.join(skeletonstats.OLD_LIBRARY)} | Lines saved |\n"
        "|---|---|---|---|---|\n| `a` | x | y | ALREADY | 0 |\n| `b` | x | y | USE | about 12 |\n"
    )
    (ref / "REUSE-REVIEW-baseline.md").write_text("## Findings\n\n### 1. a\n\n### 2. b\n")
    got = skeletonstats.counts(cfg, ref, "baseline", skeletonstage.VERDICT)
    assert got["Functionality verdict PORT"] == 1
    assert (got["Top callers serving MCP"], got["Top callers serving other"]) == (1, 1)
    assert (got["Schema item rows"], got["Schema verdict ADD-READER"]) == (2, 1)
    assert got["Library verdict ALREADY USES IT"] == got["Library verdict USE THE LIBRARY"] == 1
    assert (got["Library functions reviewed"], got["Library lines saved"]) == (2, 12)
    assert got["Reuse open findings"] == 2


def test_an_interface_row_wraps_one_core_row(tmp_path: Path) -> None:
    """Rule: a top caller of a scanned interface says 'calls <row id>', stores nothing itself,
    and the interface rows of one name call the same core row."""
    cfg, _ = interfaces_cfg(tmp_path)

    def problems(rows_text: str) -> list[str]:
        doc = tmp_path / "skeleton.md"
        doc.write_text(HEAD_RW + rows_text)
        return skeletonstage.interface_problems(cfg, skeleton.read(doc)[0])

    core = "| C1 | src/app/core.py | add_unit | def add_unit(): | A1 | app.mcp:old_add | F1 | - "
    core += "| Unit | x |\n"
    good = "| F1 | src/app/mcp.py | old_add | def old_add(): | A1 | app.mcp:old_add | - | - | - "
    assert problems(good + "| Adds. calls C1 |\n" + core) == []
    assert "names no core row" in problems(good + "| Adds. |\n" + core)[0]
    reads = good.replace("| - | - | - ", "| - | Unit | - ")
    assert "reads or writes itself" in problems(reads + "| calls C1 |\n" + core)[0]
    cli_row = "| F2 | src/app/cli.py | cli_old_add | def cli_old_add(): | A1 | app.cli:cli_old_add "
    cli_row += "| - | - | - | calls C2 |\n"
    core2 = core.replace("C1", "C2").replace("add_unit", "add_other")
    found = problems(good + "| calls C1 |\n" + core + cli_row + core2)
    assert found == ["interface old_add: its interface rows call different core rows (C1, C2)"]
