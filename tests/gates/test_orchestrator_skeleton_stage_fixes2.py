"""Skeleton-stage fixes, second round (coordinator 2026-11-23): one sanity test per rule.

- a schema row the census does not list is dropped by the machine and refused by the check;
- a schema file item no skeleton row reads or writes is UNDECLARED (the skeleton's), not REMOVE;
- the census reads the store URI from ``[inventory] env_file`` when the process has none, and its
  note says plainly when the live store was not read;
- the skeleton check refuses a Note naming a stored item its Reads/Writes do not list, and a
  written new item no row reads (naming the 3 closest existing items);
- a top caller must be an interface entry: a card citing a plain old function gives a core row;
- skeleton-stats counts the kept properties per label and type, with totals.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from tests.gates.test_orchestrator_schema_census import _cfg
from tools.orchestrator import config, inventory, schemausage, skeleton, skeletonstage
from tools.orchestrator import skeletonstats as stats


def _rows(cfg: config.Config) -> list[skeleton.Row]:
    return skeleton.read(cfg.skeleton.doc("skeleton", "v1"))[0]


def test_a_stale_schema_row_is_dropped_and_refused(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    schemausage.take(cfg, "v1", {})
    doc = cfg.skeleton.doc(cfg.census.document, "v1")
    stale = "| Gone.flag | new | x | A1 | - | - | - | - | ADD |\n"
    doc.write_text(doc.read_text().replace("\n\nCensus notes:", "\n" + stale + "\nCensus notes:"))
    assert any(
        "Gone.flag is not in the census" in p
        for p in schemausage.problems(cfg, "v1", _rows(cfg), {"A1", "A2"})
    )
    schemausage.write(cfg, "v1", _rows(cfg))
    assert "Gone.flag" not in schemausage.doc_rows(doc)


def test_an_undeclared_schema_item_is_the_skeleton_s_problem(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    schemausage.take(cfg, "v1", {})
    rows = schemausage.doc_rows(cfg.skeleton.doc(cfg.census.document, "v1"))
    assert rows["Chunk"]["Verdict"] == schemausage.UNDECLARED
    found = schemausage.problems(cfg, "v1", _rows(cfg), {"A1", "A2"})
    assert any("item Chunk: undeclared" in p and skeleton.OWNED in p for p in found)


def test_the_census_reads_the_store_uri_from_the_env_file(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (cfg.repo / "deploy").mkdir()
    (cfg.repo / "deploy" / ".env").write_text("NEO4J_URI=bolt://localhost:1\nOTHER=x\n")
    cfg = dataclasses.replace(
        cfg, inventory=dataclasses.replace(cfg.inventory, env_file="deploy/.env")
    )
    env = inventory.store_env(cfg, {"NEO4J_URI": "localhost:7687"})  # no host: from the file
    assert env["NEO4J_URI"] == "bolt://localhost:1" and "OTHER" not in env
    none = dataclasses.replace(cfg, inventory=dataclasses.replace(cfg.inventory, env_file=""))
    _, note = schemausage.from_store(none, {})
    assert "NOT read" in note


def test_the_skeleton_check_refuses_undeclared_and_unread_items(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    row = skeleton.Row(
        1,
        "src/app/a.py",
        "keep",
        "def keep():",
        ("A1",),
        ("app.a:keep",),
        "sets Entity.status and HAS_ENTITY",
        "V09",
        reads=("Entity",),
        writes=("Entity.scroe",),
    )
    reader = dataclasses.replace(row, id="V10", note="", writes=(), reads=("Entity.name",))
    found = schemausage.skeleton_problems(cfg, "v1", [row, reader])
    assert any("names the stored item Entity.status" in p for p in found)
    assert any("names the stored item HAS_ENTITY" in p for p in found)
    unread = [p for p in found if "writes Entity.scroe" in p]
    assert unread and "closest: Entity." in unread[0]


def test_a_card_naming_a_plain_function_gives_no_top_caller(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg = dataclasses.replace(
        cfg, skeleton=dataclasses.replace(cfg.skeleton, entry_functions=("main",))
    )
    rows = _rows(cfg)
    text = (
        "A1: Counts are printed. (old code: pkg/store.py:save_entity L4, main L9)\n"
        "A2: Entities are found. (old code: tools/find.py:main L1)"
    )
    found = skeletonstage.top_caller_problems(cfg, rows, text)
    assert len(found) == 1 and "V01" in found[0] and "pkg/store.py:save_entity" in found[0]


def test_stats_count_kept_properties_per_label(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    schemausage.take(cfg, "v1", {})
    lines, totals, base = stats.label_table(cfg, "v1", None)
    table = {line.split(" | ")[0].strip("| "): line for line in lines if line.startswith("| ")}
    assert table["Entity"].endswith("| None |") and "Total" in table
    assert set(totals) == {"Node labels kept", "Relationship types kept", "Properties kept"}
    assert base == {}
