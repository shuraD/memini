"""Skeleton-stage fixes, third round (coordinator 2026-11-24): one sanity test per rule.

- an old label or type of ``[schema_census] renames`` (RELATES, TAGGED, Label) gets its new
  name, also when the new name is a property; a skeleton item under an old name is refused;
- the old-code scan reads no name inside a quoted Cypher string ('tombstone: deleted');
- card evidence counts only its cited lines, and the capability file's abbreviations
  (``E:query``) are written out as their files;
- the Note check skips allowed values and, in a row that stores nothing, bare type names;
- an old interface is needed when the scope's evidence cites the function that serves it;
- skeleton-stats groups top callers by their file, counts a reference written by hand exactly,
  and lists every item with a lost reader.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from tests.gates.test_orchestrator_old_interfaces import _cfg as interfaces_cfg
from tests.gates.test_orchestrator_schema_census import _cfg
from tests.gates.test_orchestrator_skeleton_old_code import HEAD
from tools.orchestrator import config, cypherscan, enqueue, schemausage, skeleton, skeletonstage
from tools.orchestrator import skeletonstats as stats


def _row(note: str, reads: tuple[str, ...] = (), writes: tuple[str, ...] = ()) -> skeleton.Row:
    return skeleton.Row(
        1, "src/app/a.py", "f", "def f():", ("A1",), ("app.a:f",), note, "V09", (), reads, writes
    )


def test_old_names_are_renamed_and_refused_in_the_skeleton(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    renames = cfg.census.renames
    assert cypherscan.rename("RELATES.type", renames) == "RELATED_TO.type"
    assert cypherscan.rename("Label.name", renames) == "Artifact.labels"
    assert cypherscan.rename("TAGGED", renames) == "Artifact.labels"
    found = schemausage.skeleton_problems(cfg, "v1", [_row("x", writes=("RELATES.origin",))])
    assert any("RELATES.origin" in p and "RELATED_TO.origin" in p for p in found)


def test_the_scan_reads_no_name_inside_a_quoted_string(tmp_path: Path) -> None:
    c = _cfg(tmp_path).census
    query = "MATCH (m:Entity {id: $id}) SET m.content = '[tombstone: deleted, original]'"
    named = {item for item, _, _ in cypherscan.scan_text(query, c.writer_clauses, c.reader_clauses)}
    assert "Entity.content" in named and "deleted" not in named


def test_cited_evidence_counts_only_its_lines() -> None:
    files = cypherscan.cited("A1: x. (old code: pkg/s.py L5-6, run L20-30; pkg/s.py:keep)")
    assert cypherscan.in_scope("pkg/s.py:5 <module>", files)
    assert not cypherscan.in_scope("pkg/s.py:8 other", files)
    assert cypherscan.in_scope("pkg/s.py:25 C.run", files)
    assert not cypherscan.in_scope("pkg/s.py:40 C.run", files)
    assert cypherscan.in_scope("pkg/s.py:99 keep", files)


def test_card_evidence_writes_out_the_abbreviations(tmp_path: Path) -> None:
    caps = tmp_path / "capabilities"
    caps.mkdir()
    (caps / "query.md").write_text(
        "Abbreviations:\n- `E` = `src/q/engine.py` (class Engine)\n- `P/` = `config/prompts/`\n\n"
        "| # | Capability | Version | Id | How | Evidence | Reads |\n"
        "|---|---|---|---|---|---|---|\n"
        "| 1 | Asks. | baseline | none | x | E:query L5-9; P/ask.txt; main:E query | none |\n"
    )
    repo = tmp_path / "r"
    repo.mkdir()
    over = {"cards_dir": str(tmp_path / "cards"), "state_dir": str(tmp_path / "state")}
    cfg = config.load_config(repo, overrides=over)
    assert enqueue.evidence(cfg, "Q1") == (
        "src/q/engine.py:query L5-9; config/prompts/ask.txt; main:E query"
    )


def test_the_note_check_skips_values_and_prose_type_names(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    pure = _row("drops the deleted ones; HAS_ENTITY pairs in the result; sets Entity.name")
    found = schemausage.skeleton_problems(cfg, "v1", [pure])
    assert [p for p in found if "names the stored item" in p] == [
        f"line 1 {pure.label}: the Note names the stored item Entity.name, which its Reads and "
        "Writes do not list"
    ]
    store = _row("links HAS_ENTITY", reads=("Entity.id",))
    assert any("HAS_ENTITY" in p for p in schemausage.skeleton_problems(cfg, "v1", [store]))


def test_an_old_interface_whose_function_is_cited_is_needed(tmp_path: Path) -> None:
    cfg, _ = interfaces_cfg(tmp_path)
    doc = tmp_path / "skeleton.md"
    doc.write_text(
        HEAD + "| C1 | src/app/cli.py | main | def main(): | A1 | app.cli:main | - | x |\n"
    )
    rows, _ = skeleton.read(doc)
    text = "A1: Units are added. (old code: mcp_server_old/server.py:add L7-8)"
    found = skeletonstage.old_command_problems(cfg, doc, rows, text)
    assert [p.split()[2] for p in found] == ["old_add"]


def test_stats_group_top_callers_by_file_and_count_a_reference_exactly(tmp_path: Path) -> None:
    cfg, _ = interfaces_cfg(tmp_path)
    ref = tmp_path / "ref"
    ref.mkdir()
    sk = "".join(
        f"| {i} | {f} | {n} | def {n}(): | A1 | {Path(f).stem}:{n} | - | x |\n"
        for i, f, n in (
            ("S1", "src/srv.py", "old_add"),
            ("S2", "src/srv.py", "main"),
            ("C1", "src/c.py", "mem"),
            ("C2", "src/c.py", "x_mem"),
            ("C3", "src/c.py", "add"),
        )
    )
    (ref / "SKELETON-v1.md").write_text(HEAD + sk)
    head = f"| {' | '.join(stats.OLD_SCHEMA)} | Verdict |\n|---|---|---|---|---|---|\n"
    cells = (
        ("`Entity`", "KEEP"),
        ("`Community`", "KEEP"),
        ("`Entity.a`", "KEEP"),
        ("`Entity.b`", "ADD-READER"),
        ("`Entity.c`", "REMOVE (unused)"),
        ("`HAS.w`", "ADD (A1)"),
        ("The run id on `Entity` and `Community`", "ADD (A2)"),
    )
    rows = "".join(f"| {item} | x | y | z | e | {v} |\n" for item, v in cells)
    (ref / "SCHEMA-USAGE-v1.md").write_text(head + rows)
    (ref / "LIBRARY-USAGE-v1.md").write_text(
        f"| {' | '.join(stats.OLD_LIBRARY)} | Lines saved |\n|---|---|---|---|---|\n"
        "| `a`, `b` (2) | x | y | KEEP | 0 |\n| `c` | x | y | USE: z | about 4 |\n"
    )
    got = stats.counts(cfg, ref, "v1", skeletonstage.VERDICT)
    assert (got["Top callers serving MCP"], got["Top callers serving other"]) == (2, 3)
    assert (got["Library functions reviewed"], got["Library verdict KEEP"]) == (3, 2)
    lines, _, base = stats.label_table(cfg, "v1", ref)
    assert base["Properties kept"] == 5
    totals = {line.split(" | ")[0]: line.rsplit(" | ", 1)[1] for line in lines if "Total" in line}
    assert (totals["| Total node labels"], totals["| Total relationship types"]) == ("4 |", "1 |")


def test_stats_list_every_item_with_a_lost_reader(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg = dataclasses.replace(cfg, census=dataclasses.replace(cfg.census, group_old_only=0))
    schemausage.take(cfg, "v1", {})
    text = stats.write(cfg, "v1", [], skeletonstage.VERDICT).read_text()
    lost = [line for line in text.splitlines() if line.startswith("| Entity.rank |")]
    assert lost and "pkg/store.py:Finder.find" in lost[0]
    assert "no skeleton row reads or writes it" in lost[0]
