"""``schema-check <scope>`` holds the schema document to its census (owner 2026-11-23, item 4).

The item set equals the census list (no row dropped, merged or doubled); every New reader and
New writer cites a skeleton row that declares the item; What it is for is filled; Card cites a
card of the scope, a ticket or an open decision; the verdict is the machine's (KEEP, PROPOSE
REMOVE, PROPOSE REMOVE + LOST READER, ADD with a reader and a Closest note, WAITING <decision>)
and the summary counts are the computed ones.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_schema_census import SKELETON, _cfg
from tools.orchestrator import cli, config, schemausage, skeleton

KNOWN = {"A1", "A2", "T-9"}
READS_SCORE = SKELETON.replace(
    "| Entity.name, Entity.status |", "| Entity.name, Entity.status, Entity.score |"
) + (  # every schema file item is declared (an undeclared one is the skeleton's problem)
    "| V05 | src/app/link.py | link | def link(): | A1 | app.link:link | - | - "
    "| Chunk.id, Entity.id, HAS_ENTITY.order | x |\n"
)
CLOSEST = "Ranks answers. Closest: Entity.name, Entity.id, Chunk.id"


def _reviewed(tmp_path: Path) -> tuple[config.Config, list[skeleton.Row]]:
    """Take the census of a skeleton that reads its new item, fill every review cell, and let
    the machine write the verdicts and the summary."""
    cfg = _cfg(tmp_path)
    cfg.skeleton.doc("skeleton", "v1").write_text(READS_SCORE)
    rows, _ = skeleton.read(cfg.skeleton.doc("skeleton", "v1"))
    schemausage.take(cfg, "v1", {})
    _edit(cfg, lambda name, r: r.update({"What it is for": "Used.", "Card": "A1"}))
    _edit(
        cfg, lambda name, r: r.update({"Reader kind": "decides"}) if name == "Entity.name" else None
    )
    _edit(
        cfg, lambda name, r: r.update({"Card": "D-12"}) if name == "Entity.status=active" else None
    )
    _edit(
        cfg,
        lambda name, r: (
            r.update({"What it is for": CLOSEST, "Reader kind": "answers"})
            if name == "Entity.score"
            else None
        ),
    )
    schemausage.write(cfg, "v1", rows)
    return cfg, rows


def _edit(cfg: config.Config, change: object) -> None:
    """Apply ``change(name, row)`` to every row of the document's section (the machine's cells
    are not recomputed: a test edits like a person would)."""
    doc = cfg.skeleton.doc(cfg.census.document, "v1")
    rows = schemausage.doc_rows(doc)
    for name, row in rows.items():
        change(name, row)  # type: ignore[operator]
    kept = schemausage.load(cfg, "v1")
    assert kept is not None
    text = doc.read_text()
    head, _, rest = text.partition(schemausage.START)
    new = schemausage.section(list(rows.values()), kept[1])
    doc.write_text(head + new + rest.partition(schemausage.END)[2])


def _problems(cfg: config.Config, rows: list[skeleton.Row]) -> list[str]:
    return schemausage.problems(cfg, "v1", rows, KNOWN)


def test_a_reviewed_document_passes_with_the_machine_s_verdicts(tmp_path: Path) -> None:
    """Rule: decides/answers readers KEEP; an old reader with no new reader is LOST READER; no
    reader is PROPOSE REMOVE; a D-xx card is WAITING; an unknown item read by a row is ADD."""
    cfg, rows = _reviewed(tmp_path)
    assert _problems(cfg, rows) == []
    table = schemausage.doc_rows(cfg.skeleton.doc(cfg.census.document, "v1"))
    verdicts = {n: r["Verdict"] for n, r in table.items()}
    assert verdicts["Entity.name"] == "KEEP"
    assert verdicts["Entity.status"] == "PROPOSE REMOVE"  # its reader kind is not given
    assert verdicts["Legacy.flag"] == "PROPOSE REMOVE + LOST READER"
    assert verdicts["Entity.id"] == "PROPOSE REMOVE"  # written, never read
    assert verdicts["Entity.status=active"] == "WAITING D-12"
    assert verdicts["Entity.score"] == "ADD"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda n, r: r.update({"Item": "Chunk, Chunk.id"}) if n == "Chunk" else None,
            "one item per row",
        ),
        (
            lambda n, r: r.update({"Item": "Chunk.id"}) if n == "Chunk" else None,
            "item Chunk of the census has no row",
        ),
        (
            lambda n, r: r.update({"New reader": "V09 nothing"}) if n == "Chunk" else None,
            "V09 nothing is not a skeleton row",
        ),
        (
            lambda n, r: r.update({"New reader": "V01 save_entity"}) if n == "Chunk" else None,
            "V01 does not declare it",
        ),
        (
            lambda n, r: r.update({"New reader": "-"}) if n == "Entity.name" else None,
            "misses V04 find_entity",
        ),
        (
            lambda n, r: r.update({"What it is for": "-"}) if n == "Chunk" else None,
            "What it is for is empty",
        ),
        (lambda n, r: r.update({"Card": ""}) if n == "Chunk" else None, "item Chunk: no card"),
        (lambda n, r: r.update({"Card": "A99"}) if n == "Chunk" else None, "Card A99 is no card"),
        (lambda n, r: r.update({"Verdict": "KEEP"}) if n == "Chunk" else None, "the machine's is"),
        (
            lambda n, r: r.update({"What it is for": "New."}) if n == "Entity.score" else None,
            "'Closest:' note",
        ),
        (
            lambda n, r: r.update({"Reader kind": "maybe"}) if n == "Chunk" else None,
            "is not one of",
        ),
    ],
)
def test_each_rule_names_the_row_that_breaks_it(
    tmp_path: Path, change: object, expected: str
) -> None:
    """Rule: a dropped, merged or wrong row is a problem naming its item."""
    cfg, rows = _reviewed(tmp_path)
    _edit(cfg, change)
    found = _problems(cfg, rows)
    assert any(expected in p for p in found), found


def test_a_ticket_id_is_a_card_and_an_add_needs_a_reader(tmp_path: Path) -> None:
    """Rule: Card may cite a ticket id; an ADD that no skeleton row reads is refused."""
    cfg, rows = _reviewed(tmp_path)
    _edit(cfg, lambda n, r: r.update({"Card": "T-9"}))
    schemausage.write(cfg, "v1", rows)  # the WAITING row is no longer waiting
    assert _problems(cfg, rows) == []
    cfg.skeleton.doc("skeleton", "v1").write_text(SKELETON)
    no_reader, _ = skeleton.read(cfg.skeleton.doc("skeleton", "v1"))
    assert any("ADD needs a new reader" in p for p in _problems(cfg, no_reader))


def test_the_summary_must_equal_the_computed_counts(tmp_path: Path) -> None:
    """Rule: a summary count that differs from the rows' verdicts is refused."""
    cfg, rows = _reviewed(tmp_path)
    doc = cfg.skeleton.doc(cfg.census.document, "v1")
    doc.write_text(doc.read_text().replace("| ADD | 1 |", "| ADD | 2 |"))
    assert _problems(cfg, rows) == ["summary: ADD counts 2, the rows give 1"]


def test_the_command_and_a_missing_census(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: schema-check exits 1 with the problems; with no census it says to take one."""
    cfg, _ = _reviewed(tmp_path)
    versions = tmp_path / "VERSIONS.md"
    versions.write_text("# Versions\n\n## v1\n| A1 | Text. | dev | open | - | - |\n")
    over = {
        "version_file": str(versions),
        "repo": str(cfg.repo),
        "state_dir": str(cfg.state_dir),
        "skeleton": {"dir": str(cfg.skeleton.dir), "old_code": str(cfg.skeleton.old_code)},
        "schema_census": {"files": [str(p) for p in cfg.census.files]},
    }
    argv = ["schema-check", "v1", "--cards", "A1", "--config-json", json.dumps(over)]
    assert cli.main(argv) == 0
    assert "schema check v1: ok" in capsys.readouterr().out
    assert cli.main([*argv[:3], "A2", *argv[4:]]) == 1  # now A1 is no card of the scope
    assert "Card A1 is no card of the scope" in capsys.readouterr().out
    schemausage.path(cfg, "v1").unlink()
    assert schemausage.problems(cfg, "v1", [], KNOWN) == ["no census of v1: run schema-census v1"]
