"""Every skeleton row declares the stored items it reads and writes (owner 2026-11-23, item 1).

The full row form adds ``Reads`` and ``Writes`` after ``Used by``: comma separated stored items
(``Label``, ``Label.property``, ``REL_TYPE``, ``REL_TYPE.property``), ``-`` for none. When the
stage runs separate steps after the skeleton (``[skeleton] steps``), the check refuses a row
without them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_stage import GOOD, VERSIONS
from tools.orchestrator import config, skeleton, skeletonstage

HEAD_RW = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)
TOP = "memini.mod:load_schema"
RW_GOOD = (
    HEAD_RW + f"| F1 | src/memini/mod.py | load_schema | def load_schema(): | A1, A2 | {TOP} | - "
    "| Entity, Entity.name | - | - |\n"
    + f"| F2 | src/memini/new.py | save | def save(x: int) -> int: | A3 | {TOP} | F1 "
    "| - | Entity.name, HAS_CHUNK.order | - |\n"
)


def _rows(tmp_path: Path, text: str) -> list[skeleton.Row]:
    doc = tmp_path / "skeleton.md"
    doc.write_text(text)
    rows, bad = skeleton.read(doc)
    assert bad == []
    return rows


def test_a_full_row_carries_its_reads_and_writes(tmp_path: Path) -> None:
    """Rule: Reads and Writes are read as item lists; '-' is none and still declares them."""
    f1, f2 = _rows(tmp_path, RW_GOOD)
    assert (f1.reads, f1.writes, f1.rw) == (("Entity", "Entity.name"), (), True)
    assert (f2.reads, f2.writes, f2.used_by) == ((), ("Entity.name", "HAS_CHUNK.order"), ("F1",))
    assert f2.note == "" and f2.id == "F2"
    assert skeleton.rw_problems([f1, f2]) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (GOOD, "no Reads and Writes columns"),
        (RW_GOOD.replace("| Entity, Entity.name | - |", "|  | - |"), "no Reads and Writes"),
        (RW_GOOD.replace("Entity, Entity.name", "Entity and Chunk"), "is not one stored item"),
    ],
)
def test_a_row_without_its_reads_and_writes_is_refused(
    tmp_path: Path, text: str, expected: str
) -> None:
    """Rule: a row lacking the columns, with an empty cell, or with a cell that is not a list
    of single stored items is refused, naming its line and row."""
    found = skeleton.rw_problems(_rows(tmp_path, text))
    assert found
    assert all(p.startswith("line ") for p in found)
    assert any(expected in p for p in found)


@pytest.mark.parametrize(
    ("steps", "text", "refused"),
    [
        ([], GOOD, False),
        (["schema-census"], GOOD, True),
        (["schema-census"], RW_GOOD, False),
    ],
)
def test_the_stage_check_refuses_missing_columns_once_steps_are_configured(
    enqueue_cfg: config.Config,  # noqa: F811
    steps: list[str],
    text: str,
    refused: bool,
) -> None:
    """Rule: with separate steps configured the stage check refuses a row without Reads and
    Writes; with none (one run writes every document) the row form is unchanged."""
    enqueue_cfg.version_file.write_text(VERSIONS)
    over = {
        "cards_dir": str(enqueue_cfg.cards_dir),
        "state_dir": str(enqueue_cfg.state_dir),
        "skeleton": {"steps": steps},
    }
    cfg = config.load_config(enqueue_cfg.repo, overrides=json.loads(json.dumps(over)))
    sk = cfg.skeleton
    sk.dir.mkdir(parents=True, exist_ok=True)
    for kind in sk.documents:
        sk.doc(kind, "baseline").write_text(text if kind == "skeleton" else "# doc\n")
    problems = skeletonstage.check(cfg, "baseline", [])[2]
    rw = [p for p in problems if "Reads and Writes" in p]
    assert bool(rw) is refused
    assert len(rw) == (2 if refused else 0)
