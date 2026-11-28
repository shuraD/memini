"""Owner fast path of doc-fix (F-orchestrator-100): the Planner checks, the tool applies at once."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from tools.orchestrator import config, docfix, moves, vprnd

ROOT = Path(__file__).resolve().parents[2]
OLD = "Graph-health KPIs include drift."
NEW = "Dirty ratio."
CARD = f"| A75 | {OLD} | done | GR-04 | merged |\n"
TABLE = f"| 75 | baseline | none | {OLD} | behaviour | `old.py` | R |\n"
VERS = f"| A75 | {OLD} | dev4 | done | GR-04 | merged |\n"


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    docs = tmp_path / "docs"
    (docs / "squads" / "graph").mkdir(parents=True)
    (docs / "capabilities").mkdir()
    (docs / "squads" / "graph" / "CARD.md").write_text("## IN: baseline\n" + CARD)
    (docs / "squads" / "graph" / "SPEC.md").write_text("A75: stats of one scope\n")
    (docs / "capabilities" / "VERSIONS.md").write_text(VERS)
    (docs / "capabilities" / "archrag.md").write_text(TABLE)
    base = config.load_config(
        ROOT,
        overrides={"state_dir": str(tmp_path / "state"), "cards_dir": str(docs / "squads")},
    )
    return replace(base, spec_dir=tmp_path / "no-specs")


def _files(cfg: config.Config) -> list[Path]:
    docs = cfg.cards_dir.parent
    return [
        cfg.cards_dir / "graph" / "CARD.md",
        docs / "capabilities" / "VERSIONS.md",
        docs / "capabilities" / "archrag.md",
    ]


def _plan(cfg: config.Config, sender: str, why: str = "SPEC L1 asks for less.") -> str:
    docfix.post(cfg, "GR-10", sender=sender, card="A75", text=NEW, why=why, evidence="SPEC L1")
    return docfix.review(cfg, moves.open_for(cfg, "planner")[0])


def _history(cfg: config.Config) -> list[Path]:
    return list(cfg.doc_fix_history.glob("A75-*")) if cfg.doc_fix_history.exists() else []


def test_owner_fix_is_applied_to_every_place_with_no_vp_rnd_move(cfg: config.Config) -> None:
    """Rule: an owner proposal is applied at once everywhere; vp-rnd gets no move."""
    assert cfg.owner_role
    answer = json.loads(_plan(cfg, cfg.owner_role, why="my words, no citation"))
    assert answer["approved"] is True
    assert moves.open_for(cfg, "vp-rnd") == []
    for path in _files(cfg):
        assert NEW in path.read_text()
        assert OLD not in path.read_text()


def test_owner_fix_is_backed_up_before_and_after_with_checksums(cfg: config.Config) -> None:
    """Rule: backed up like any approval: before/ old, after/ new, SHA256SUMS match."""
    olds = [p.read_text() for p in _files(cfg)]
    _plan(cfg, cfg.owner_role)
    (root,) = _history(cfg)
    for side, marker in (("before", OLD), ("after", NEW)):
        folder = root / side
        copies = [p for p in folder.iterdir() if p.name != "SHA256SUMS"]
        assert len(copies) == len(olds)
        assert all(marker in p.read_text() for p in copies)
        sums = dict(
            line.split("  ", 1)[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines()
        )
        assert set(sums) == {p.name for p in copies}
        for p in copies:
            assert sums[p.name] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert sorted(p.read_text() for p in (root / "before").iterdir() if p.name != "SHA256SUMS") == (
        sorted(olds)
    )


def test_card_in_no_document_is_refused_and_nothing_is_written(cfg: config.Config) -> None:
    """Rule: a card found in no document is refused, no file changes, no history folder."""
    docfix.post(cfg, "GR-10", sender=cfg.owner_role, card="A75", text=NEW, why="x")
    for path in (*_files(cfg), cfg.cards_dir / "graph" / "SPEC.md"):
        path.write_text("nothing here\n")
    snapshot = [p.read_text() for p in _files(cfg)]
    answer = json.loads(docfix.review(cfg, moves.open_for(cfg, "planner")[0]))
    assert answer["approved"] is False
    assert [p.read_text() for p in _files(cfg)] == snapshot
    assert _history(cfg) == []


def test_other_sender_is_forwarded_to_vp_rnd_and_nothing_applied(cfg: config.Config) -> None:
    """Rule: a squad proposal keeps the Planner -> vp-rnd path; the Planner writes nothing."""
    _plan(cfg, "dev4")
    assert len(moves.open_for(cfg, "vp-rnd")) == 1
    assert all(OLD in p.read_text() for p in _files(cfg))
    assert _history(cfg) == []


def test_vp_rnd_still_applies_a_light_fix(cfg: config.Config) -> None:
    """Rule: the shared apply_logged keeps vp-rnd's light fix applied everywhere and in sync."""
    _plan(cfg, "dev4")
    answer = json.loads(vprnd.review_doc(cfg, moves.open_for(cfg, "vp-rnd")[0]))
    assert answer["approved"] is True
    assert all(NEW in p.read_text() for p in _files(cfg))
    assert docfix.drift(cfg) == []


def test_owner_fix_can_set_the_how_it_works_cell_too(cfg: config.Config) -> None:
    """Rule (owner 2026-11-28, one source of truth): a decision changes the Version's details."""
    docfix.post(
        cfg, "GR-10", sender=cfg.owner_role, card="A75", text=NEW, why="my words",
        details="always two vectors",
    )  # fmt: skip
    answer = json.loads(docfix.review(cfg, moves.open_for(cfg, "planner")[0]))
    assert answer["approved"] is True
    row = (cfg.cards_dir.parent / "capabilities" / "archrag.md").read_text()
    assert "| always two vectors |" in row and "behaviour" not in row
