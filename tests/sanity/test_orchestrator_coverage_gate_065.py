"""B-orchestrator-065, owner 2026-11-29: "when the ticket will be created it should be validated
against Version that version was covered as expected as a gate"."""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.orchestrator import config, enqueue, skeleton, split

ROOT = Path(__file__).resolve().parents[2]
ROW = skeleton.Row(1, "src/a.py", "ingest_units", "()", ("A1",), (), "", id="U1")
LINE = split.Line(1, "f", "ingestion", "T-1", ("U1",), ("A1", "A2"), ())
TEXT = "Context: c. Build ingest_units. Serves A1, A2. Acceptance: a. Done: d."


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> config.Config:
    cfg = config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "s")}, env={})
    monkeypatch.setattr(split, "_approved_splits", lambda _c: [(tmp_path / "sk.md", [LINE])])
    monkeypatch.setattr(skeleton, "read", lambda _p: ([ROW], []))
    cards = {
        "A1": enqueue.Card("A1", "x", "s"),
        "A2": enqueue.Card("A2", "x", "s"),
        "A3": enqueue.Card("A3", "x", "s"),
        "A4": enqueue.Card("A4", "x", "s", done=True),
    }
    monkeypatch.setattr(enqueue, "cards", lambda _c: cards)
    return cfg


def _found(cfg: config.Config, ticket: str, text: str) -> list[str]:
    known = enqueue.cards(cfg)
    return enqueue._split_row_problems(cfg, enqueue.Ticket(ticket, "m.py", (), "", text), known)


def test_a_ticket_dropping_a_card_id_is_refused(cfg: config.Config) -> None:
    found = _found(cfg, "T-1", TEXT.replace(" A2", ""))
    assert found == ["the ticket drops card lines of its split row: A2"]


def test_a_ticket_dropping_a_function_is_refused(cfg: config.Config) -> None:
    found = _found(cfg, "T-1", TEXT.replace("ingest_units", "something"))
    assert found == ["the ticket drops functions of its split row: ingest_units"]


def test_a_matching_ticket_passes_this_rule(cfg: config.Config) -> None:
    assert _found(cfg, "T-1", TEXT) == []


def test_a_ticket_with_no_split_row_is_not_checked(cfg: config.Config) -> None:
    assert _found(cfg, "T-1x1", "Context: nothing of the row.") == []


def test_an_uncovered_version_line_is_reported(cfg: config.Config) -> None:
    # A3 is not done and no row serves it; A4 is done: no ticket needed
    assert split.coverage_problems(cfg, "v", [LINE]) == [
        "Version line A3 has no ticket in the split"
    ]
