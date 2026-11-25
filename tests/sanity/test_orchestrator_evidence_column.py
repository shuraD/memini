"""B-orchestrator-014: enqueue.evidence reads the evidence column found by header name."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tools.orchestrator import config, enqueue

ROOT = Path(__file__).resolve().parents[2]
HEADER = "| # | capability | how it works | evidence | graph writes | version | registry id |\n"


def test_evidence_is_the_cell_under_the_evidence_header(tmp_path: Path) -> None:
    """Rule: an ingestion-shaped table (evidence in the 4th column) gives its evidence cell,
    not the cell at a fixed index."""
    docs = tmp_path / "docs"
    (docs / "capabilities").mkdir(parents=True)
    row = "| 7 | text | works | `old.py:12` | writes | baseline | R7 |\n"
    (docs / "capabilities" / "ingestion.md").write_text(
        HEADER + "|---|---|---|---|---|---|---|\n" + row
    )
    base = config.load_config(ROOT, overrides={"cards_dir": str(docs / "squads")})
    cfg = replace(base, spec_dir=tmp_path / "no-specs")
    assert enqueue.evidence(cfg, "I7") == "old.py:12"
