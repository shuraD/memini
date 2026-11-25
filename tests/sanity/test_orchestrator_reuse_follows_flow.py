"""The reuse review follows the flow-merge document (owner 2026-11-24): a finding never joins two
steps the document keeps apart in ``| Steps | Why not |``. Pure: documents in a temporary folder.
"""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import flowmerge, reviewdocs, skeleton

FLOW = (
    "| Flow | Step | Functionality | Does | Reads | Writes |\n"
    "|---|---|---|---|---|---|\n"
    "| ingest-file | S1 | A1 | reads: path -> text | - | - |\n"
    "| ingest-url | S3 | A3 | fetches: url -> html | - | - |\n"
    "\n| Steps | Why not |\n|---|---|\n| S1, S3 | a file is no URL |\n"
)
HEAD = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
ROWS = (
    HEAD + "| F1 | src/app/cli.py | run | def run(): | A1 | app.cli:run | - | step S1; reads |\n"
    "| F2 | src/app/web.py | get | def get(): | A3 | app.cli:run | - | step S3; fetches |\n"
    "| F3 | src/app/core.py | key | def key(): | - | app.cli:run | F1 | a helper |\n"
    "| F4 | src/app/core.py | out | def out(): | A1 | app.cli:run | - | step S1; writes |\n"
)
REVIEW = (
    "| Finding | Pass | Rows | Why the same | Proposed function | Lines saved | Sure |\n"
    "|---|---|---|---|---|---|---|\n"
    "| R1 | 1 | F1, F2 | both read | read_any | 10 | yes |\n"
    "| R2 | 1 | F1 F4 | both read | read_any | 5 | yes |\n"
)


def _rows(tmp_path: Path) -> list[skeleton.Row]:
    doc = tmp_path / "SKELETON.md"
    doc.write_text(ROWS)
    rows, bad = skeleton.read(doc)
    assert bad == []
    return rows


def _problems(tmp_path: Path, found: list[tuple[str, list[str]]]) -> list[str]:
    flow = tmp_path / "FLOW.md"
    flow.write_text(FLOW)
    return flowmerge.reuse_problems(flow, found, _rows(tmp_path))


def test_a_finding_joining_two_kept_apart_steps_is_refused(tmp_path: Path) -> None:
    """Rule: a finding whose rows implement two steps of one Not merged row is refused, and the
    message names the finding and both steps."""
    got = _problems(tmp_path, [("R1", ["F1", "F2"])])
    assert len(got) == 1
    assert "finding R1" in got[0]
    assert "S1, S3" in got[0]


def test_a_finding_not_joining_kept_apart_steps_passes(tmp_path: Path) -> None:
    """Rule: a finding passes when its rows implement one step of a kept-apart pair, steps not
    kept apart, or are helpers with no step Note."""
    assert _problems(tmp_path, [("R1", ["F1", "F4"])]) == []  # same step twice: not a pair
    assert _problems(tmp_path, [("R2", ["F1"])]) == []  # one of the pair
    assert _problems(tmp_path, [("R3", ["F1", "F3"])]) == []  # helper without a step
    assert _problems(tmp_path, [("R4", ["F9", "F2"])]) == []  # unknown row id


def test_a_missing_flow_merge_document_gives_no_problem(tmp_path: Path) -> None:
    """Rule: without a flow-merge document the reuse review has nothing to follow."""
    got = flowmerge.reuse_problems(tmp_path / "none.md", [("R1", ["F1", "F2"])], _rows(tmp_path))
    assert got == []


def test_findings_returns_each_finding_with_its_row_ids(tmp_path: Path) -> None:
    """Rule: reviewdocs.findings lists every finding of the Findings table with its Rows cell
    split into row ids (comma or space separated); no document: none."""
    doc = tmp_path / "REUSE.md"
    doc.write_text(REVIEW)
    assert reviewdocs.findings(doc) == [("R1", ["F1", "F2"]), ("R2", ["F1", "F4"])]
    assert reviewdocs.findings(tmp_path / "none.md") == []
