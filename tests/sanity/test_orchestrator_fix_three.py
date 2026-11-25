"""Regression tests of B-orchestrator-010, -011 and -012 (skeleton findings, cancel, doc fix).

No network and no store: the agent run and the model call are stubs.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_stage import STEPS_GOOD, Stage
from tools.orchestrator import config, docfix, moves, planner, skeletonstage
from tools.orchestrator.executor import Result

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip every GIT_* variable (a hook sets them) so the fixtures' git calls stay in tmp."""
    for name in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(name)


def test_findings_past_1500_characters_reach_the_author_in_full(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-orchestrator-010: 12 findings of 200 characters all reach the author's move and result."""
    s = Stage(enqueue_cfg, monkeypatch, STEPS_GOOD)
    assert s.cli("skeleton-draft", "baseline") == 0
    assert s.serve("architect") == 1
    (review,) = moves.open_for(s.cfg, "vp-rnd")
    findings = [f"finding {n:02d} " + "x" * 188 for n in range(12)]
    answer = json.dumps({"verdict": "changes", "findings": findings})
    monkeypatch.setattr(planner, "_ask", lambda *_: answer)
    result = skeletonstage.review(s.cfg, review)
    (back,) = moves.open_for(s.cfg, "architect")
    for f in findings:
        assert f in back["text"]
        assert f in result


class _Cancelling(Stage):
    """A stage whose agent run cancels the skeleton move while it is in flight."""

    code = 0
    cancel = False

    def run(self, argv, **kw):  # type: ignore[no-untyped-def]
        super().run(argv, **kw)
        if self.cancel:
            (move,) = moves.open_for(self.cfg, "architect")
            moves.cancel(self.cfg, move["id"], "owner", "owner")
        return Result(self.code, "done", "")


def test_a_cancelled_skeleton_move_stops_its_handler_after_the_run(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-orchestrator-011a: cancelled during the agent run: no skeleton_drafted, no steps run, no
    review move, and the cancel stays."""
    s = _Cancelling(enqueue_cfg, monkeypatch, STEPS_GOOD)
    s.cancel = True
    assert s.cli("skeleton-draft", "baseline") == 0
    s.serve("architect")
    assert len(s.agent_prompts) == 1
    assert s.rows("skeleton_drafted") == []
    assert s.rows("skeleton_step") == []
    assert s.open("vp-rnd") == []
    assert s.open("architect") == []
    task = skeletonstage.task("baseline")
    kind = skeletonstage.KIND
    assert [m["status"] for m in moves.for_task(s.cfg, task, kind)] == ["cancelled"]


def test_an_agent_run_that_exits_non_zero_is_not_a_drafted_round(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-orchestrator-011b: a non-zero exit records no drafted round and sends no review."""
    s = _Cancelling(enqueue_cfg, monkeypatch, STEPS_GOOD)
    s.code = 1
    assert s.cli("skeleton-draft", "baseline") == 0
    s.serve("architect")
    assert all(r["details"]["problems"] for r in s.rows("skeleton_drafted"))
    assert s.open("vp-rnd") == []
    assert s.rows("skeleton_step") == []


HEADER = "| # | capability | how it works | evidence | graph writes | version | registry id |\n"
ROW = "| 7 | OLD TEXT | works | `old.py` | writes | baseline | R7 |\n"


def test_the_doc_fix_writes_the_card_and_evidence_into_the_named_columns(tmp_path: Path) -> None:
    """B-orchestrator-012: text goes to the `capability` column, evidence to `evidence`, and every
    other cell of the row stays."""
    docs = tmp_path / "docs"
    (docs / "capabilities").mkdir(parents=True)
    (docs / "squads" / "ing").mkdir(parents=True)
    (docs / "squads" / "ing" / "CARD.md").write_text("| I7 | OLD TEXT | dev | open | - | - |\n")
    (docs / "capabilities" / "VERSIONS.md").write_text("| I7 | OLD TEXT | dev | open | - | - |\n")
    table = docs / "capabilities" / "ingestion.md"
    table.write_text(HEADER + "|---|---|---|---|---|---|---|\n" + ROW)
    base = config.load_config(
        ROOT,
        overrides={"state_dir": str(tmp_path / "state"), "cards_dir": str(docs / "squads")},
    )
    cfg = replace(base, spec_dir=tmp_path / "no-specs")
    docfix.apply(cfg, "I7", "NEW TEXT", "SPEC L9")
    lines = table.read_text().splitlines()
    assert lines[0] + "\n" == HEADER
    cells = [c.strip() for c in lines[2].strip().strip("|").split("|")]
    assert cells == ["7", "NEW TEXT", "works", "`SPEC L9`", "writes", "baseline", "R7"]
