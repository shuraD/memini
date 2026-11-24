"""``[skeleton] pre_steps``: the flow-merge step runs before the skeleton draft (owner 2026-11-24).

The draft move first runs each pre-step whose document is missing or written from older prompts,
then the skeleton and the later steps. With ``--steps one`` the draft waits for the pre-step,
which runs alone as its own command. Only the agent runs are replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_steps_flow import STEPS, Flow
from tools.orchestrator import cli, config, moves

PRE = {
    "pre_steps": ["flow-merge"],
    "documents": {"flow": "FLOW-MERGE-{scope}.md"},
    "step": {"flow-merge": {"document": "flow", "prompt": "architect_flow_merge", "check": "flow"}},
}


def _flow(base: config.Config, monkeypatch: pytest.MonkeyPatch) -> Flow:
    f = Flow(base, monkeypatch)
    f.over["skeleton"] = {"steps": STEPS, **PRE}
    f.cfg = config.load_config(Path(f.over["repo"]), overrides=f.over)
    return f


def test_the_pre_step_runs_before_the_skeleton_draft(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: flow-merge runs first, then the skeleton and the later steps; a current flow-merge
    document is not written again by the next draft."""
    f = _flow(enqueue_cfg, monkeypatch)
    f.draft()
    assert f.runs == ["FLOW", "SKELETON", "SCHEMA", "LIBRARY", "REUSE"]
    assert [r["details"]["step"] for r in f.rows("skeleton_step")] == ["flow-merge", *STEPS]
    f.draft()
    assert f.runs.count("FLOW") == 1


def test_with_steps_one_the_draft_waits_and_the_pre_step_runs_alone(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: with --steps one a missing pre-step document stops the draft; the pre-step's own
    command runs it alone."""
    f = _flow(enqueue_cfg, monkeypatch)
    argv = ["--config-json", json.dumps(f.over)]
    assert cli.main(["skeleton-draft", "baseline", "--steps", "one", *argv]) == 0
    assert moves.serve(f.cfg, "architect", cli.HANDLERS["architect"], once=True) == 1
    assert f.runs == []
    assert f.rows("skeleton_step_waiting")[-1]["details"]["next"] == "flow-merge"
    assert cli.main(["flow-merge", "baseline", *argv]) == 0
    assert f.runs == ["FLOW"]
