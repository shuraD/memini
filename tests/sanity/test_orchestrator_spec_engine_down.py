"""The spec stage tells an engine that did not run from a spec agent that wrote nothing.

B-orchestrator-039: 37 spec-stage tickets were rejected "no hidden test file written; no SPEC.md
written" while every one of their agent logs shows the usage limit (exit 1, cost 0); each
rejection also sent the planner a dispute. Owner 2026-11-27: "all failed issue shoudl be
investigated". The fake engine of tests/gates; nothing under test is mocked.
"""

# ruff: noqa: F811
from __future__ import annotations

import json
from typing import Any

import pytest
from tests.gates.test_orchestrator_stages import (  # noqa: F401  (env is a fixture)
    ID,
    _cfg,
    _enqueue,
    _line,
    env,
)
from tools.orchestrator import moves, pause, specstage, stages


def test_an_engine_that_did_not_run_waits_on_the_tool_not_rejected(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit 1 with no answer: it waits (the pipeline pauses), a tool move, no retry, no dispute.

    Owner 2026-11-27: a usage limit pauses everything until its reset; no attempt is used.
    """
    cfg = _cfg(env)
    _enqueue(cfg, _line(env))
    path = env["tmp"] / "plan.json"
    path.write_text(json.dumps({"qa": [{"exit": 1, "stdout": "You've hit your limit"}]}))
    monkeypatch.setenv("FAKE_PLAN", str(path))
    assert specstage.run(cfg, cfg.stages[0], ID) == 1
    assert stages.StageState(cfg, "spec").status(ID) == pause.WAITING
    assert pause.paused(cfg, cfg.stages[0].queue.name)["cause"] == "engine:down"
    assert {m["task"] for m in moves.open_for(cfg, "devops") if m["kind"] == "tool"} == {ID}
    assert not [m for m in moves.open_for(cfg, "planner") if m["kind"] == "dispute"]
    assert not (env["tmp"] / "log" / "qa-2.txt").exists()  # no second attempt
