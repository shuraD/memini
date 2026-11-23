"""With ``[skeleton] auto_steps = false`` the owner runs the steps after the skeleton one by one.

Owner 2026-11-23: once the skeleton passes its check the stage starts no later step; it logs
which step waits and goes on to the review as if no later step were configured. Each step
command runs that one step on the current documents, prints its check (problem count and the
problems) and exits non-zero when the check fails; none chains into the next step.
Only the agent runs and the
reviewer's model call are replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_steps_flow import STEPS, Flow
from tools.orchestrator import cli, config, moves, planner, schemausage, skeletonstage


def _flow(base: config.Config, monkeypatch: pytest.MonkeyPatch, *, auto: bool) -> Flow:
    """Return the step flow of the frozen tests with ``auto_steps`` set to ``auto``."""
    f = Flow(base, monkeypatch)
    f.over["skeleton"] = {**f.over["skeleton"], "auto_steps": auto}
    f.cfg = config.load_config(f.cfg.repo, overrides=f.over)
    return f


def test_auto_steps_is_on_by_default_and_a_config_file_turns_it_off(tmp_path: Path) -> None:
    """Rule: the code default and the shipped config keep today's automatic steps (the frozen
    stage tests pin them); a config file with ``auto_steps = false`` runs them by hand; a value
    that is not a boolean is refused."""
    assert config.Skeleton().auto_steps is True
    assert config.load_config(tmp_path, env={}).skeleton.auto_steps is True
    own = tmp_path / "own.toml"
    own.write_text("[skeleton]\nauto_steps = false\n")
    assert config.load_config(tmp_path, config_file=own, env={}).skeleton.auto_steps is False
    with pytest.raises(config.ConfigError, match="auto_steps"):
        config.load_config(tmp_path, overrides={"skeleton": {"auto_steps": "no"}}, env={})


def test_without_auto_steps_the_stage_stops_after_the_skeleton(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: the draft runs the skeleton alone; no later step runs; an ops row names the step
    that waits; the reviewer gets the move and judges the skeleton without the later documents."""
    f = _flow(enqueue_cfg, monkeypatch, auto=False)
    f.draft()
    assert f.runs == ["SKELETON"]
    assert f.rows("skeleton_step") == []
    (waiting,) = f.rows("skeleton_step_waiting")
    assert waiting["details"]["next"] == STEPS[0]
    assert STEPS[0] in waiting["reason"]
    assert not schemausage.path(f.cfg, "baseline").exists()
    assert not f.cfg.skeleton.doc("schema", "baseline").exists()
    (move,) = moves.open_for(f.cfg, "vp-rnd")
    assert (move["kind"], move["from"]) == (skeletonstage.REVIEW, "architect")
    monkeypatch.setattr(planner, "_ask", lambda *_: '{"verdict": "ok", "findings": []}')
    assert skeletonstage.review(f.cfg, move) == "ok"


def test_each_step_command_runs_its_step_alone_and_prints_its_check(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule: schema-census, schema-review, library-review, reuse-review each run one step (one
    run at most), print '<step> <scope>: check ok' or '<n> problems' with the problems, and exit
    1 while the check fails (the census alone leaves the review's cells empty)."""
    f = _flow(enqueue_cfg, monkeypatch, auto=False)
    f.draft()
    argv = ["--config-json", json.dumps(f.over)]
    capsys.readouterr()
    assert cli.main(["schema-census", "baseline", *argv]) == 1
    out = capsys.readouterr().out
    assert "schema census baseline:" in out
    assert f"written: {f.cfg.skeleton.doc('schema', 'baseline')}" in out
    assert "schema-census baseline: " in out and " problems" in out
    assert "What it is for is empty" in out
    assert f.runs == ["SKELETON"]
    for step, run in zip(STEPS[1:], ["SCHEMA", "LIBRARY", "REUSE"], strict=True):
        assert cli.main([step, "baseline", *argv]) == 0
        assert f"{step} baseline: check ok" in capsys.readouterr().out
        assert f.runs[-1] == run
    assert f.runs == ["SKELETON", "SCHEMA", "LIBRARY", "REUSE"]
    assert [r["details"]["step"] for r in f.rows("skeleton_step")] == STEPS
    assert skeletonstage.check(f.cfg, "baseline", [])[2] == []


@pytest.mark.parametrize(
    ("step", "missing"),
    [("schema-review", "schema-census"), ("library-review", "schema-review")],
)
def test_a_step_command_refuses_while_the_previous_step_is_not_done(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    step: str,
    missing: str,
) -> None:
    """Rule: a step runs by hand only once the previous step is done (its document written and
    its check passed when it last ran; the census is done once taken, as its document is the
    schema review's); otherwise one line names the missing step and its command, exit 2, and
    no run starts."""
    f = _flow(enqueue_cfg, monkeypatch, auto=False)
    f.draft()
    argv = ["--config-json", json.dumps(f.over)]
    if missing == "schema-review":
        assert cli.main(["schema-census", "baseline", *argv]) == 1
    capsys.readouterr()
    assert cli.main([step, "baseline", *argv]) == 2
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert f"{missing} is not done" in out[0] and f"`{missing} baseline`" in out[0]
    assert f.runs == ["SKELETON"]


@pytest.mark.parametrize(("auto", "steps", "runs"), [(False, "all", 4), (True, "one", 1)])
def test_skeleton_draft_steps_chooses_the_mode_for_one_run(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    auto: bool,
    steps: str,
    runs: int,
) -> None:
    """Rule: skeleton-draft --steps all runs the whole chain (the stats summary then shows every
    step done), --steps one stops after the skeleton, whatever the config says."""
    f = _flow(enqueue_cfg, monkeypatch, auto=auto)
    argv = ["--steps", steps, "--config-json", json.dumps(f.over)]
    assert cli.main(["skeleton-draft", "baseline", *argv]) == 0
    assert moves.serve(f.cfg, "architect", cli.HANDLERS["architect"], once=True) == 1
    assert len(f.runs) == runs
    (move,) = moves.open_for(f.cfg, "vp-rnd")
    monkeypatch.setattr(planner, "_ask", lambda *_: '{"verdict": "ok", "findings": []}')
    assert skeletonstage.review(f.cfg, move) == "ok"
    stats = (f.cfg.skeleton.dir / "STATS-baseline.md").read_text()
    assert ("| Step reuse-review | done, 0 problems |" in stats) is (steps == "all")
