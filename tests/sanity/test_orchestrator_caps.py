"""Protection against agents rerun for ever (B-orchestrator-055).

Owner 2026-11-28: "agent reru non stop and fail again and agai sice u fixed but u are not it is a
problme add the protection".
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tools.orchestrator import config, pause, planner

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    base = config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "state")}, env={})
    caps = replace(
        base.pause, max_ticket_usd_total=10.0, step_day_usd={"default": 5.0, "drift": 1.0}
    )
    return replace(base, pause=caps)


def test_the_lifetime_ticket_cap_survives_a_release(cfg: config.Config) -> None:
    run_dir = cfg.state_dir / "runs" / "T-1"
    run_dir.mkdir(parents=True)
    (run_dir / "costs.tsv").write_text("01\tcoder\tclaude\t6.0\n02\tcoder\tclaude\t4.5\n")
    pause.reset_cap(cfg, run_dir)  # a release restarts the per-release caps
    found = pause.over_cap(cfg, run_dir)
    assert found and "over all its runs" in found and "ticket cap reached" in found


def test_a_move_step_stops_at_its_day_cap_and_runs_nothing(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    moves_dir = cfg.state_dir / "runs" / "moves"
    moves_dir.mkdir(parents=True)
    (moves_dir / "costs.tsv").write_text(
        "2026-11-28T10:00:00\tdrift\tclaude\t0.7\tm\n2026-11-28T11:00:00\tdrift\tclaude\t0.4\tm\n"
        "2026-11-27T11:00:00\tplanner\tclaude\t9.0\tm\n"
    )
    assert pause.step_capped(cfg, "drift", "2026-11-28")  # $1.10 of $1.00
    assert pause.step_capped(cfg, "planner", "2026-11-28") is None  # yesterday's spend
    monkeypatch.setattr(planner.pause, "step_capped", lambda *_a: "drift day cap reached")
    monkeypatch.setattr(planner.state, "ops_log", lambda *_a, **_k: None)
    with pytest.raises(planner.StepCappedError):
        planner._ask(cfg, "a prompt", step="drift")  # no engine is started


def test_the_same_failure_after_a_release_is_caught_once(cfg: config.Config) -> None:
    """A release claims a fix; the same failure next time means the fix did not work."""
    reason = "not green after 2 attempts: gate no-hardcoding failed; findings: literal a.py:12"
    pause.remember_release(cfg, "T-1", reason)
    assert pause.again(cfg, "T-1", reason.replace("12", "14"))  # numbers do not make it new
    assert not pause.again(cfg, "T-1", reason)  # the claim was used up
    pause.remember_release(cfg, "T-2", reason)
    assert not pause.again(cfg, "T-2", "QA wrote no test file")  # another failure


def test_a_hand_release_needs_a_fix_commit_or_the_owners_words(cfg: config.Config) -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    from tools.orchestrator import cli  # noqa: PLC0415

    def args(**kw: str) -> SimpleNamespace:
        return SimpleNamespace(**{"task_id": "T-1", "fixed_by": "", "owner_words": "", **kw})

    failed = "not green after 2 attempts: audit: the diff edits a sealed test"
    assert cli._release_refused(cfg, args(), failed)
    assert cli._release_refused(cfg, args(owner_words="release it"), failed) is None
    limit = "the coder engine claude did not run (exit 1): resets 3:30pm (Asia/Jerusalem)"
    assert cli._release_refused(cfg, args(), limit) is None  # the limit passes by itself


def test_only_the_allowed_waves_start() -> None:
    """Owner 2026-11-28: only the first wave runs until the pipeline bugs are fixed."""
    from tools.orchestrator import schedule  # noqa: PLC0415

    cands = [
        schedule.Candidate("w1", ("a.py",), (), (1, 3)),
        schedule.Candidate("w2", ("b.py",), (), (2, 1)),
        schedule.Candidate("fix", ("c.py",), (), ()),
    ]
    assert schedule.pick(cands, merged=(), running={}, free=5, max_wave=1) == ["w1"]
    assert len(schedule.pick(cands, merged=(), running={}, free=5)) == 3  # 0 = every wave
