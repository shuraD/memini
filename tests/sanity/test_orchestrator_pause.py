"""Pause, resume and caps: a pipeline-side cause stops tickets; a fix or the reset restarts them.

Owner 2026-11-27: "we have a problem so we should beable to stop all of them and wait till the
fix"; "approve: automatic restart of tickets whose rejection cause is fixed"; "we need to protect
from spenting the money". A throwaway repo (the enqueue fixture); releases are collected here.
"""

# ruff: noqa: F811
from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta

import pytest
from tests.gates.test_orchestrator import _git
from tests.gates.test_orchestrator_enqueue import cfg  # noqa: F401  (a fixture)
from tools.orchestrator import config, moves, pause

EXPORT = "not green after 2 attempts: gate export failed; findings: ledgers/bugs.sql:69"
ON_MAIN = "gate export fails on main too, before the coder's change: export; findings: x:1"
LIMIT = (
    "the coder engine claude did not run (exit 1): You've hit your 5-hour limit"
    " · resets 3:30pm (Asia/Jerusalem)"
)
QA = "not green after 2 attempts: QA acceptance tests [tests/a.py] failed"


def _pausing(cfg: config.Config, **kw: object) -> config.Config:
    p = config.Pause(
        repeat=2,
        causes={
            "gate:{1}": r"gate ([\w-]+) failed",
            "main:{1}": r"gate ([\w-]+) fails on main too",
            "tests:qa": r"QA acceptance tests \[[^\]]+\] failed",
            "engine:down": r"engine \S+ did not run",
        },
        pipeline_side=("engine:down", "main:{1}"),
        repeat_ignore=("tests:qa",),
        timed=("engine:down",),
        until_pattern=r"resets (?P<time>\d{1,2}(?::\d{2})?\s*[ap]m) \((?P<tz>[^)]+)\)",
    )
    return dataclasses.replace(cfg, pause=dataclasses.replace(p, **kw))


class _Released(list[str]):
    def __call__(self, task_id: str, _reason: str, _stage: str) -> bool:
        self.append(task_id)
        return True


def test_a_repeated_cause_pauses_and_its_declared_fix_restarts_the_waiting_tickets(
    cfg: config.Config,
) -> None:
    cfg = _pausing(cfg)
    assert pause.cause_ids(cfg, EXPORT) == ["gate:export"]
    assert pause.hold(cfg, "T-1", EXPORT) is False  # once is the ticket's own business
    assert pause.paused(cfg, pause.scope_of(cfg)) is None
    assert pause.hold(cfg, "T-2", EXPORT) is True  # twice in a row: the pipeline stops
    assert pause.paused(cfg, pause.scope_of(cfg))["cause"] == "gate:export"
    assert [m["kind"] for m in moves.open_for(cfg, "devops")] == ["tool"]
    assert "pipeline paused" in cfg.inbox.read_text()
    released = _Released()
    assert pause.lift(cfg, released) == []  # the first look only notes where main is
    _git(cfg.repo, "commit", "-q", "--allow-empty", "-m", "fix\n\nFixes-Cause: gate:export")
    assert pause.lift(cfg, released) == ["T-1", "T-2"]
    assert pause.paused(cfg, pause.scope_of(cfg)) is None


def test_a_pipeline_side_cause_pauses_at_once_and_a_coders_qa_failure_never_does(
    cfg: config.Config,
) -> None:
    cfg = _pausing(cfg)
    assert pause.hold(cfg, "T-1", QA) is False
    assert pause.hold(cfg, "T-2", QA) is False  # the coder's own tests: no streak
    assert pause.paused(cfg, pause.scope_of(cfg)) is None
    assert pause.hold(cfg, "T-3", ON_MAIN) is True  # main breaks the gate: stop at the first
    assert pause.paused(cfg, "any-queue.txt")["cause"] == "main:export"
    assert pause.resume(cfg, pause.ALL, "devops") is True  # a manual resume clears it too
    released = _Released()
    assert pause.lift(cfg, released) == ["T-3"]


def test_the_usage_limit_pauses_until_its_reset_time_then_restarts_by_itself(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _pausing(cfg, max_restarts=1)
    now = datetime(2026, 11, 27, 10, 0, tzinfo=UTC)  # 12:00 in Jerusalem
    monkeypatch.setattr(pause, "_now", lambda: now)
    assert pause.until(cfg, LIMIT, now) == "2026-11-27T13:32:00+00:00"  # 15:30 + 2 min margin
    assert pause.until(cfg, "engine x did not run (exit 1): crash", now) == (
        "2026-11-27T10:30:00+00:00"
    )
    assert pause.hold(cfg, "T-1", LIMIT) is True
    assert pause.hold(cfg, "T-2", LIMIT) is True  # a second runner's ticket waits as well
    assert pause.paused(cfg, pause.scope_of(cfg))["until"] == "2026-11-27T13:32:00+00:00"
    released = _Released()
    assert pause.lift(cfg, released) == []
    monkeypatch.setattr(pause, "_now", lambda: now + timedelta(hours=4))
    assert pause.paused(cfg, pause.scope_of(cfg)) is None
    assert pause.lift(cfg, released) == ["T-1", "T-2"]
    assert pause.hold(cfg, "T-1", LIMIT) is True
    monkeypatch.setattr(pause, "_now", lambda: now + timedelta(days=2))
    assert pause.lift(cfg, released) == []  # max_restarts used: the owner decides


def test_a_ticket_stops_at_its_dollar_or_run_cap_and_a_release_gives_a_fresh_budget(
    cfg: config.Config,
) -> None:
    cfg = _pausing(cfg, max_ticket_usd=5.0, max_agent_runs=4)
    run_dir = cfg.state_dir / "runs" / "T-1"
    run_dir.mkdir(parents=True)
    costs = run_dir / "costs.tsv"
    costs.write_text("01\tqa\tclaude\t1.5\n02\tcoder\tclaude\t2.0\n", encoding="utf-8")
    assert pause.over_cap(cfg, run_dir) is None
    with costs.open("a", encoding="utf-8") as fh:
        fh.write("03\tcoder\tclaude\t2.0\n\n")
    assert "$5.50 of $5.00" in (pause.over_cap(cfg, run_dir) or "")
    pause.reset_cap(cfg, run_dir)
    assert pause.over_cap(cfg, run_dir) is None
    with costs.open("a", encoding="utf-8") as fh:
        fh.write("".join(f"0{i}\tcoder\tclaude\t\n" for i in range(4, 8)))
    assert "4 agent runs of 4" in (pause.over_cap(cfg, run_dir) or "")


def test_a_gate_that_fails_the_same_way_before_the_coders_change_stops_without_a_retry(
    cfg: config.Config,
) -> None:
    """The coder never gets a retry it cannot use (owner: "code shoudl run in optimal way")."""
    from tools.orchestrator import gates, pipeline  # noqa: PLC0415

    run = object.__new__(pipeline._Run)
    run.main_fails = {"export": gates.Failure("export", findings=("ledgers/bugs.sql:69",))}
    run._stop_if_not_the_coders([gates.Failure("export", findings=("src/a.py:3",))], "b", [])
    with pytest.raises(pipeline._Stop) as stop:
        run._stop_if_not_the_coders(
            [gates.Failure("export", findings=("ledgers/bugs.sql:69",))], "b", []
        )
    assert stop.value.status == pipeline.FAILED
    assert pause.cause_ids(_pausing(cfg), stop.value.reason) == ["main:export"]


def test_a_whole_pipeline_pause_stops_the_move_agents_too(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner 2026-11-27: "besides you nothinkg shoudl run" - a pause spends nothing anywhere."""
    import argparse  # noqa: PLC0415

    from tools.orchestrator import cli  # noqa: PLC0415

    def no_agent(*_a: object, **_k: object) -> int:
        raise AssertionError("a move was served while paused")

    monkeypatch.setattr(moves, "serve", no_agent)
    pause.pause(cfg, pause.ALL, "engine:down", "test")
    assert cli._cmd_serve_moves(cfg, argparse.Namespace(role="planner")) == 0


def test_a_ticket_waiting_for_another_restarts_once_that_one_merges(cfg: config.Config) -> None:
    """Owner 2026-11-27 "approve B": 03-10 waits for 03-25x1, 17-03 for 17-02."""
    from tools.orchestrator import state  # noqa: PLC0415

    st = state.State(cfg)
    st.claim("T-1", "w", ["src/x.py"])
    st.claim("T-2", "w2", ["src/y.py"])
    pause.wait(cfg, "T-1", "ticket:T-2")
    assert st.task("T-1")["status"] == pause.WAITING
    released = _Released()
    assert pause.lift(cfg, released) == []
    st.update("T-2", "merged", reason="done")
    assert pause.lift(cfg, released) == ["T-1"]


def test_a_move_agent_that_did_not_run_pauses_and_records_its_cost(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-orchestrator-050: a move agent's usage limit was read as its answer; its cost unseen."""
    from tools.orchestrator import planner  # noqa: PLC0415
    from tools.orchestrator.executor import Result  # noqa: PLC0415

    class _Ex:
        def run(self, *_a: object, **_k: object) -> Result:
            return Result(code=1, stdout=LIMIT, stderr="")

    monkeypatch.setattr(planner, "executor_for", lambda *_a: _Ex())
    with pytest.raises(planner.EngineDownError):
        planner._ask(cfg, "a prompt")
    assert pause.paused(cfg, pause.ALL)["cause"] == "engine:down"
    assert "\tplanner\t" in (cfg.state_dir / "runs" / "moves" / "costs.tsv").read_text()
