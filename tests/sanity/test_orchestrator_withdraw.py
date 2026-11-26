"""``withdraw`` closes a ticket for good: nothing runs, re-runs, reissues or re-queues it."""

# ruff: noqa: F811
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace
from typing import Any

import pytest
from tests.gates.test_orchestrator_enqueue import MODULE, cfg  # noqa: F401  (cfg is a fixture)
from tools.orchestrator import (
    cli,
    config,
    engine,
    enqueue,
    moves,
    pipeline,
    planner,
    skeleton,
    skeletonstage,
    stages,
    state,
    withdraw,
)

TASK = "T-9"


def _run(cfg: config.Config, monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(cli, "_config", lambda _args: cfg)
    return cli.main(list(argv))


def _withdraw(cfg: config.Config, monkeypatch: pytest.MonkeyPatch, task: str = TASK) -> int:
    return _run(cfg, monkeypatch, "withdraw", task, "--by", "vp-rnd", "--reason", "wrong ticket")


def _post(cfg: config.Config, task: str) -> str:
    return moves.post(cfg, task, sender="qa", to="planner", kind="ask", text="question")


def _ops(cfg: config.Config, action: str) -> list[dict[str, Any]]:
    path = cfg.state_dir / state.OPS_LEDGER
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if r["action"] == action]


def test_withdrawing_a_task_with_no_record_records_it_everywhere(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A never-run task still gets code state + every stage record + one ops row; history stays."""
    assert _withdraw(cfg, monkeypatch) == 0
    rec = state.State(cfg).task(TASK)
    assert rec is not None and rec["status"] == "withdrawn"
    assert "wrong ticket" in rec["reason"]
    assert rec["history"][-1]["status"] == "withdrawn"
    for s in cfg.stages:
        assert stages.StageState(cfg, s.name).status(TASK) == stages.WITHDRAWN
    [row] = _ops(cfg, "withdrawn")
    assert row["target"] == TASK and row["details"]["by"] == "vp-rnd"
    assert row["details"]["cancelled"] == []


def test_withdrawing_a_run_task_keeps_its_history(cfg: config.Config) -> None:
    """Nothing is deleted: the earlier history rows survive the withdrawal."""
    st = state.State(cfg)
    st.claim(TASK, "w", [MODULE])
    st.update(TASK, "rejected", reason="audit")
    withdraw.withdraw(cfg, TASK, "vp-rnd", "dup")
    history = [h["status"] for h in (st.task(TASK) or {})["history"]]
    assert history == ["active", "rejected", "withdrawn"]


def test_only_open_moves_of_the_task_are_cancelled_and_returned(cfg: config.Config) -> None:
    """Open moves of the task go; finished moves and other tasks' moves are untouched."""
    open_id, done_id, other_id = _post(cfg, TASK), _post(cfg, TASK), _post(cfg, "T-1")
    moves.resolve(cfg, done_id, "answered", "planner")
    assert withdraw.withdraw(cfg, TASK, "vp-rnd", "dup") == [open_id]
    assert moves.get(cfg, open_id)["status"] == moves.CANCELLED
    assert moves.get(cfg, done_id)["status"] == "done"
    assert moves.get(cfg, other_id)["status"] not in moves.FINISHED
    assert _ops(cfg, "withdrawn")[0]["details"]["cancelled"] == [open_id]


@pytest.mark.parametrize("held", ["run", "stage"])
def test_a_held_lock_refuses_the_withdrawal_and_records_nothing(
    cfg: config.Config,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    held: str,
) -> None:
    """A running task (run lock or stage task lock) is not withdrawn: exit 1, no record."""
    lock = (
        state.run_lock(cfg, TASK)
        if held == "run"
        else state.task_lock(cfg, f"{cfg.stages[0].name}-{TASK}")
    )
    with lock:
        assert _withdraw(cfg, monkeypatch) == 1
    assert "not withdrawn" in capsys.readouterr().out
    assert state.State(cfg).task(TASK) is None
    assert not stages.is_withdrawn(cfg, TASK)
    assert _ops(cfg, "withdrawn") == []


def test_a_withdrawn_task_cannot_be_released(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Withdrawn is final: release exits 1 and the status stays withdrawn."""
    assert _withdraw(cfg, monkeypatch) == 0
    assert _run(cfg, monkeypatch, "release", TASK) == 1
    assert "withdrawn is final" in capsys.readouterr().out
    assert (state.State(cfg).task(TASK) or {})["status"] == "withdrawn"


def _queue(cfg: config.Config, *ids: str) -> None:
    cfg.queue.parent.mkdir(parents=True, exist_ok=True)
    cfg.queue.write_text("".join(f"{i} {i}.md\n" for i in ids), encoding="utf-8")


def test_the_code_queue_skips_a_withdrawn_entry_and_runs_the_next(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A withdrawn entry is neither run nor a blocker; a later entry still runs."""
    withdraw.withdraw(cfg, "T-1", "vp-rnd", "dup")
    _queue(cfg, "T-1", "T-2")
    ran: list[str] = []

    def fake(_cfg: config.Config, task: pipeline.Task, **_kw: object) -> pipeline.Outcome:
        ran.append(task.task_id)
        return pipeline.Outcome(task.task_id, pipeline.MERGED, "ok")

    monkeypatch.setattr(pipeline, "run_task", fake)
    args = argparse.Namespace(worker="w", wait_upstream=False)
    assert cli._run_queue_serial(cfg, args) == 0
    assert ran == ["T-2"]


def test_a_queue_with_only_withdrawn_entries_left_exits_zero(cfg: config.Config) -> None:
    """Withdrawn entries do not count as waiting work."""
    withdraw.withdraw(cfg, "T-1", "vp-rnd", "dup")
    _queue(cfg, "T-1")
    st = state.State(cfg)
    assert cli._queue_exit(st, cli._queue_entries(cfg), set()) == 0


def test_the_stage_loop_neither_starts_nor_counts_a_withdrawn_task(
    cfg: config.Config, capsys: pytest.CaptureFixture[str]
) -> None:
    """A withdrawn stage task is not launched and is no failure; status shows 'withdrawn'."""
    s = cfg.stages[0]
    s.queue.parent.mkdir(parents=True, exist_ok=True)
    s.queue.write_text(f"{TASK} {MODULE} - - do the thing\n", encoding="utf-8")
    withdraw.withdraw(cfg, TASK, "vp-rnd", "dup")
    launched: list[str] = []

    def launch(item: stages.StageItem) -> Any:
        launched.append(item.task_id)
        return SimpleNamespace(poll=lambda: 0)

    assert stages.run_stage(cfg, s.name, workers=1, launch=launch, pause=0) == 0
    assert launched == []
    assert any(f"{TASK}: withdrawn" in line for line in stages.status_lines(cfg))


def test_enqueue_refuses_a_withdrawn_id_and_leaves_the_queue(cfg: config.Config) -> None:
    """A withdrawn id is never queued again."""
    withdraw.withdraw(cfg, TASK, "vp-rnd", "dup")
    queue = cfg.stages[0].queue
    before = queue.read_text() if queue.exists() else None
    _, found = enqueue.enqueue(cfg, task_id=TASK, module=MODULE, text="Do it. Context: c.")
    assert any("withdrawn" in f for f in found)
    assert (queue.read_text() if queue.exists() else None) == before


def test_the_skeleton_stub_refuses_a_withdrawn_id(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stub ticket goes through enqueue, so a withdrawn id is refused and nothing is queued."""
    withdraw.withdraw(cfg, TASK, "vp-rnd", "dup")
    monkeypatch.setattr(skeletonstage, "approved", lambda _c, _s: True)
    monkeypatch.setattr(skeleton, "read", lambda _d: ([], []))
    monkeypatch.setattr(engine, "render", lambda *_a, **_k: "stub text")
    queue = cfg.stages[0].queue
    before = queue.read_text() if queue.exists() else None
    found = skeletonstage.stub(cfg, "alpha", TASK, MODULE)
    assert any("withdrawn" in f for f in found)
    assert (queue.read_text() if queue.exists() else None) == before


def test_the_planner_does_not_reissue_a_withdrawn_task(cfg: config.Config) -> None:
    """A dispute on a withdrawn task: withdrawn text, no new ticket, no reissued ops row."""
    withdraw.withdraw(cfg, TASK, "vp-rnd", "dup")
    move_id = moves.post(
        cfg,
        TASK,
        sender="devops",
        to="planner",
        kind="dispute",
        text="cannot be built",
        owner_words="owner 2026-11-17: go",
    )
    result = planner.reissue(cfg, moves.get(cfg, move_id), lambda _p: pytest.fail("asked"))
    assert "withdrawn" in result
    queue = cfg.stages[0].queue
    assert not queue.exists() or enqueue.read_tickets(queue) == []
    assert _ops(cfg, "reissued") == []


def test_a_withdrawn_task_cannot_be_claimed(cfg: config.Config) -> None:
    """State.claim refuses a withdrawn task."""
    withdraw.withdraw(cfg, TASK, "vp-rnd", "dup")
    with pytest.raises(state.WipConflictError):
        state.State(cfg).claim(TASK, "w", [MODULE])
