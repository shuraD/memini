"""Owner 2026-11-30: "Go for all four? Yes": two attempts with feedback, the chain agent ->
vp-rnd -> owner, and tests that do not wait for hard dependencies."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tools.orchestrator import agent_inbox, board, boardrun, planner, specstage
from tools.orchestrator.config import Board, BoardRole, load_config

REPO = Path(__file__).resolve().parents[2]


def test_the_test_writer_retries_once_with_the_refusal_as_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config(REPO)
    assert cfg.board.role("test_writer").attempts == 2
    job = boardrun.TestsJob.__new__(boardrun.TestsJob)
    job.cfg, job.ids, job.sealed, job.wt = cfg, ["C1"], [], Path("wt")
    seen: list[str] = []
    answers = iter([(["lint: E501"], []), ([], ["t.py"])])
    monkeypatch.setattr(job, "prepare", lambda: [], raising=False)
    monkeypatch.setattr(job, "_agent", lambda _s, failures: seen.append(failures), raising=False)
    monkeypatch.setattr(job, "_check", lambda: next(answers), raising=False)
    monkeypatch.setattr(job, "finish", lambda _r: None, raising=False)
    monkeypatch.setattr(specstage.gitops, "git", lambda *_a: None)
    job.go()
    assert len(seen) == 2 and "lint: E501" in seen[1]


def _board_cfg() -> Any:
    b = Board(
        statuses=("needs_tests", "needs_vprnd", "deciding", "needs_owner", "needs_code"),
        roles=(
            BoardRole("test_writer", "needs_tests", "", "needs_code"),
            BoardRole("vp_rnd", "needs_vprnd", "", "needs_owner"),
        ),
    )
    return SimpleNamespace(board=b, pause=SimpleNamespace(causes={}))


def _drive(monkeypatch: pytest.MonkeyPatch, role: str, ticket: dict[str, Any]) -> list[Any]:
    ready, moved = [ticket], []
    monkeypatch.setattr(board, "ready", lambda *_a, **_k: list(ready))
    monkeypatch.setattr(board, "claim", lambda *_a: bool(ready) and not ready.clear())
    monkeypatch.setattr(board, "finish", lambda _d, _b, t, to, _by, n: moved.append((t, to, n)))
    return moved


def test_a_failure_goes_to_vprnd_and_only_vprnd_moves_it_to_the_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _board_cfg()
    moved = _drive(monkeypatch, "test_writer", {"id": "a"})
    monkeypatch.setattr(boardrun, "run_one", lambda *_a: (False, "rejected: lint", 0.0))
    boardrun.run(cfg, object(), "test_writer")
    assert moved == [("a", "needs_vprnd", "rejected: lint")]
    moved = _drive(monkeypatch, "vp_rnd", {"id": "a", "status": "needs_vprnd", "history": []})
    monkeypatch.setattr(boardrun, "vprnd_one", lambda *_a: ("needs_owner", "T2: scope"))
    boardrun.run(cfg, object(), "vp_rnd")
    assert moved == [("a", "needs_owner", "T2: scope")]
    posted: list[str] = []
    monkeypatch.undo()
    monkeypatch.setattr(
        planner, "_ask", lambda *_a, **_k: '{"decision": "devops", "note": "pin x"}'
    )
    monkeypatch.setattr(agent_inbox, "notify", lambda _c, to, _t, **_k: posted.append(to))
    full = load_config(REPO)
    got = boardrun.vprnd_one(full, {"id": "a", "name": "n", "status": "needs_vprnd", "history": []})
    assert got == ("needs_owner", "DevOps: pin x") and posted == ["devops"]


def test_the_test_writer_ignores_hard_dependencies_and_the_coder_does_not() -> None:
    cfg = load_config(REPO)
    tickets = {
        "t": {"order": "1.001", "status": "needs_tests", "wave": 1},
        "c": {"order": "1.002", "status": "needs_code", "wave": 1},
        "dep": {"order": "1.003", "status": "coding", "wave": 1},
    }
    edges = [("t", "dep", "hard"), ("c", "dep", "hard")]
    ids = lambda r: board.ready_ids(cfg.board, cfg.board.role(r), tickets, edges)  # noqa: E731
    assert ids("test_writer") == ["t"] and ids("coder") == []
