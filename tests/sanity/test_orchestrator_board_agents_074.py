"""Owner 2026-11-29: "i wat the rest agents to use the board one": the coder pulls its squad's
needs_code tickets, and a ticket's finish status follows the code stage's outcome."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
from tools.orchestrator import board, boardrun, pipeline, role_start
from tools.orchestrator.config import Board, BoardRole

CODER = BoardRole("coder", "needs_code", "coding", "needs_review")
BOARD = Board(
    statuses=("needs_code", "coding", "needs_review", "done", "needs_owner"),
    roles=(CODER,),
)


def _t(order: str, status: str, squad: str = "dev1") -> dict[str, Any]:
    return {"order": order, "status": status, "wave": 1, "squad": squad}


def test_the_coder_takes_only_its_squads_needs_code_tickets_with_done_hard_dependencies() -> None:
    tickets = {
        "a": _t("1.001", "needs_code"),
        "b": _t("1.002", "needs_code", squad="dev2"),
        "c": _t("1.003", "needs_tests"),
        "d": _t("1.004", "needs_code"),
        "e": _t("1.005", "needs_code"),
        "dep": _t("1.006", "coding"),
    }
    edges = [("d", "dep", "hard"), ("e", "dep", "soft")]
    assert board.ready_ids(BOARD, CODER, tickets, edges, squad="dev1") == ["a", "e"]


@pytest.mark.parametrize(
    ("status", "to"),
    [(pipeline.CODED, "needs_review"), (pipeline.DISPUTED, "needs_vprnd")],
)
def test_finish_follows_the_code_stage(
    monkeypatch: pytest.MonkeyPatch, status: str, to: str
) -> None:
    cfg = SimpleNamespace(board=BOARD, pause=SimpleNamespace(causes={}))
    ready = [{"id": "a"}]
    done: list[tuple[str, str, str]] = []
    monkeypatch.setattr(board, "ready", lambda *_a, **_k: ready)

    def claim(*_a: object) -> bool:
        ready.clear()
        return True

    monkeypatch.setattr(board, "claim", claim)
    monkeypatch.setattr(
        board, "finish", lambda _d, _b, t, st, _by, note: done.append((t, st, note))
    )
    monkeypatch.setattr(
        boardrun, "code_one", lambda *_a: (status == pipeline.CODED, f"{status}: why", 0.0)
    )
    boardrun.run(cfg, object(), "coder", squad="dev1")  # type: ignore[arg-type]
    assert done == [("a", to, f"{status}: why")]


def test_a_board_tickets_code_stage_skips_the_qa_agent() -> None:
    source = inspect.getsource(pipeline._Run._go)  # the run needs a repo: read the one branch
    assert "(base, []) if self.stage else self._qa(base)" in source


def test_the_qa_runner_runs_the_board_test_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    roles = (
        BoardRole("test_writer", "needs_tests", "testing", "needs_code", "qa"),
        CODER,
        BoardRole("reviewer", "needs_review", "", "done", "devops"),
    )
    cfg = SimpleNamespace(
        board=SimpleNamespace(statuses=("x",), roles=roles),
        split=SimpleNamespace(squads=("dev1",)),
        pause=SimpleNamespace(max_wave=1),
    )
    monkeypatch.setenv("PLAN_NEO4J_URI", "x")
    got = {r: role_start.board_runs(cfg, r, ["py"]) for r in ("qa", "dev1", "devops")}  # type: ignore[arg-type]
    assert [a[3] for a in got["qa"]] == ["test_writer"]
    assert [a[3] for a in got["dev1"]] == ["coder"] and "dev1" in got["dev1"][0]
    assert [a[3] for a in got["devops"]] == ["reviewer"]
