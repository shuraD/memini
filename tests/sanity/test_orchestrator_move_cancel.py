"""move-cancel (owner 2026-11-25): a queued move of any kind can be withdrawn and is never served.
Pure: a temporary state folder, never the real orchestrator state.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tools.orchestrator import config, moves

ROOT = Path(__file__).resolve().parents[2]
KINDS = ["skeleton", "tool"]


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    return config.load_config(
        ROOT,
        overrides={
            "state_dir": str(tmp_path / "state"),
            "inbox": str(tmp_path / "inbox" / "OWNER_INBOX.md"),
        },
    )


def _post(cfg: config.Config, kind: str, task: str = "T-1") -> str:
    return moves.post(cfg, task, sender="planner", to="runner", kind=kind, text="do it")


def _ops(cfg: config.Config) -> list[dict[str, object]]:
    path = cfg.state_dir / "ops-ledger.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("kind", KINDS)
def test_cancel_records_who_when_why_and_an_ops_row(cfg: config.Config, kind: str) -> None:
    """Rule: cancelling an open move of any kind keeps the row (status cancelled, who, when, why)
    and writes a move_cancelled ops-ledger row."""
    mid = _post(cfg, kind)
    moves.cancel(cfg, mid, "run killed", "owner")
    row = moves.get(cfg, mid)
    assert row["status"] == "cancelled"
    assert row["by"] == "owner"
    assert row["reason"] == "run killed"
    assert row["done_at"]
    rows = [r for r in _ops(cfg) if r["action"] == "move_cancelled"]
    assert len(rows) == 1
    assert rows[0]["target"] == "T-1"
    assert "run killed" in str(rows[0]["reason"])


@pytest.mark.parametrize("kind", KINDS)
def test_serve_never_serves_a_cancelled_move(cfg: config.Config, kind: str) -> None:
    """Rule: a cancelled move is not served, not even on a retry after a killed run."""
    mid = _post(cfg, kind)
    moves.cancel(cfg, mid, "withdrawn", "owner")
    seen: list[str] = []

    def handler(_: config.Config, move: moves.Move) -> str:
        seen.append(move["id"])
        return "ok"

    assert moves.open_for(cfg, "runner") == []
    assert moves.serve(cfg, "runner", {kind: handler}, once=True) == 0
    assert moves.serve(cfg, "runner", {kind: handler}, once=True) == 0
    assert seen == []
    assert moves.get(cfg, mid)["status"] == "cancelled"


def test_cancel_leaves_other_open_moves_served(cfg: config.Config) -> None:
    """Rule: cancelling one move does not withdraw its neighbours."""
    a, b = _post(cfg, "skeleton"), _post(cfg, "skeleton", "T-2")
    moves.cancel(cfg, a, "x", "owner")
    assert [m["id"] for m in moves.open_for(cfg, "runner")] == [b]


def test_cancelling_a_done_move_is_refused(cfg: config.Config) -> None:
    """Rule: a finished (done) move is never cancelled; its row stays done."""
    mid = _post(cfg, "tool")
    moves.resolve(cfg, mid, "fixed", "dev")
    with pytest.raises(ValueError, match="finished"):
        moves.cancel(cfg, mid, "late", "owner")
    assert moves.get(cfg, mid)["status"] == "done"
    assert not [r for r in _ops(cfg) if r["action"] == "move_cancelled"]


def test_cancelling_twice_is_refused(cfg: config.Config) -> None:
    """Rule: a cancelled move is finished for good; a second cancel is refused."""
    mid = _post(cfg, "skeleton")
    moves.cancel(cfg, mid, "first", "owner")
    with pytest.raises(ValueError, match="finished"):
        moves.cancel(cfg, mid, "second", "owner")
    assert moves.get(cfg, mid)["reason"] == "first"


def test_cancelling_an_unknown_move_is_refused(cfg: config.Config) -> None:
    """Rule: an unknown move id is refused (KeyError), nothing is written."""
    with pytest.raises(KeyError):
        moves.cancel(cfg, "MV-9999", "no such", "owner")
    assert not (cfg.state_dir / "ops-ledger.jsonl").exists()


@pytest.mark.parametrize("kind", KINDS)
def test_wait_returns_none_at_once_for_a_cancelled_move(cfg: config.Config, kind: str) -> None:
    """Rule: wait() on a cancelled move returns None immediately, not after the timeout."""
    mid = _post(cfg, kind)
    moves.cancel(cfg, mid, "withdrawn", "owner")
    assert moves.wait(cfg, mid, timeout_s=60, poll_s=60) is None
