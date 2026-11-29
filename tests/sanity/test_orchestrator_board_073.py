"""Owner 2026-11-29: "correct": the ticket board (ready with hard and soft dependencies, an atomic
claim, the watcher's stuck claim)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from tools.orchestrator import board, plangraph
from tools.orchestrator.config import Board, BoardRole

ROLE = BoardRole("test_writer", "needs_tests", "testing", "needs_code")
BOARD = Board(
    statuses=("needs_tests", "testing", "needs_code", "done", "needs_owner"),
    roles=(ROLE,),
    stuck_minutes=30,
    idle_minutes=30,
)


def _t(order: str, status: str, **kw: Any) -> dict[str, Any]:
    return {"order": order, "status": status, "wave": 1, "squad": "dev1", **kw}


def test_ready_waits_for_hard_dependencies_only() -> None:
    tickets = {
        "a": _t("1.001", "needs_tests"),
        "b": _t("1.002", "needs_tests"),
        "e2e": _t("1.003", "needs_tests"),
    }
    edges = [("e2e", "a", "hard"), ("e2e", "b", "hard"), ("a", "b", "soft")]
    assert board.ready_ids(BOARD, ROLE, tickets, edges) == ["a", "b"]  # soft never blocks
    tickets["a"]["status"] = "done"
    assert board.ready_ids(BOARD, ROLE, tickets, edges) == ["b"]
    tickets["b"]["status"] = "done"
    assert board.ready_ids(BOARD, ROLE, tickets, edges) == ["e2e"]
    assert plangraph.depends_edges("e2e", False, "x, y") == [
        ("e2e", "x", "hard"),
        ("e2e", "y", "hard"),
    ]
    assert plangraph.depends_edges("t", True, "calls: x, y; called by: z") == [
        ("t", "x", "soft"),
        ("t", "y", "soft"),
    ]


class _Session:
    def __init__(self, ticket: dict[str, Any]) -> None:
        self.ticket = ticket

    def __enter__(self) -> _Session:
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    def run(self, _query: str, **kw: Any) -> list[dict[str, Any]]:
        t = self.ticket  # the query's WHERE: status is the input status and nobody holds it
        if t["status"] != kw["takes"] or t.get("claimed_by"):
            return []
        t.update(status=kw["to"], claimed_by=kw["by"])
        return [{"id": "a"}]


class _Driver:
    def __init__(self, ticket: dict[str, Any]) -> None:
        self.ticket = ticket

    def session(self) -> _Session:
        return _Session(self.ticket)


def test_a_second_claim_fails() -> None:
    driver = _Driver({"status": "needs_tests"})
    assert board.claim(driver, BOARD, "test_writer", "a", "one") is True
    assert board.claim(driver, BOARD, "test_writer", "a", "two") is False
    assert driver.ticket["claimed_by"] == "one"


def test_the_watcher_finds_a_stuck_claim() -> None:
    now = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    old = (now - timedelta(minutes=45)).isoformat()
    entry = json.dumps({"at": old, "from": "needs_tests", "to": "testing", "by": "x", "note": ""})
    tickets = {
        "a": _t("1.001", "testing", claimed_by="x", claimed_at=old, updated_at=old, history=[entry])
    }
    found = board.problems(BOARD, tickets, [], now)
    assert [k for k in found if k.startswith("stuck:a")]
    tickets["a"]["updated_at"] = now.isoformat()
    assert not [k for k in board.problems(BOARD, tickets, [], now) if k.startswith("stuck:")]


def test_a_reimport_keeps_a_value_the_graph_already_has() -> None:
    query = plangraph.cypher(plangraph.FUNCTION)
    assert "ON CREATE SET" in query
    assert "WHERE n[k] IS NULL SET n[k] = r[k]" in query  # on a match only a missing value is set
    assert "SET r.pos" not in plangraph.cypher(plangraph.SERVES).replace("ON CREATE SET r.pos", "")
