"""A disputed task moves to the Planner queue; the Planner writes a D3 ticket for QA (D-10)."""

# ruff: noqa: F811
from __future__ import annotations

import json
import subprocess

from tests.gates.test_orchestrator_enqueue import MODULE, cfg  # noqa: F401  (cfg is a fixture)
from tools.orchestrator import config, enqueue, moves, planner, state

WORDS = "owner 2026-11-17 (D-10): remove only the properties that now have a role"
FIX = json.dumps(
    {
        "change": "Remove only the properties that now have a role.",
        "remove_names": [],
        "renames": [],
        "context": "a test failed after the slice merged",
        "acceptance": ["the other properties stay unchanged"],
        "done": "the unit suite is green under every profile",
    }
)
PARTS = " Context: c. Acceptance: a. Done: d."
FAILING = "tests/unit/test_x.py::test_y"


def _dispute(cfg: config.Config, words: str = WORDS) -> moves.Move:
    st = state.State(cfg)
    st.claim("T-9", "w", [MODULE])
    st.update("T-9", "rejected", reason="audit")
    enqueue.enqueue(
        cfg, task_id="T-9", module=MODULE, text="Old text the spec line contradicts." + PARTS
    )
    move_id = moves.post(
        cfg,
        "T-9",
        sender="devops",
        to="planner",
        kind="dispute",
        text="cannot be built as written",
        owner_words=words,
    )
    return moves.get(cfg, move_id)


def _commit_failing_test(cfg: config.Config) -> None:
    """The failing test file exists on main (the ready gate checks every file a ticket names)."""
    (cfg.repo / "tests" / "unit").mkdir(parents=True, exist_ok=True)
    (cfg.repo / "tests/unit/test_x.py").write_text("def test_y():\n    assert True\n")
    for args in (["add", "-A"], ["commit", "-qm", "an older test"]):
        subprocess.run(["git", "-C", str(cfg.repo), *args], check=True)  # noqa: S603, S607


def test_a_batch_failure_gets_a_new_fix_ticket_on_the_slices_module(cfg: config.Config) -> None:
    _commit_failing_test(cfg)
    ticket_text = f'The slice. Owner words: "{WORDS}".{PARTS}'
    enqueue.enqueue(cfg, task_id="T-9", module=MODULE, text=ticket_text)
    move_id = moves.post(
        cfg,
        "T-9",
        sender="dev4",
        to="planner",
        kind="batch_failure",
        text=f"the unit suite failed: {FAILING}",
    )
    result = planner.batch_fix(cfg, moves.get(cfg, move_id), lambda _p: FIX)
    assert result == "T-9x1: fix ticket queued for QA's ready review"
    tickets = {t.id: t for t in enqueue.read_tickets(cfg.stages[0].queue)}
    assert tickets["T-9x1"].module == MODULE
    assert f'Owner words: "{WORDS}"' in tickets["T-9x1"].text
    assert "T-9" in tickets  # the merged slice's ticket stays as it was


def test_a_batch_failure_without_any_owner_words_asks_vp_rnd(cfg: config.Config) -> None:
    enqueue.enqueue(cfg, task_id="T-9", module=MODULE, text="A card ticket with no quote." + PARTS)
    move_id = moves.post(
        cfg, "T-9", sender="dev4", to="planner", kind="batch_failure", text=f"failed: {FAILING}"
    )
    result = planner.batch_fix(cfg, moves.get(cfg, move_id), lambda _p: FIX)
    assert result == "no owner words or failing test ids: asked vp-rnd"
    assert len(moves.open_for(cfg, "vp-rnd")) == 1


def test_a_batch_failure_lists_the_failing_test_files_as_pinned(cfg: config.Config) -> None:
    _commit_failing_test(cfg)
    enqueue.enqueue(
        cfg, task_id="T-9", module=MODULE, text=f'The slice. Owner words: "{WORDS}".{PARTS}'
    )
    move_id = moves.post(
        cfg,
        "T-9",
        sender="dev4",
        to="planner",
        kind="batch_failure",
        text=f"the unit suite failed: {FAILING}",
    )
    planner.batch_fix(cfg, moves.get(cfg, move_id), lambda _p: FIX)
    tickets = {t.id: t for t in enqueue.read_tickets(cfg.stages[0].queue)}
    assert enqueue.pinned_tests(tickets["T-9x1"].text) == ["tests/unit/test_x.py"]
