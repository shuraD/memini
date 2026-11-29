"""Spec-stage checks kept when the drift machinery went (B-orchestrator-051, -052, -070)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tools.orchestrator import specstage


def test_out_of_scope_may_hand_work_away_only_to_a_named_ticket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = object.__new__(specstage._Job)
    job.cfg = SimpleNamespace(handoff_pattern=r"(?i)\blater (slice|unit)")
    job.item = SimpleNamespace(task_id="T-1")
    monkeypatch.setattr(specstage, "known_ids", lambda _c: {"T-1", "T-2"})
    monkeypatch.setattr(job, "_card_lines", lambda: ["A22"])
    out_of_scope = (
        "- A22 parent-child strategy\n"  # names this ticket's line, no ticket: refused
        "- the relation writer: a later unit\n"  # a hand-off, no ticket: refused
        "- A22 relation edges, built by T-2\n"  # named: kept
        "- never deletes a node\n"  # a plain must-not: kept
    )
    found = job._handoff_problems(out_of_scope)
    assert len(found) == 2
    assert "parent-child" in found[0] and "later unit" in found[1]


def test_a_refused_fix_is_asked_once_more_with_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.orchestrator import planner  # noqa: PLC0415

    cfg = SimpleNamespace(stages=(SimpleNamespace(queue=tmp_path / "q.txt"),), state_dir=tmp_path)
    monkeypatch.setattr(planner.enqueue, "read_tickets", lambda _q: [])
    monkeypatch.setattr(planner.enqueue, "fix_text", lambda *_a, **_k: "fix text")
    monkeypatch.setattr(planner.enqueue, "cite_old_paths", lambda _c, text: text)
    monkeypatch.setattr(planner.engine, "render", lambda _c, name, **kw: f"{name} {kw}")
    monkeypatch.setattr(planner.state, "State", lambda _c: SimpleNamespace(task_ids=set))
    monkeypatch.setattr(planner.state, "ops_log", lambda *_a, **_k: None)
    gate = iter([["deny word subprocess"], []])
    monkeypatch.setattr(planner.enqueue, "enqueue", lambda *_a, **_k: (None, next(gate)))
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"change": "c", "context": "x", "acceptance": [], "done": "d"})

    move = {"id": "MV-1", "task": "T-1", "kind": "batch_failure", "text": "A1 dropped",
            "payload": {"owner_words": "w", "module": "src/m.py", "cards": ["A1"]}}  # fmt: skip
    assert (
        planner._queue_fix(
            cfg, move, "src/m.py", "w", ticket="t", first="f", context_head="", ask=ask
        )
        == "T-1x1: fix ticket queued for QA's ready review"
    )
    assert len(prompts) == 2 and "deny word subprocess" in prompts[1]


def test_an_escaped_bar_stays_inside_its_cell() -> None:
    """B-orchestrator-052: `all\\|f2` was cut into two cells, so agents read a corrupt row."""
    from tools.orchestrator import enqueue  # noqa: PLC0415

    row = "| 94 | CLI | baseline | `mem consolidate --mode all\\|f2\\|f3` | `src/cli.py:main` |"
    assert enqueue.table_cells(row) == [
        "94", "CLI", "baseline", "`mem consolidate --mode all|f2|f3`", "`src/cli.py:main`"
    ]  # fmt: skip


def test_the_spec_writer_is_told_which_tickets_build_the_rest_of_its_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-orchestrator-052: with no ids to cite, out_of_scope handed work to "a later ticket"."""
    monkeypatch.setattr(
        specstage, "sharers", lambda _c: {"A72": ["T-1 (me; builds f)", "T-2 (Units; builds g, h)"]}
    )
    text = specstage.others_text(SimpleNamespace(), "T-1", ["A72", "A9"])
    assert text == "- A72: T-2 (Units; builds g, h)"
    assert specstage.others_text(SimpleNamespace(), "T-1", ["A9"]).startswith("(no other ticket")
