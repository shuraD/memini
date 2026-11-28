"""Drift check: each ticket and its spec against its Version lines (B-orchestrator-051).

Owner 2026-11-27: "check Drift this is important otherwise we will not built wha tis expected ot
build , we should have capabilities that u should vladiate agaist it".
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tools.orchestrator import drift

ROOT = Path(__file__).resolve().parents[2]


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: tuple[str, ...]) -> Any:
    cfg = SimpleNamespace(state_dir=tmp_path, stages=())
    monkeypatch.setattr(
        drift.enqueue,
        "card_text",
        lambda _c, _t: (list(cards), "\n".join(f"cap {c}" for c in cards)),
    )
    monkeypatch.setattr(drift, "sharers", lambda _c: {"A1": ["T-1 (me)", "T-9 (Other)"]})
    monkeypatch.setattr(drift.engine, "render", lambda _c, _n, **kw: json.dumps(kw))
    monkeypatch.setattr(drift.state, "ops_log", lambda *_a, **_k: None)
    return cfg


def _answer(*rows: dict[str, str]) -> str:
    return json.dumps({"lines": list(rows)})


def test_every_line_gets_a_verdict_and_the_summary_lists_what_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup(tmp_path, monkeypatch, ("A1", "A2", "A3"))
    line = SimpleNamespace(ticket="T-1", cards=("A1", "A2", "A3"), name="Embed entities")
    monkeypatch.setattr(drift, "tickets", lambda _c, _o, merged=False: [(line, None)])
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return _answer(
            {"id": "A1", "verdict": "kept"},
            {"id": "A2", "verdict": "weakened", "spec_says": "two vectors", "why": "x"},
        )

    text = drift.run(cfg, ask=ask, workers=1).read_text()
    assert "cap A2" in prompts[0] and "not written one yet" in prompts[0]
    assert "T-9 (Other)" in prompts[0] and "T-1 (me)" not in prompts[0]  # the sharing tickets
    assert "| T-1 | A2 | weakened | two vectors |" in text
    assert "| T-1 | A3 | unanswered |" in text  # a line the agent skipped is never "kept"
    assert "| T-1 | A1 |" not in text


def test_the_gate_refuses_a_drifting_spec_and_asks_once_per_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup(tmp_path, monkeypatch, ("A1",))
    calls: list[str] = []

    def ask(prompt: str) -> str:
        calls.append(prompt)
        return _answer({"id": "A1", "verdict": "changed", "capability_says": "off by default"})

    found = drift.gate(cfg, "T-1", "ticket A1", "spec v1", ask)
    assert found and "A1 changed" in found[0] and "off by default" in found[0]
    assert drift.REASON in found[0]  # the [pause.causes] drift:spec pattern
    assert drift.gate(cfg, "T-1", "ticket A1", "spec v1", ask) == found
    assert len(calls) == 1  # the same spec is not asked (paid) again
    drift.gate(
        cfg, "T-1", "ticket A1", "spec v2", lambda _p: _answer({"id": "A1", "verdict": "kept"})
    )
    assert drift.gate(cfg, "T-1", "ticket A1", "spec v2", ask) == []


def test_a_ticket_with_no_card_line_has_nothing_to_drift_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup(tmp_path, monkeypatch, ())
    assert drift.gate(cfg, "T-1", "no cards", "spec", lambda _p: pytest.fail("asked")) == []


def test_a_waiting_ticket_is_repaired_once_per_sealed_spec_and_its_cause_cleared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup(tmp_path, monkeypatch, ("A1",))
    waiting = ["T-1", "T-2"]
    cleared: list[str] = []
    monkeypatch.setattr(
        drift.pause, "waiting_for", lambda _c, kind: waiting if kind == "drift" else []
    )
    monkeypatch.setattr(drift.pause, "clear", lambda _c, cause: cleared.append(cause))
    tried: list[str] = []

    def repair(tid: str) -> bool:
        tried.append(tid)
        return tid == "T-1"

    assert drift.repair_waiting(cfg, repair) == ["T-1"]
    assert cleared == ["drift:T-1"]
    assert drift.repair_waiting(cfg, repair) == []  # the same sealed specs: never paid again
    assert tried == ["T-1", "T-2"]


def test_a_drifting_merged_ticket_goes_to_the_planner_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _setup(tmp_path, monkeypatch, ("A1",))
    line = SimpleNamespace(ticket="T-1", cards=("A1",), name="x")
    ticket = SimpleNamespace(module="src/memini/core/x.py")
    monkeypatch.setattr(drift, "tickets", lambda _c, _o, merged=False: [(line, ticket)])
    (tmp_path / "drift").mkdir()
    report = {"ticket": "T-1", "cards": ["A1"], "lines": [{"id": "A1", "verdict": "dropped"}]}
    (tmp_path / "drift" / "T-1.json").write_text(json.dumps(report))
    posted: list[dict[str, Any]] = []
    monkeypatch.setattr(
        drift.moves,
        "post_once",
        lambda _c, task, **kw: posted.append({"task": task, **kw}) or "MV-1",
    )
    assert drift.send_merged(cfg, "owner words") == ["T-1"]
    assert posted[0]["kind"] == "drift_fix" and posted[0]["to"] == "planner"
    assert posted[0]["cards"] == ["A1"] and posted[0]["owner_words"] == "owner words"


def test_out_of_scope_may_hand_work_away_only_to_a_named_ticket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.orchestrator import specstage  # noqa: PLC0415

    job = object.__new__(specstage._Job)
    job.cfg = SimpleNamespace(drift=SimpleNamespace(handoff_pattern=r"(?i)\blater (slice|unit)"))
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


def test_a_refused_drift_fix_is_asked_once_more_with_the_refusal(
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

    move = {"id": "MV-1", "task": "T-1", "kind": "drift_fix", "text": "A1 dropped",
            "payload": {"owner_words": "w", "module": "src/m.py", "cards": ["A1"]}}  # fmt: skip
    assert planner.drift_fix(cfg, move, ask) == "T-1x1: fix ticket queued for QA's ready review"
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
        drift, "sharers", lambda _c: {"A72": ["T-1 (me; builds f)", "T-2 (Units; builds g, h)"]}
    )
    text = drift.others_text(SimpleNamespace(), "T-1", ["A72", "A9"])
    assert text == "- A72: T-2 (Units; builds g, h)"
    assert drift.others_text(SimpleNamespace(), "T-1", ["A9"]).startswith("(no other ticket")


def test_a_badly_drifted_spec_is_written_again_and_a_small_one_repaired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner 2026-11-28: "why you and not pipeline ?": the pipeline routes each held spec."""
    cfg = SimpleNamespace(state_dir=tmp_path, stages=(), drift=SimpleNamespace(rewrite_over=6))
    monkeypatch.setattr(drift.pause, "waiting_for", lambda _c, _k: ["T-big", "T-small"])
    monkeypatch.setattr(drift.pause, "paused", lambda _c, _s: None)
    monkeypatch.setattr(drift.pause, "clear", lambda _c, _cause: None)
    monkeypatch.setattr(drift, "drifting_lines", lambda _c, t, _s: 8 if t == "T-big" else 2)
    done: list[str] = []
    drift.repair_waiting(
        cfg,
        lambda t: done.append(f"repair {t}") or True,
        lambda t: done.append(f"rewrite {t}") or True,
    )
    assert done == ["rewrite T-big", "repair T-small"]
