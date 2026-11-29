"""The pipeline picks up its own fixes (B-orchestrator-061).

Owner 2026-11-29: "why it did not work alone ? why u hsoudl do manual things ?": a long batch
kept the code it started with, and a refused re-cut was never retried after its fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tools.orchestrator import config, moves, pause

ROOT = Path(__file__).resolve().parents[2]


def test_a_batch_of_moves_ends_when_the_code_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[str] = []
    stamps = iter(["v1", "v1", "v2", "v2"])
    monkeypatch.setattr(moves.state, "code_stamp", lambda: next(stamps))
    monkeypatch.setattr(moves, "mode", lambda _c, _r: "autonomous")
    batch = [{"id": "M1", "kind": "k"}, {"id": "M2", "kind": "k"}]
    monkeypatch.setattr(moves, "open_for", lambda _c, _r: batch)
    monkeypatch.setattr(moves, "get", lambda _c, mid: {"id": mid, "status": "open"})
    monkeypatch.setattr(moves, "resolve", lambda *_a: None)

    def handler(_cfg: Any, move: Any) -> str:
        served.append(move["id"])
        return "ok"

    assert moves.serve(object(), "planner", {"k": handler}, once=True) == 1  # type: ignore[arg-type]
    assert served == ["M1"]  # M2 waits for a fresh process with the new code


def test_a_refused_recut_waits_for_the_fix_of_its_cause() -> None:
    cfg = config.load_config(ROOT, overrides={"state_dir": "/nonexistent-state"}, env={})
    reason = "refused by the ready gate: dependencies are not acyclic: A -> B -> A"
    assert "ready:cycle" in pause.cause_ids(cfg, reason)
    assert "ready:input" in pause.cause_ids(cfg, "file src/x.py does not exist on main")
