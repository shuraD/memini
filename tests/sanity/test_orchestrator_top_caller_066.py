"""B-orchestrator-066: a top caller ending in punctuation after it is no host (baseline-17-10)."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config, enqueue

ROOT = Path(__file__).resolve().parents[2]


def test_a_top_caller_followed_by_punctuation_is_the_caller(tmp_path: Path) -> None:
    cfg = config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "s")}, env={})
    text = "Context: c. Acceptance: a. Done: d. Top caller: memini.cli:ask, then it prints."
    found = enqueue.problems(cfg, enqueue.Ticket("T-1", "m.py", (), "", text))
    assert not any("memini.cli:ask, then it prints." in p or "is not <dotted" in p for p in found)
