"""Drift check: each unbuilt ticket and its spec against its capability lines (read only).

Owner 2026-11-27: "check Drift this is important otherwise we will not built wha tis expected ot
build , we should have capabilities that u should vladiate agaist it".
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tools.orchestrator import drift

ROOT = Path(__file__).resolve().parents[2]


def test_every_line_gets_a_verdict_and_the_summary_lists_what_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = SimpleNamespace(state_dir=tmp_path)
    line = SimpleNamespace(ticket="T-1", cards=("A1", "A2", "A3"), name="Embed entities")
    monkeypatch.setattr(drift, "tickets", lambda _c, _o: [(line, None)])
    monkeypatch.setattr(drift, "capability_row", lambda _c, cid: f"baseline | x | cap {cid}")
    monkeypatch.setattr(drift.engine, "render", lambda _c, _n, **kw: json.dumps(kw))
    monkeypatch.setattr(drift.state, "ops_log", lambda *_a, **_k: None)
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(
            {
                "lines": [
                    {"id": "A1", "verdict": "kept"},
                    {"id": "A2", "verdict": "weakened", "spec_says": "two vectors", "why": "x"},
                ]
            }
        )

    summary = drift.run(cfg, ask=ask, workers=1)
    text = summary.read_text()
    assert "cap A2" in prompts[0] and "not written one yet" in prompts[0]
    assert "| T-1 | A2 | weakened | two vectors |" in text
    assert "| T-1 | A3 | unanswered |" in text  # a line the agent skipped is never "kept"
    assert "| T-1 | A1 |" not in text
    report = json.loads((tmp_path / "drift" / "T-1.json").read_text())
    assert [r["verdict"] for r in report["lines"]] == ["kept", "weakened"]


def test_the_capability_row_is_read_whole_from_its_area_file(tmp_path: Path) -> None:
    caps = tmp_path / "capabilities"
    caps.mkdir()
    (tmp_path / "squads").mkdir()
    (caps / "archrag.md").write_text("| 7 | baseline | tag | does x | how x works | `a.py:f` |\n")
    cfg = SimpleNamespace(cards_dir=tmp_path / "squads")
    assert drift.capability_row(cfg, "A7") == "baseline | tag | does x | how x works | `a.py:f`"
    assert drift.capability_row(cfg, "A8") == ""
