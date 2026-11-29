"""B-orchestrator-068, owner 2026-11-29: drift repair and spec rewrite run only by command."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config

ROOT = Path(__file__).resolve().parents[2]


def test_no_automatic_repair_or_rewrite(tmp_path: Path) -> None:
    cfg = config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "state")}, env={})
    assert cfg.drift.repair is False  # the runners' lift never repairs by itself
    assert cfg.drift.rewrite_over == 0  # no spec is set aside for a rewrite by itself
