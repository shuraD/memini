"""B-orchestrator-064, owner 2026-11-29: a re-cut never sets a sealed spec and its hidden tests
aside; ``restore`` puts a set-aside spec and hold-out back ("why not to return the old one ?")."""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.orchestrator import config, enqueue, gates, planner, specstage, stages

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools/not_a_code_queue_module.py"  # matches no squad queue: the test's own queue


def test_a_recut_keeps_the_sealed_spec_and_restore_puts_one_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    over = {
        "state_dir": str(tmp_path / "state"),
        "holdout_dir": str(tmp_path / "hold"),
        "spec_dir": str(tmp_path / "specs"),
        "queue": str(tmp_path / "queue.txt"),
    }
    cfg = config.load_config(ROOT, overrides=over, env={})
    monkeypatch.setattr(planner.gitops, "set_aside", lambda *_a, **_k: None)
    spec = specstage.spec_path(cfg, stages.StageItem("T-9", MODULE, (), (), ""))
    spec.parent.mkdir(parents=True)
    spec.write_text("the sealed spec")
    hold = gates.holdout_dir(cfg, "T-9")
    hold.mkdir(parents=True)
    (hold / "test_t9.py").write_text("def test_x() -> None:\n    pass\n")

    planner._supersede(cfg, enqueue.Ticket("T-9", MODULE, (), "", "a ticket"), "re-cut", "MV-1")
    assert spec.read_text() == "the sealed spec"  # kept, not set aside
    assert gates.has_holdout(cfg, "T-9")
    assert stages.StageState(cfg, cfg.stages[0].name).status("T-9") == stages.DONE
    assert "T-9" in cfg.queue.read_text()  # handed to code unchanged

    spec.rename(spec.with_name(f"{spec.name}.superseded-MV-0"))
    hold.rename(hold.with_name(f"{hold.name}.superseded-MV-0"))
    assert "restored" in planner.restore(cfg, "T-9", MODULE, "", "owner: restore")
    assert spec.read_text() == "the sealed spec"
    assert gates.has_holdout(cfg, "T-9")
    assert "nothing restored" in planner.restore(cfg, "T-9", MODULE, "", "owner: restore")
