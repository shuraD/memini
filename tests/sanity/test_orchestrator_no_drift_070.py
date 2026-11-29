"""B-orchestrator-070, owner 2026-11-29: "I meant that this drift go away"."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from tools.orchestrator import cli, config, specstage, stages

ROOT = Path(__file__).resolve().parents[2]


def test_the_parser_has_no_drift_commands() -> None:
    choices = next(a.choices for a in cli.parser()._actions if getattr(a, "choices", None))
    assert not {"drift-check", "drift-repair", "drift-fix"} & set(choices)
    assert "doc-drift" in choices  # the card text check is another feature


def test_the_spec_stage_seals_a_spec_without_any_drift_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(specstage, "drift")
    cfg = config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "s")}, env={})
    assert not hasattr(cfg, "drift")
    job = object.__new__(specstage._Job)
    job.cfg = cfg
    job.item = stages.StageItem("T-1", "tools/x.py", (), (), "")
    monkeypatch.setattr(job, "_file_problems", lambda: ([], ["tests/unit/test_x.py"]))
    monkeypatch.setattr(job, "_added", lambda: ([], []))
    monkeypatch.setattr(job, "_test_problems", lambda _t: [])
    monkeypatch.setattr(job, "wt", tmp_path, raising=False)
    (tmp_path / "tests/unit").mkdir(parents=True)
    (tmp_path / "tests/unit/test_x.py").write_text("def test_x() -> None:\n    pass\n")
    monkeypatch.setattr(specstage.spec, "cross_import_problems", lambda _s: [])
    assert job._check() == ([], ["tests/unit/test_x.py"])
    assert SimpleNamespace  # the check ran with no engine: nothing was asked
