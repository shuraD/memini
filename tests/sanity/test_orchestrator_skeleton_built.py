"""B-orchestrator-048: the merge step lists the skeleton rows a ticket built.

baseline-03-20, -03-21 and -03-25 built stub rows without listing them in the stub tests'
IMPLEMENTED sets, and main went red (28 tests); the squash commit now records the rows.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from tools.orchestrator import config, gitops, pipeline, split

ROOT = Path(__file__).resolve().parents[2]


def test_the_squash_records_the_rows_the_ticket_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gitops.git(tmp_path, "init", "-q")
    cfg = dataclasses.replace(
        config.load_config(ROOT, env={}), skeleton_built_file="tests/unit/built.txt"
    )
    run = object.__new__(pipeline._Run)
    run.cfg, run.task_id, run.merge_wt = cfg, "T-1", tmp_path
    (tmp_path / "tests/unit").mkdir(parents=True)
    (tmp_path / "tests/unit/built.txt").write_text("src/a.py old\n", encoding="utf-8")
    monkeypatch.setattr(split, "built", lambda _c, _t: ("src/b.py Cls.run", "src/a.py old"))
    run._record_built()
    assert (tmp_path / "tests/unit/built.txt").read_text() == "src/a.py old\nsrc/b.py Cls.run\n"
    staged = gitops.out(tmp_path, "diff", "--cached", "--name-only").split()
    assert staged == ["tests/unit/built.txt"]
    assert run._built_file() == ("tests/unit/built.txt",)
