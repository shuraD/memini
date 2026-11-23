"""``skeleton-stats <scope> [--compare DIR]``: the stage's numbers in one summary.

Owner 2026-11-23.

Machine only. ``STATS-<scope>.md`` next to the documents holds one table ``| Name | Pipeline |
Baseline | What the number means |``; every number is counted from table rows; the baseline
counts the same-named documents of DIR (``None`` without DIR, or where a document has no such
value); a row per step says done or not done and its check's problem count; the meanings come
from ``[skeleton.stats]``. Every step command rewrites it, and so does the automatic chain
after each step.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_one_by_one import _flow
from tests.gates.test_orchestrator_skeleton_steps_flow import STEPS
from tools.orchestrator import cli, config, skeleton, skeletonstats

LIBRARY = (
    "| Id | Function | What it does | Provided by | Verdict | Lines saved |\n"
    "|---|---|---|---|---|---|\n"
    "| F1 | load_schema | reads | yaml.safe_load | USE THE LIBRARY: yaml | 12 |\n"
    "| F2 | save | writes | none found: neo4j | KEEP | 0 |\n"
)
REUSE = (
    "| Finding | Pass | Rows | Why the same | Proposed function | Lines saved | Sure |\n"
    "|---|---|---|---|---|---|---|\n| R1 | 1 | F1, F2 | both read | read | 5 | yes |\n\n"
    "| Old functions | Row |\n|---|---|\n| was_a | F1 |\n| was_b | F2 |\n"
)


def _stats(path: Path) -> dict[str, list[str]]:
    """Return the stats table: name -> (pipeline, baseline, meaning)."""
    return {r[0]: r[1:] for r in skeleton.table(path, skeletonstats.HEADER)}


def test_each_step_command_rewrites_the_summary_counted_from_table_rows(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule: after each step command the summary says which steps are done and counts the
    documents' rows; without --compare the baseline is None; meanings come from the config."""
    f = _flow(enqueue_cfg, monkeypatch, auto=False)
    f.draft()
    argv = ["--config-json", json.dumps(f.over)]
    out = f.cfg.skeleton.dir / "STATS-baseline.md"
    cli.main(["schema-census", "baseline", *argv])
    got = _stats(out)
    assert got["Step skeleton"][0] == "done, 0 problems"
    assert got["Step schema-census"][0].startswith("done, ")  # done once taken
    assert got["Step schema-review"][0].startswith("not done, ")
    assert "Library functions reviewed" not in got  # no library document yet
    for step in STEPS[1:]:
        cli.main([step, "baseline", *argv])
    got = _stats(out)
    assert got["Functions"][:2] == ["2", "None"]
    assert (got["Files"][0], got["Cards covered"][0], got["Top callers"][0]) == ("2", "3", "1")
    assert got["Functions with no card"][0] == "0"
    rows = skeleton.table(f.cfg.skeleton.doc("schema", "baseline"), ("Item", "Source"))
    assert got["Schema item rows"][0] == str(len(rows))
    assert got["Library functions reviewed"][0] == "0"  # the fake writes only 'Why not reviewed'
    assert got["Reuse open findings"][0] == "0"
    for step in STEPS:
        assert got[f"Step {step}"][:2] == ["done, 0 problems", "None"]
    texts = f.cfg.skeleton.stats
    assert got["Functions"][2] == texts["Functions"]
    assert got["Step reuse-review"][2] == texts["Step"].format(value="reuse-review")
    assert "stats: " in capsys.readouterr().out


def test_compare_counts_the_same_named_documents_of_another_folder(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Rule: --compare DIR fills Baseline from DIR's documents of the same names: verdict
    counts, lines saved, findings and past merges from their tables; None where DIR has no
    such document."""
    f = _flow(enqueue_cfg, monkeypatch, auto=False)
    f.draft()
    base = tmp_path / "baseline"
    base.mkdir()
    shutil.copy(f.cfg.skeleton.doc("skeleton", "baseline"), base)
    (base / f.cfg.skeleton.doc("libraries", "baseline").name).write_text(LIBRARY)
    (base / f.cfg.skeleton.doc("reuse", "baseline").name).write_text(REUSE)
    argv = ["--config-json", json.dumps(f.over)]
    assert cli.main(["skeleton-stats", "baseline", "--compare", str(base), *argv]) == 0
    assert "| Name | Pipeline | Baseline | What the number means |" in capsys.readouterr().out
    got = _stats(f.cfg.skeleton.dir / "STATS-baseline.md")
    assert got["Functions"][:2] == ["2", "2"]
    assert got["Library functions reviewed"][:2] == ["None", "2"]
    assert got["Library verdict USE THE LIBRARY"][:2] == ["None", "1"]
    assert got["Library verdict KEEP"][:2] == ["None", "1"]
    assert got["Library lines saved"][:2] == ["None", "12"]
    assert got["Reuse open findings"][:2] == ["None", "1"]
    assert got["Reuse past merges"][:2] == ["None", "2"]
    assert "Schema item rows" not in got  # neither folder has a schema document
    assert got["Library verdict KEEP"][2] == "library review rows with the verdict KEEP"
