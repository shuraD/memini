"""Generic layout rules for the planned code (owner 2026-11-23, item 7).

The limits (file 500 / 800 lines, function 30 / 60) and the generic forbidden names are the same
for every project: a project's config may only tighten them. A project configures its layers
(Memini: infra, core, extensions, from the bottom up). The architect's prompt states the rules
with the configured values; the check refuses a planned file above the file limit or without
its size row, a forbidden name, a file in no layer, and a row used by a row of a lower layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_review_docs import Writer
from tests.gates.test_orchestrator_skeleton_rw import HEAD_RW
from tools.orchestrator import cli, config, layout, skeleton, skeletonstage

INFRA = "src/app/infra/store.py"
CORE = "src/app/core/flow.py"
ROWS = (
    f"| F1 | {CORE} | run | def run(): | A1 | app.core.flow:run | - | - | - | x |\n"
    f"| F2 | {INFRA} | save | def save(): | A1 | app.core.flow:run | F1 | - | - | x |\n"
)
SIZES = (
    "\n| File | Why it exists | Rows | Lines on main | Estimated lines | Against the KPI |\n"
    "|---|---|---|---|---|---|\n"
    f"| {CORE} | the flow | F1 | 0 | 120 | ok |\n"
    f"| {INFRA} | the store | F2 | 0 | 300 | ok |\n"
)
GOOD = "# Skeleton\n\n" + HEAD_RW + ROWS + SIZES


def _cfg(tmp_path: Path, layout_over: dict[str, Any] | None = None) -> config.Config:
    repo = tmp_path / "r"
    repo.mkdir(exist_ok=True)
    over: dict[str, Any] = {"state_dir": str(tmp_path / "state")}
    if layout_over is not None:
        over["layout"] = layout_over
    return config.load_config(repo, overrides=over)


def _problems(tmp_path: Path, text: str) -> list[str]:
    doc = tmp_path / "SKELETON.md"
    doc.write_text(text)
    rows, _ = skeleton.read(doc)
    return layout.problems(_cfg(tmp_path), doc, rows)


def test_the_generic_limits_may_only_be_tightened(tmp_path: Path) -> None:
    """Rule: the defaults are 500 / 800 / 30 / 60 and utils, helpers, misc, common; a project
    may lower a number or add names, never raise a number or drop a name."""
    lay = _cfg(tmp_path).layout
    assert (lay.file_target, lay.file_limit, lay.function_target, lay.function_limit) == (
        500,
        800,
        30,
        60,
    )
    assert set(lay.forbidden_names) >= {"utils", "helpers", "misc", "common"}
    tight = _cfg(tmp_path, {"file_limit": 700, "extra_forbidden_names": ["base"]}).layout
    assert tight.file_limit == 700
    assert "base" in tight.forbidden_names
    for loose in ({"file_limit": 900}, {"function_target": 40}, {"forbidden_names": ["utils"]}):
        with pytest.raises(config.ConfigError, match=r"\[layout\]"):
            _cfg(tmp_path, loose)


def test_planned_files_in_their_layers_and_sizes_pass(tmp_path: Path) -> None:
    """Rule: files in configured layers, within the limit, used only from their own layer or
    above, pass."""
    over = {"layers": ["infra", "core", "extensions"]}
    doc = tmp_path / "SKELETON.md"
    doc.write_text(GOOD)
    rows, _ = skeleton.read(doc)
    assert layout.problems(_cfg(tmp_path, over), doc, rows) == []


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (CORE, "src/app/core/utils.py", "'utils' is a forbidden generic name"),
        (CORE, "src/app/core/helpers/flow.py", "'helpers' is a forbidden generic name"),
        (CORE, "src/app/flow.py", "src/app/flow.py: in no layer"),
        (f"| {INFRA} | the store | F2 | 0 | 300 | ok |\n", "", "no row in the size budget table"),
        ("| 0 | 300 |", "| 0 | about 300 |", "is not a number"),
        ("| 0 | 300 |", "| 0 | 801 |", "above the limit of 800"),
    ],
)
def test_each_layout_rule_names_its_file(tmp_path: Path, old: str, new: str, expected: str) -> None:
    """Rule: a forbidden name (file or package), a file in no layer, a missing, unreadable or
    too large size estimate are refused, naming the file."""
    assert old in GOOD
    found = _problems(tmp_path, GOOD.replace(old, new))
    assert any(expected in p for p in found), found


def test_a_lower_layer_never_calls_a_higher_one(tmp_path: Path) -> None:
    """Rule: a core row used by an infra row is against the import direction."""
    text = GOOD.replace("| app.core.flow:run | - |", "| app.core.flow:run | F2 |")
    found = _problems(tmp_path, text)
    assert found == [
        "line 5 F1 src/app/core/flow.py run: used by F2 of the lower layer infra, "
        "against the import direction"
    ]


def test_the_architect_is_told_the_rules_with_the_configured_values(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule: the skeleton prompt carries the limits, the forbidden names (the project's added)
    and the layers from config; layout-check runs alone."""
    w = Writer(enqueue_cfg, monkeypatch)
    over = {
        "repo": str(w.cfg.repo),
        "cards_dir": str(w.cfg.cards_dir),
        "state_dir": str(w.cfg.state_dir),
        "layout": {"extra_forbidden_names": ["base"], "layers": ["low", "high"]},
        "skeleton": {"steps": []},  # the single run, whose skeleton is the Writer's RW_GOOD
    }
    w.cfg = config.load_config(w.cfg.repo, overrides=over)
    skeletonstage._run(w.cfg, "baseline", [], "none")
    ((_, prompt),) = w.calls
    assert "aims at 500 lines and never passes 800" in prompt
    assert "aims at 30 lines and never passes 60" in prompt
    assert "utils, helpers, misc, common, base" in prompt
    assert "the layers from the bottom up: low, high" in prompt
    assert "$layout_rules" not in prompt
    assert cli.main(["layout-check", "baseline", "--config-json", json.dumps(over)]) == 1
    assert "in no layer (low, high)" in capsys.readouterr().out
