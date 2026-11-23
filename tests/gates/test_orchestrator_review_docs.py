"""The library usage review and the reuse review are separate steps with checks (item 5).

``library-review`` and ``reuse-review`` each run once on their own prompt file and budget and
may write only their own document. The library review lists every skeleton row id once (no
range, no list) in the verdict table or the not-reviewed table, with a known verdict citing an
inventory entry or ``none found: <searched>``, and summary counts equal to the rows. Each reuse
finding names at least two existing rows, carries no ``was:`` merge and saves a number of lines.
Only the agent run is replaced.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_rw import RW_GOOD
from tests.gates.test_orchestrator_skeleton_stage import SIZES, VERSIONS
from tools.orchestrator import config, inventory, reviewdocs, skeleton, skeletonstage
from tools.orchestrator.executor import Result

ROWS = [
    skeleton.Row(1, "src/a.py", "load", "def load():", (), (), "", "F1"),
    skeleton.Row(2, "src/a.py", "save", "def save():", (), (), "", "F2"),
    skeleton.Row(3, "src/b.py", "find", "def find():", (), (), "calls F1", "F3"),  # a stub
]
LIBRARY = """# Library usage

| Id | Function | What it does | Provided by | Verdict | Lines saved |
|---|---|---|---|---|---|
| F1 | load | reads the schema | pyyaml/yaml:safe_load | ALREADY USES IT | 0 |
| F2 | save | writes nodes | neo4j:apoc.merge.node | USE THE LIBRARY | 20 |

| Id | Why not reviewed |
|---|---|
| F3 | it touches no data store and no package |

Summary:

| Verdict | Count |
|---|---|
| ALREADY USES IT | 1 |
| USE THE LIBRARY | 1 |
"""
REUSE = """# Reuse review

| Finding | Pass | Rows | Why the same | Proposed function | Lines saved | Sure |
|---|---|---|---|---|---|---|
| R1 | 2 | F1, F2 | both read one file | F1 load(path) | 12 | SURE |

| Old functions | Row |
|---|---|
| read_all, read_one | F1 |
"""


def _cfg(tmp_path: Path) -> config.Config:
    repo = tmp_path / "r"
    repo.mkdir(exist_ok=True)
    return config.load_config(repo, overrides={"state_dir": str(tmp_path / "state")})


def _library(tmp_path: Path, text: str) -> list[str]:
    doc = tmp_path / "LIBRARY.md"
    doc.write_text(text)
    return reviewdocs.library_problems(_cfg(tmp_path), doc, ROWS)


def _reuse(tmp_path: Path, text: str) -> list[str]:
    doc = tmp_path / "REUSE.md"
    doc.write_text(text)
    return reviewdocs.reuse_problems(_cfg(tmp_path), doc, ROWS)


def test_good_reviews_pass(tmp_path: Path) -> None:
    """Rule: complete documents pass; a second table after a blank line is its own table."""
    assert _library(tmp_path, LIBRARY) == []
    assert _reuse(tmp_path, REUSE) == []


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("| F3 | it touches", "| F3-F4 | it touches", "'F3-F4' is not one row id"),
        ("| F3 | it touches", "| F3, F1 | it touches", "'F3, F1' is not one row id"),
        ("| F3 | it touches no data store and no package |\n", "", "row F3 is in neither"),
        ("| F3 | it touches", "| F1 | it touches", "row F1 is listed 2 times"),
        ("| ALREADY USES IT | 0 |", "| MAYBE | 0 |", "verdict 'MAYBE' is not one of"),
        ("pyyaml/yaml:safe_load", "the yaml package", "cites no inventory entry"),
        ("pyyaml/yaml:safe_load", "none found:", "names nothing searched"),
        ("| F3 | it touches no data store and no package |", "| F3 | - |", "no reason"),
        ("| USE THE LIBRARY | 1 |", "| USE THE LIBRARY | 3 |", "summary: USE THE LIBRARY"),
    ],
)
def test_each_library_rule_is_checked(tmp_path: Path, old: str, new: str, expected: str) -> None:
    """Rule: one row per skeleton id (no ranges or lists, none missing or doubled), a known
    verdict citing an inventory entry or 'none found: <searched>', counts equal to the rows."""
    assert old in LIBRARY
    found = _library(tmp_path, LIBRARY.replace(old, new))
    assert any(expected in p for p in found), found


def test_a_citation_must_be_in_the_inventory_once_it_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: with the inventory built, a cited entry it lacks is refused."""
    inv: dict[str, Any] = {
        "distributions": {"pyyaml": {"modules": {"yaml": ["safe_load"]}}},
        "stores": {"neo4j": {"results": {"q": [{"name": "apoc.merge.node"}]}}},
    }
    monkeypatch.setattr(inventory, "load", lambda _cfg: inv)
    assert _library(tmp_path, LIBRARY) == []
    found = _library(tmp_path, LIBRARY.replace("apoc.merge.node", "apoc.nothing"))
    assert found == ["row F2: Provided by cites neo4j:apoc.nothing, which is not in the inventory"]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("| F1, F2 |", "| F1 |", "names fewer than 2 existing rows"),
        ("| F1, F2 |", "| F1, F9 |", "F9 is not a row of the skeleton"),
        ("both read one file", "was: read_all and read_one", "a past merge (was:)"),
        ("| 12 |", "| about 12 |", "lines saved 'about 12' is not a number"),
        ("| read_all, read_one | F1 |", "| read_all | F7 |", "row 'F7' is not a row"),
    ],
)
def test_each_reuse_rule_is_checked(tmp_path: Path, old: str, new: str, expected: str) -> None:
    """Rule: a finding names at least two existing rows, never a was: merge, and a number of
    lines saved; a past merge names an existing row."""
    found = _reuse(tmp_path, REUSE.replace(old, new))
    assert any(expected in p for p in found), found


class Writer:
    """The author's agent replaced: it writes the step's document with a fixed text."""

    def __init__(self, base: config.Config, monkeypatch: pytest.MonkeyPatch) -> None:
        base.version_file.write_text(VERSIONS)
        over: dict[str, Any] = {
            "repo": str(base.repo),
            "cards_dir": str(base.cards_dir),
            "state_dir": str(base.state_dir),
            "layout": {"layers": ["memini"]},  # this project's code sits in src/memini/
        }
        self.over = over
        self.cfg = config.load_config(base.repo, overrides=over)
        self.cfg.skeleton.dir.mkdir(parents=True, exist_ok=True)
        self.cfg.skeleton.doc("skeleton", "baseline").write_text(RW_GOOD + SIZES)
        self.calls: list[tuple[list[str], str]] = []
        self.text = ""
        monkeypatch.setattr(skeletonstage, "executor_for", lambda *_: self)

    def run(self, argv: Sequence[str], *, stdin: str | None = None, **_: object) -> Result:
        self.calls.append((list(argv), stdin or ""))
        guard = sorted((self.cfg.state_dir / "runs" / "skeleton-baseline").glob("*-guard.json"))
        writable = json.loads(guard[-1].read_text())["writable"]
        if len(writable) == 1:  # a step's run, or the skeleton run of the separate steps
            (self.cfg.skeleton.dir / writable[0]).write_text(self.text)
        return Result(0, "done", "")


@pytest.mark.parametrize(
    ("step", "text", "own"),
    [
        ("library-review", LIBRARY, "The library usage review:"),
        ("reuse-review", REUSE, "The reuse review:"),
    ],
)
def test_each_review_is_its_own_run_writing_only_its_document(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    text: str,
    own: str,
) -> None:
    """Rule: the step runs once, from its own prompt file and rules, on its own budget, may write
    only its own document, and its check is returned (F1 and F2 are the skeleton's rows)."""
    w = Writer(enqueue_cfg, monkeypatch)
    w.text = text.replace("| F3 | it touches no data store and no package |\n", "")
    for cite in ("pyyaml/yaml:safe_load", "neo4j:apoc.merge.node"):  # no inventory dependence
        w.text = w.text.replace(cite, "none found: yaml, merge")
    found = skeletonstage.run_step(w.cfg, "baseline", [], step)

    ((argv, prompt),) = w.calls
    st = w.cfg.skeleton.step[step]
    kind = st.document
    assert argv[argv.index("--max-budget-usd") + 1] == st.budget_usd
    assert own in prompt and "The skeleton document:" not in prompt
    assert f"docs-check baseline --step {step}" in prompt
    head, _, written = w.cfg.skeleton.doc(kind, "baseline").read_text().partition("\n")
    assert head.startswith(f"<!-- prompt-fingerprint: {st.prompt} sha256:")  # item 6
    assert written == w.text
    if step == "library-review":
        assert f"--names-from {w.cfg.skeleton.doc(kind, 'baseline')}" in prompt
    assert found == []


def test_the_skeleton_run_is_told_the_rules_only_when_it_writes_every_document(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: with no steps configured the skeleton run follows the library and reuse rules; with
    steps it is told that later steps write those documents and it may write only its own."""
    w = Writer(enqueue_cfg, monkeypatch)
    w.text = RW_GOOD
    w.cfg = config.load_config(w.cfg.repo, overrides={**w.over, "skeleton": {"steps": []}})
    skeletonstage._run(w.cfg, "baseline", [], "none")
    over = {"skeleton": {"steps": ["library-review", "reuse-review"]}}
    stepped = config.load_config(
        w.cfg.repo,
        overrides={
            "repo": str(w.cfg.repo),
            "cards_dir": str(w.cfg.cards_dir),
            "state_dir": str(w.cfg.state_dir),
            **over,
        },
    )
    monkeypatch.setattr(w, "cfg", stepped)
    skeletonstage._run(stepped, "baseline", [], "none")
    single, separate = (p for _, p in w.calls)
    assert "The library usage review:" in single and "The reuse review:" in single
    assert "The library usage review:" not in separate
    assert "library-review, reuse-review" in separate
