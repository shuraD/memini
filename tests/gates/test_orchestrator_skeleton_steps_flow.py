"""With ``[skeleton] steps`` the stage runs skeleton, census, schema, library and reuse in order.

Owner 2026-11-23, item 8: the draft writes the skeleton alone; once it passes its own check the
configured steps run in their order, each its own run (the census with no run), then the whole
check decides between the reviewer and the owner. A step whose document fails gets one automatic
revision. Each command still works alone. Only the agent runs are replaced.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_rw import RW_GOOD
from tests.gates.test_orchestrator_skeleton_stage import VERSIONS
from tools.orchestrator import (
    cli,
    config,
    layout,
    moves,
    schemausage,
    skeleton,
    skeletonstage,
    state,
)
from tools.orchestrator.executor import Result

STEPS = ["schema-census", "schema-review", "library-review", "reuse-review"]
SIZES = (
    "\n| File | Why it exists | Rows | Lines on main | Estimated lines | Against the KPI |\n"
    "|---|---|---|---|---|---|\n"
    "| src/memini/mod.py | the schema | F1 | 2 | 40 | ok |\n"
    "| src/memini/new.py | the writer | F2 | 0 | 60 | ok |\n"
)
F2_VERDICT = "| F2 | save | it calls the store through F1 | none found: neo4j | KEEP | 0 |\n"
LIBRARY = (  # owner 2026-11-23: a row that does work gets a verdict (KEEP is one)
    "| Id | Function | What it does | Provided by | Verdict | Lines saved |\n"
    "|---|---|---|---|---|---|\n"
    "| F1 | load_schema | it reads one file | none found: yaml | KEEP | 0 |\n"
    + F2_VERDICT
    + "\n| Verdict | Count |\n|---|---|\n| KEEP | 2 |\n"
)
REUSE = "# Reuse review\n\nNo finding: F1 and F2 do different work.\n"


class Flow:
    """The scope, every step configured, and the agent replaced by a writer per document."""

    def __init__(self, base: config.Config, monkeypatch: pytest.MonkeyPatch) -> None:
        base.version_file.write_text(VERSIONS)
        schema = base.repo.parent / "flow-schema.yaml"  # only the items the skeleton declares
        schema.write_text(
            "nodes:\n  Entity:\n    properties: [name]\n"
            "relationships:\n  HAS_CHUNK:\n    properties: [order]\n"
        )
        self.over: dict[str, Any] = {
            "repo": str(base.repo),
            "cards_dir": str(base.cards_dir),
            "state_dir": str(base.state_dir),
            "skeleton": {"steps": STEPS, "pre_steps": []},
            "layout": {"layers": ["memini"]},
            "schema_census": {"files": [str(schema)]},
        }
        self.cfg = config.load_config(base.repo, overrides=self.over)
        for store in self.cfg.inventory.stores:  # no live store in a test
            monkeypatch.delenv(store.uri_env, raising=False)
        self.library = LIBRARY
        self.runs: list[str] = []
        monkeypatch.setattr(skeletonstage, "executor_for", lambda *_: self)

    def run(self, argv: Sequence[str], *, stdin: str | None = None, **_: object) -> Result:
        """Write the one document the run may write, as its step would."""
        guard = sorted((self.cfg.state_dir / "runs" / "skeleton-baseline").glob("*-guard.json"))
        (writable,) = json.loads(guard[-1].read_text())["writable"]
        doc = self.cfg.skeleton.dir / writable
        self.runs.append(writable.split("-")[0])
        if writable.startswith("SKELETON"):
            doc.write_text(RW_GOOD + SIZES)
        elif writable.startswith("SCHEMA"):
            rows = schemausage.doc_rows(doc)
            for row in rows.values():
                row.update({"What it is for": "Used.", "Card": "A1", "Reader kind": "decides"})
            kept = schemausage.load(self.cfg, "baseline")
            assert kept is not None
            head, _sep, rest = doc.read_text().partition(schemausage.START)
            new = schemausage.section(list(rows.values()), kept[1])
            doc.write_text(head + new + rest.partition(schemausage.END)[2])
        elif writable.startswith("LIBRARY"):
            doc.write_text(self.library)
        else:
            doc.write_text(REUSE)
        assert "--settings" in argv and stdin is not None
        return Result(0, "done", "")

    def draft(self) -> None:
        argv = ["--config-json", json.dumps(self.over)]
        assert cli.main(["skeleton-draft", "baseline", *argv]) == 0
        assert moves.serve(self.cfg, "architect", cli.HANDLERS["architect"], once=True) == 1

    def rows(self, action: str) -> list[dict[str, Any]]:
        return state.ops_rows(self.cfg, skeletonstage.task("baseline"), action)


def test_the_steps_run_in_order_then_the_reviewer_is_asked(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: skeleton, census (no run), schema review, library review, reuse review, each once,
    then the whole check passes and the reviewer gets the move."""
    f = Flow(enqueue_cfg, monkeypatch)
    f.draft()
    assert f.runs == ["SKELETON", "SCHEMA", "LIBRARY", "REUSE"]
    assert [r["details"]["step"] for r in f.rows("skeleton_step")] == STEPS
    assert skeletonstage.check(f.cfg, "baseline", [])[2] == []
    assert [(m["kind"], m["from"]) for m in moves.open_for(f.cfg, "vp-rnd")] == [
        ("skeleton_review", "architect")
    ]


def test_a_failing_step_gets_one_revision_then_the_owner(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: a step whose document fails its check runs once more; if it still fails, the owner
    gets the problems and the reviewer is not asked; the other steps still run."""
    f = Flow(enqueue_cfg, monkeypatch)
    f.library = LIBRARY.replace(F2_VERDICT, "")
    f.draft()
    assert f.runs == ["SKELETON", "SCHEMA", "LIBRARY", "LIBRARY", "REUSE"]
    assert moves.open_for(f.cfg, "vp-rnd") == []
    inbox = f.cfg.inbox.read_text()
    assert "row F2 is in neither the verdict table nor 'Why not reviewed'" in inbox


def test_flow_check_lists_the_step_commands_and_prompts(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule: step 2 of flow-check names every step command, its prompt and the checks."""
    f = Flow(enqueue_cfg, monkeypatch)
    assert cli.main(["flow-check", "--config-json", json.dumps(f.over)]) == 0
    out = capsys.readouterr().out
    for name in [*STEPS, "schema-check", "docs-check", "layout-check"]:
        assert f"  command {name}: ok" in out
    for name in ["architect_schema", "architect_library", "architect_reuse", "rules_reuse"]:
        assert f"  prompt {name}.txt: ok" in out


def test_another_table_after_a_blank_line_ends_the_function_table(tmp_path: Path) -> None:
    """Rule: the size budget table right after the function rows (a blank line between) is its
    own table, not rows of the function table; a blank line inside the function table is not."""
    doc = tmp_path / "SKELETON.md"
    first, second = RW_GOOD.rstrip("\n").rsplit("\n", 1)
    doc.write_text(first + "\n\n" + second + "\n" + SIZES)
    rows, bad = skeleton.read(doc)
    assert bad == []
    assert [r.id for r in rows] == ["F1", "F2"]
    assert [c[0] for c in skeleton.table(doc, layout.SIZE)] == [
        "src/memini/mod.py",
        "src/memini/new.py",
    ]
