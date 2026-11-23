"""``schema-review <scope>`` is one model run of its own on the current documents (item 3).

It runs only after the skeleton passes its check with Reads and Writes declared, from its own
prompt file and budget, may write only the schema document, and fills only What it is for, Card
and Reader kind: after the run the machine writes its own cells again, so a dropped row comes
back and a verdict of the model's is replaced by the machine's. Only the agent run is replaced.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_rw import RW_GOOD
from tests.gates.test_orchestrator_skeleton_stage import GOOD, SIZES, VERSIONS
from tools.orchestrator import cli, config, schemausage, skeletonstage, state
from tools.orchestrator.executor import Result


class Review:
    """The scope's documents, and the author's agent replaced by an editor of the schema rows."""

    def __init__(self, base: config.Config, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
        base.version_file.write_text(VERSIONS)
        self.over: dict[str, Any] = {
            "repo": str(base.repo),
            "cards_dir": str(base.cards_dir),
            "state_dir": str(base.state_dir),
            "layout": {"layers": ["memini"]},  # this project's code sits in src/memini/
        }
        self.cfg = config.load_config(base.repo, overrides=self.over)
        for store in self.cfg.inventory.stores:  # no live store in a test
            monkeypatch.delenv(store.uri_env, raising=False)
        self.cfg.skeleton.dir.mkdir(parents=True, exist_ok=True)
        self.cfg.skeleton.doc("skeleton", "baseline").write_text(text + SIZES)  # with its sizes
        self.calls: list[tuple[list[str], str]] = []
        monkeypatch.setattr(skeletonstage, "executor_for", lambda *_: self)

    def run(self, argv: Sequence[str], *, stdin: str | None = None, **_: object) -> Result:
        """Stand in for the agent: fill every row, drop the Chunk row, claim KEEP everywhere."""
        self.calls.append((list(argv), stdin or ""))
        doc = self.cfg.skeleton.doc("schema", "baseline")
        rows = schemausage.doc_rows(doc)
        for row in rows.values():
            row.update({"What it is for": "Used.", "Card": "A1", "Reader kind": "decides"})
            row["Verdict"] = "KEEP"
        rows.pop("Chunk")
        kept = schemausage.load(self.cfg, "baseline")
        assert kept is not None
        head, _sep, rest = doc.read_text().partition(schemausage.START)
        new = schemausage.section(list(rows.values()), kept[1])
        doc.write_text(head + new + rest.partition(schemausage.END)[2])
        return Result(0, "done", "")


def test_the_review_is_its_own_run_and_the_machine_keeps_its_cells(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: schema-census writes the rows with no run; schema-review is one run of its own
    prompt and budget that may write only the schema document; afterwards a dropped row is back
    and every verdict is the machine's."""
    r = Review(enqueue_cfg, monkeypatch, RW_GOOD)
    assert skeletonstage.run_step(r.cfg, "baseline", [], "schema-census")
    assert r.calls == []
    found = skeletonstage.run_step(r.cfg, "baseline", [], "schema-review")

    ((argv, prompt),) = r.calls
    step = r.cfg.skeleton.step["schema-review"]
    assert argv[argv.index("--max-budget-usd") + 1] == step.budget_usd
    assert "You review the schema usage proof of one scope" in prompt
    assert str(schemausage.path(r.cfg, "baseline")) in prompt
    assert "docs-check baseline --step schema-review" in prompt
    guard = json.loads(
        (r.cfg.state_dir / "runs" / "skeleton-baseline" / "01-guard.json").read_text()
    )
    assert guard["writable"] == ["SCHEMA-USAGE-baseline.md"]

    rows = schemausage.doc_rows(r.cfg.skeleton.doc("schema", "baseline"))
    assert rows["Chunk"]["What it is for"] == ""  # back, with the review's cells empty
    assert rows["Chunk"]["Verdict"] == "PROPOSE REMOVE"  # no new reader: not the model's KEEP
    assert rows["Entity.name"]["Verdict"] == "KEEP"  # read by F1, kind decides
    assert any("item Chunk: What it is for is empty" in p for p in found)
    assert all(p.startswith("SCHEMA-USAGE-baseline.md: ") for p in found)
    steps = state.ops_rows(r.cfg, skeletonstage.task("baseline"), "skeleton_step")
    assert [s["details"]["step"] for s in steps] == ["schema-census", "schema-review"]


def test_a_step_waits_for_the_skeleton_to_pass(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: a step does not run while the skeleton fails its check (here: rows without Reads
    and Writes); nothing is written."""
    r = Review(enqueue_cfg, monkeypatch, GOOD)
    found = skeletonstage.run_step(r.cfg, "baseline", [], "schema-review")
    assert "fails its check" in found[0]
    assert any("no Reads and Writes columns" in p for p in found)
    assert r.calls == []
    assert not r.cfg.skeleton.doc("schema", "baseline").exists()


def test_the_command_runs_the_step_alone(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule: schema-review and docs-check are commands of their own; exit 1 while the schema
    document has problems."""
    r = Review(enqueue_cfg, monkeypatch, RW_GOOD)
    argv = ["--config-json", json.dumps(r.over)]
    assert cli.main(["schema-census", "baseline", *argv]) == 0
    assert cli.main(["schema-review", "baseline", *argv]) == 1
    out = capsys.readouterr().out
    assert re.search(r"schema-review baseline: \d+ problems", out)
    assert cli.main(["docs-check", "baseline", "--step", "schema-review", *argv]) == 1
    assert "item Chunk: What it is for is empty" in capsys.readouterr().out
