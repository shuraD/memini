"""A document records the fingerprint of its prompt; a changed prompt redrafts it (item 6).

Every document a model run writes starts with ``<!-- prompt-fingerprint: <prompt> sha256:<hash>
-->``, the hash of the prompt files the run was written from. When the recorded fingerprint
differs from the current one, that document's step moves it to the history and runs as the
first draft instead of a revision; a document with no fingerprint is revised as before. Only
the agent run is replaced.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_review_docs import REUSE, Writer
from tests.gates.test_orchestrator_skeleton_stage import GOOD, Stage
from tools.orchestrator import config, layout, schemausage, skeletonstage, skeletonsteps, state
from tools.orchestrator.executor import Result

MOVED = "skeleton_moved_to_history"
STEP_NAMES = ("schema-census", "schema-review", "library-review", "reuse-review")


def _own_prompts(s: Stage | Writer, tmp_path: Path) -> Path:
    """Give the stage a copy of the prompts it may change; return the copy's folder."""
    prompts = tmp_path / "prompts"
    shutil.copytree(s.cfg.prompts_dir, prompts)
    over = {
        "repo": str(s.cfg.repo),
        "cards_dir": str(s.cfg.cards_dir),
        "state_dir": str(s.cfg.state_dir),
        "prompts_dir": str(prompts),
        "layout": {"layers": ["memini"]},  # this project's code sits in src/memini/
        # a Stage test is about the single run's four documents; a Writer test runs one step
        "skeleton": {
            "steps": [] if isinstance(s, Stage) else list(STEP_NAMES),
            "pre_steps": [],
        },
    }
    s.cfg = config.load_config(s.cfg.repo, overrides=over)
    if isinstance(s, Stage):
        s.over = ["--config-json", json.dumps(over)]
    return prompts


def _draft(s: Stage) -> None:
    assert s.cli("skeleton-draft", "baseline") == 0
    assert s.serve("architect") == 1


def test_every_document_of_the_run_records_its_prompt_fingerprint(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rule: after the single run every document starts with the fingerprint of the skeleton
    prompt and the rules it includes."""
    s = Stage(enqueue_cfg, monkeypatch, GOOD)
    _own_prompts(s, tmp_path)
    _draft(s)
    sk = s.cfg.skeleton
    files = skeletonsteps.prompt_files(s.cfg, skeletonsteps.SKELETON, skeletonstage.PROMPT)
    assert files == [skeletonstage.PROMPT, layout.PROMPT, *sk.single_run_rules]
    value = skeletonsteps.fingerprint(s.cfg, files)
    assert value.startswith("architect_skeleton sha256:")
    assert {skeletonsteps.recorded(sk.doc(k, "baseline")) for k in sk.documents} == {value}


@pytest.mark.parametrize("changed", ["architect_skeleton", "rules_library"])
def test_a_changed_prompt_redrafts_every_document_of_its_run_from_nothing(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changed: str,
) -> None:
    """Rule: when a prompt file of the run changed, the next draft moves the documents to the
    history (a row says why) and is the first draft; the new documents record the new hash."""
    s = Stage(enqueue_cfg, monkeypatch, GOOD)
    prompts = _own_prompts(s, tmp_path)
    _draft(s)
    sk = s.cfg.skeleton
    old = skeletonsteps.recorded(sk.doc("skeleton", "baseline"))
    with (prompts / f"{changed}.txt").open("a") as fh:
        fh.write("- One more rule.\n")
    _draft(s)

    assert "the first draft" in s.agent_prompts[-1]
    (row,) = s.rows(MOVED)
    assert row["reason"].startswith("the skeleton prompt changed: ")
    assert sorted(row["details"]["files"]) == sorted(
        sk.doc(k, "baseline").name for k in sk.documents
    )
    new = skeletonsteps.recorded(sk.doc("skeleton", "baseline"))
    assert new is not None and old is not None and new != old
    moved = Path(row["details"]["to"]) / sk.doc("skeleton", "baseline").name
    assert skeletonsteps.recorded(moved) == old


def test_the_same_prompt_revises_and_moves_nothing(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rule: with the prompt unchanged the next draft revises the documents in place."""
    s = Stage(enqueue_cfg, monkeypatch, GOOD)
    _own_prompts(s, tmp_path)
    _draft(s)
    _draft(s)
    assert "revise the documents" in s.agent_prompts[-1]
    assert s.rows(MOVED) == []


class Seen(Writer):
    """A Writer that also keeps the text its document had when the run started."""

    def __init__(self, base: config.Config, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__(base, monkeypatch)
        self.before: list[str] = []
        for store in self.cfg.inventory.stores:  # no live store in a test
            monkeypatch.delenv(store.uri_env, raising=False)

    def run(self, argv: Sequence[str], *, stdin: str | None = None, **kw: object) -> Result:
        guard = sorted((self.cfg.state_dir / "runs" / "skeleton-baseline").glob("*-guard.json"))
        (writable,) = json.loads(guard[-1].read_text())["writable"]
        doc = self.cfg.skeleton.dir / writable
        self.before.append(doc.read_text() if doc.is_file() else "")
        return super().run(argv, stdin=stdin, **kw)


@pytest.mark.parametrize("stale", [True, False])
def test_a_step_redrafts_its_own_document_when_its_prompt_changed(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stale: bool,
) -> None:
    """Rule: a step's document recording another fingerprint is moved and drafted from nothing;
    one recording the current fingerprint is revised; other documents are not touched."""
    w = Seen(enqueue_cfg, monkeypatch)
    _own_prompts(w, tmp_path)
    w.text = REUSE
    step = "reuse-review"
    sk = w.cfg.skeleton
    doc = sk.doc(sk.step[step].document, "baseline")
    doc.write_text("old review\n")
    current = skeletonsteps.fingerprint(w.cfg, skeletonsteps.prompt_files(w.cfg, step, ""))
    skeletonsteps.stamp(doc, "architect_reuse sha256:0000" if stale else current)
    kept = doc.read_text()
    other = sk.doc("libraries", "baseline")
    other.write_text("library\n")
    skeletonstage.run_step(w.cfg, "baseline", [], step)

    ((_, prompt),) = w.calls
    rows = state.ops_rows(w.cfg, skeletonstage.task("baseline"), MOVED)
    assert ("the first draft" in prompt) is stale
    assert len(rows) == stale
    assert w.before == ["" if stale else kept]
    assert skeletonsteps.recorded(doc) == current
    assert other.read_text() == "library\n"


def test_a_redrafted_schema_review_starts_from_a_new_census(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rule: the schema document is written by the census and the review; when the review's
    prompt changed the document is moved and the census writes its rows again before the run."""
    w = Seen(enqueue_cfg, monkeypatch)
    _own_prompts(w, tmp_path)
    assert skeletonstage.run_step(w.cfg, "baseline", [], "schema-census")
    doc = w.cfg.skeleton.doc("schema", "baseline")
    skeletonsteps.stamp(doc, "architect_schema sha256:0000")
    w.text = doc.read_text()
    skeletonstage.run_step(w.cfg, "baseline", [], "schema-review")

    ((_, prompt),) = w.calls
    assert "the first draft" in prompt
    assert schemausage.START in w.before[0]
    assert "prompt-fingerprint" not in w.before[0]
