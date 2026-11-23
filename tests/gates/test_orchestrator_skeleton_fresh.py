"""``skeleton-draft --fresh`` moves a scope's documents to the history and drafts from nothing.

Without ``--fresh`` a re-run revises the documents that exist. With it, the documents of the
scope are moved (never deleted) to ``<state_dir>/skeleton-history/<scope>/<UTC time>/``, an
ops-ledger row says where they went, and the run is a first draft. Only the agent run and the
model call are replaced (``Stage``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_stage import GOOD, STEPS, STEPS_GOOD, Stage
from tools.orchestrator import config, skeletonstage

MOVED = "skeleton_moved_to_history"


def _redrafted(s: Stage, *flags: str) -> dict[str, Path]:
    """Draft once, give every document a known old text, then ask again with ``flags``."""
    assert s.cli("skeleton-draft", "baseline") == 0
    assert s.serve("architect") == 1
    sk = s.cfg.skeleton
    docs = {k: sk.doc(k, "baseline") for k in sk.documents}
    for kind, p in docs.items():
        p.write_text(f"old {kind}\n")
    assert s.cli("skeleton-draft", "baseline", *flags) == 0
    assert s.serve("architect") == 1
    return docs


def test_fresh_moves_every_document_to_the_history_and_drafts_from_nothing(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: --fresh moves the scope's documents, unchanged, to a new folder under
    skeleton-history/<scope>/, logs one row naming that folder, and the run is a first draft
    that is not given the old documents' check output."""
    s = Stage(enqueue_cfg, monkeypatch, STEPS_GOOD)
    docs = _redrafted(s, "--fresh")

    drafts = [p for p in s.agent_prompts if "FULL SKELETON" in p]  # the steps run after each
    assert len(drafts) == 2 and len(s.agent_prompts) == 2 * (1 + len(STEPS))
    prompt = drafts[-1]  # the skeleton run of the --fresh draft
    assert "the first draft" in prompt
    assert "revise the documents" not in prompt
    assert "The machine check now" not in prompt
    (row,) = s.rows(MOVED)
    dest = Path(row["details"]["to"])
    assert dest.parent == s.cfg.state_dir / "skeleton-history" / "baseline"
    assert str(dest) in row["reason"]
    assert sorted(row["details"]["files"]) == sorted(p.name for p in docs.values())
    assert sorted(p.name for p in dest.iterdir()) == sorted(p.name for p in docs.values())
    for kind, p in docs.items():
        assert (dest / p.name).read_text() == f"old {kind}\n"
        assert p.read_text() != f"old {kind}\n"  # the new draft took its place


def test_without_fresh_a_rerun_revises_and_moves_nothing(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: a re-run without --fresh revises the documents and moves nothing."""
    s = Stage(enqueue_cfg, monkeypatch, GOOD)
    _redrafted(s)

    assert "revise the documents" in s.agent_prompts[-1]
    assert s.rows(MOVED) == []
    assert not (s.cfg.state_dir / "skeleton-history").exists()


def test_fresh_with_no_documents_moves_nothing_and_drafts(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: --fresh before any document exists is a first draft with no history folder."""
    s = Stage(enqueue_cfg, monkeypatch, STEPS_GOOD)
    assert s.cli("skeleton-draft", "baseline", "--fresh") == 0
    assert s.serve("architect") == 1

    assert "FULL SKELETON" in s.agent_prompts[0]
    assert "the first draft" in s.agent_prompts[0]  # the skeleton run
    assert len(s.agent_prompts) == 1 + len(STEPS)  # then each step's own run
    assert s.rows(MOVED) == []
    assert not (s.cfg.state_dir / "skeleton-history").exists()
    assert s.cfg.skeleton.doc(skeletonstage.KIND, "baseline").is_file()
