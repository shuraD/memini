"""After an auto skeleton round ends without a review, passing the last step by hand sends it.

Pure: a temporary state folder, check stubbed.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from tools.orchestrator import config, moves, skeletonstage

ROOT = Path(__file__).resolve().parents[2]
SCOPE = "baseline"


@pytest.fixture
def cfg(tmp_path: Path) -> config.Config:
    base = config.load_config(
        ROOT,
        overrides={
            "state_dir": str(tmp_path / "state"),
            "inbox": str(tmp_path / "inbox" / "OWNER_INBOX.md"),
        },
    )
    sk = dataclasses.replace(base.skeleton, steps=("one", "two"), auto_steps=True)
    return dataclasses.replace(base, skeleton=sk)


def _auto_move(cfg: config.Config) -> str:
    sk = cfg.skeleton
    return moves.post(
        cfg,
        skeletonstage.task(SCOPE),
        sender=sk.reviewer,
        to=sk.author,
        kind=skeletonstage.KIND,
        text="draft",
        scope=SCOPE,
        steps="all",
        cards=["A1"],
    )


def _reviews(cfg: config.Config) -> list[moves.Move]:
    return [
        m
        for m in moves.for_task(cfg, skeletonstage.task(SCOPE), skeletonstage.REVIEW)
        if m["kind"] == skeletonstage.REVIEW
    ]


def test_review_goes_out_when_the_auto_move_is_done(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: an auto move that is done (round ended, no review sent) no longer blocks the review;
    the last step passed by hand posts one skeleton_review move."""
    monkeypatch.setattr(skeletonstage, "check", lambda *a, **k: ([], None, []))
    mid = _auto_move(cfg)
    moves.resolve(cfg, mid, "ok", "author")
    sent = skeletonstage.review_after_steps(cfg, SCOPE, cfg.skeleton.steps[-1], [])
    assert sent is not None
    assert moves.get(cfg, sent)["kind"] == skeletonstage.REVIEW
    assert [m["id"] for m in _reviews(cfg)] == [sent]


def test_no_review_while_the_auto_move_is_open(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: an auto move still open sends its own review; a by-hand pass sends nothing."""
    monkeypatch.setattr(skeletonstage, "check", lambda *a, **k: ([], None, []))
    _auto_move(cfg)
    assert skeletonstage.review_after_steps(cfg, SCOPE, cfg.skeleton.steps[-1], []) is None
    assert _reviews(cfg) == []
