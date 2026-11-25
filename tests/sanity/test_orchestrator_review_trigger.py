"""A cancelled skeleton move never counts for the flow (owner 2026-11-25): the vp-rnd review is
still sent when the last step passes by hand. Pure: a temporary state folder, check stubbed.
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


def _draft(cfg: config.Config, **payload: object) -> str:
    sk = cfg.skeleton
    return moves.post(
        cfg,
        skeletonstage.task(SCOPE),
        sender=sk.reviewer,
        to=sk.author,
        kind=skeletonstage.KIND,
        text="draft",
        scope=SCOPE,
        **payload,
    )


def test_asked_leaves_out_a_cancelled_move_and_keeps_open_and_done(cfg: config.Config) -> None:
    """Rule: _asked drops cancelled moves only; an open or done move still counts."""
    who = skeletonstage.task(SCOPE)
    done, cancelled, opened = _draft(cfg), _draft(cfg), _draft(cfg)
    moves.resolve(cfg, done, "ok", "author")
    moves.cancel(cfg, cancelled, "mistaken", "owner")
    got = [m["id"] for m in skeletonstage._asked(cfg, who)]
    assert got == [done, opened]


def test_review_goes_out_when_the_later_auto_move_was_cancelled(
    cfg: config.Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: with an earlier hand-steps draft and a later cancelled auto move, the earlier move
    is the latest live one, so review_after_steps posts the review (without the cancel: None)."""
    monkeypatch.setattr(skeletonstage, "check", lambda *a, **k: ([], None, []))
    _draft(cfg, steps="none", cards=["A1"])
    auto_move = _draft(cfg, steps="all", cards=["A1"])
    last = cfg.skeleton.steps[-1]
    assert skeletonstage.review_after_steps(cfg, SCOPE, last, []) is None
    moves.cancel(cfg, auto_move, "mistaken", "owner")
    sent = skeletonstage.review_after_steps(cfg, SCOPE, last, [])
    assert sent is not None
    assert moves.get(cfg, sent)["kind"] == skeletonstage.REVIEW
