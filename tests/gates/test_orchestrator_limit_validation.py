"""At the round limit the Planner validates the ticket and the verdict travels with the escalation.

Rules (F-orchestrator-069, owner 2026-11-21: "at the round limit the Planner validates the ticket
first and its verdict travels with the escalation, so the owner gets a cause, not a forward"):
a machine dispute whose earlier ``reissued`` rows number ``max_rounds - 1`` or more gets exactly one
validation model call and one ask to vp-rnd with the text
``<task>: round <n> of max_rounds <N>, no ticket written; it now waits for the owner. Planner
validation: <verdict>: <reason>. Failures so far: round 1: ... | round 2: ...``. A model error or
an unusable answer gives ``Planner validation: failed: <error text>`` and the escalation still
happens; no ticket in the queue gives ``failed: <task> has no ticket in <queue file name>.``. The
validation text is one line of at most 300 characters. At the limit there is no fix prompt, no
ticket, no queue change and no new ``reissued`` row, whatever the verdict and whatever the
``validated`` flag. ``ticket_validated`` is logged on a usable verdict only. vp-rnd writes the
whole text into the owner inbox. Below the limit nothing changes.
"""

# ruff: noqa: F811
from __future__ import annotations

import dataclasses

import pytest
from tests.gates.test_orchestrator_enqueue import cfg  # noqa: F401  (cfg is a fixture)
from tools.orchestrator import config, planner, state

LIMIT = "round limit reached: asked vp-rnd, waits for the owner"
CAP = 300
MARK = "Planner validation: "
TAIL = ". Failures so far: "


def _at_limit(cfg: config.Config, earlier: int = 1) -> None:
    """Record ``earlier`` reissues of T-9 (the shipped max_rounds is 2: one is the limit)."""
    for _ in range(earlier):
        state.ops_log(cfg, "T-9", "reissued", "earlier")


def _validation(text: str) -> str:
    """Return the validation text of an ask: what sits between the two fixed sentences."""
    assert text.count(MARK) == 1, text
    rest = text.split(MARK, 1)[1]
    assert TAIL in rest, text
    return rest.split(TAIL, 1)[0]


def _with_owner_inbox(cfg: config.Config) -> config.Config:
    return dataclasses.replace(cfg, inbox=cfg.state_dir.parent / "owner-inbox" / "INBOX.md")


def _no_model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace vp-rnd's model seam by a spy; return the prompts it receives."""
    calls: list[str] = []

    def spy(_c: config.Config, prompt: str) -> str:
        calls.append(prompt)
        return "{}"

    monkeypatch.setattr(planner, "_ask", spy)
    return calls


# ------------------------------------------------------------------------------ the ask


# ------------------------------------------------------------------------------ a failed check


# ------------------------------------------------------------------------------ one line, capped


# ------------------------------------------------------------------------------ below the limit


# ------------------------------------------------------------------------------ the chain
