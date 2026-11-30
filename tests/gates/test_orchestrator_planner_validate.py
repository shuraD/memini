"""The Planner validates a machine dispute against its version and cards before reissuing.

Rules (owner order 2026-11-20): only a machine dispute (the standing words, or words starting
``vp-rnd decision``) is validated, and only when the payload is not ``validated``; verdict ok, an
error or an unusable answer lets the reissue go on; verdict slicing / scope asks vp-rnd with
``<kind>: <reason> | failure: <failure>``, writes no ticket and logs ``ticket_validated``. A task
at its round limit (owner 2026-11-21, F-orchestrator-069) is validated once, gets no fix and no
ticket, and its verdict travels in the one ask as ``Planner validation: <verdict>: <reason>.``
(details in ``test_orchestrator_limit_validation.py``). ``docfix.versions`` maps a card id to its
version. The chain with vp-rnd is bounded by ``max_rounds``.
"""

# ruff: noqa: F811
from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import MODULE, cfg  # noqa: F401  (cfg is a fixture)
from tests.gates.test_orchestrator_reissue import FIX, PARTS
from tools.orchestrator import cli, config, docfix, enqueue, moves, planner, state, vprnd

FAILURE = "the card line A1 cannot be reached inside this slice"
VERSIONS_MD = """# Versions

## baseline

| A1 | The store writes a node. |
| A2 | The store deletes a node. |

## lenses

| A3 | A different squad's line. |
"""
VP_WORDS = "vp-rnd decision (tier 1) 2026-11-20: re-cut inside the same cards"


def _verdict(kind: str, reason: str = "the cut splits one behaviour") -> str:
    return json.dumps({"verdict": kind, "reason": reason})


class Model:
    """A stub for the Planner's one-shot call: routes a validation prompt and a fix prompt."""

    def __init__(self, validation: str | Exception | None = None, fix: str = FIX) -> None:
        self.validation = _verdict("ok") if validation is None else validation
        self.fix = fix
        self.validate_prompts: list[str] = []
        self.fix_prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        if '"verdict"' in prompt:
            self.validate_prompts.append(prompt)
            if isinstance(self.validation, Exception):
                raise self.validation
            return self.validation
        self.fix_prompts.append(prompt)
        return self.fix


TOP = " Top caller: memini.mod:load_schema."  # a card ticket names its top caller


def _ticket(cfg: config.Config, text: str = "Build A1 and A2." + PARTS + TOP) -> None:
    enqueue.enqueue(cfg, task_id="T-9", module=MODULE, text=text)


def _put_task(cfg: config.Config) -> None:
    st = state.State(cfg)
    if st.task("T-9") is None:
        st.claim("T-9", "w", [MODULE])
        st.update("T-9", "rejected", reason="audit")


def _dispute(
    cfg: config.Config, words: str | None = None, text: str = FAILURE, **payload: object
) -> moves.Move:
    """Post a dispute for T-9 (a ticket naming A1 and A2); the standing words by default."""
    _put_task(cfg)
    if not any(t.id == "T-9" for t in enqueue.read_tickets(cfg.stages[0].queue)):
        _ticket(cfg)
    w = cfg.standing_reissue_words if words is None else words
    move_id = moves.post(
        cfg, "T-9", sender="dev4", to="planner", kind="dispute", text=text, owner_words=w, **payload
    )
    return moves.get(cfg, move_id)


def _asks(cfg: config.Config) -> list[moves.Move]:
    return [m for m in moves.open_for(cfg, "vp-rnd") if m["kind"] == "ask"]


def _queue(cfg: config.Config) -> str:
    return cfg.stages[0].queue.read_text()


def _vp_inbox(cfg: config.Config) -> str:
    path = cfg.state_dir / "agent-inbox" / "vp-rnd.md"
    return path.read_text() if path.exists() else ""


def _versions_file(cfg: config.Config) -> Path:
    return cfg.cards_dir.parent / "capabilities" / "VERSIONS.md"


# ------------------------------------------------------------------------------ the verdicts


# ------------------------------------------------------------------------------ who is validated


# ------------------------------------------------------------------------------ the prompt


# ------------------------------------------------------------------------------ docfix.versions
def test_versions_maps_each_card_to_its_section(cfg: config.Config) -> None:
    """Rule: a card id maps to the '##' section it sits under."""
    _versions_file(cfg).parent.mkdir(exist_ok=True)
    _versions_file(cfg).write_text(VERSIONS_MD)
    assert docfix.versions(cfg) == {"A1": "baseline", "A2": "baseline", "A3": "lenses"}


def test_versions_ignores_rows_before_any_section_and_other_headings(cfg: config.Config) -> None:
    """Rule: a row above the first '##' gets an empty version; '###' does not start a section."""
    _versions_file(cfg).parent.mkdir(exist_ok=True)
    _versions_file(cfg).write_text(
        "| A1 | early. |\n## baseline\n### sub\n| A2 | x. |\n## lenses \n| A3 | y. |\n"
    )
    found = docfix.versions(cfg)
    assert found["A2"] == "baseline" and found["A3"] == "lenses"
    assert found["A1"] == ""


def test_versions_of_a_missing_file_raises_oserror(cfg: config.Config) -> None:
    """Rule: the caller decides what an unreadable file means; the function does not hide it."""
    cfg.version_file.unlink(missing_ok=True)  # the shared cfg fixture writes a Version (B-069)
    with pytest.raises(OSError):
        docfix.versions(cfg)


# ------------------------------------------------------------------------------ the chain
def _serve_vprnd(cfg: config.Config, model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    """vp-rnd serves its moves; its one model call is the same stub (a vprnd prompt)."""
    monkeypatch.setattr(
        planner,
        "_ask",
        lambda _cfg, prompt: json.dumps(
            {"decision": "approve", "tier": 1, "reason": "re-cut inside the same cards"}
        ),
    )
    moves.serve(cfg, "vp-rnd", cli.HANDLERS["vp-rnd"], once=True)


def test_vprnd_module_attribute_the_model_seam_exists() -> None:
    """Rule: vp-rnd's one model call goes through planner._ask (the seam tests replace)."""
    assert callable(planner._ask) and hasattr(vprnd, "answer")


def test_the_dated_vp_rnd_words_pass_the_ticket_writer(cfg: config.Config) -> None:
    """Rule: the exact words vp-rnd issues (prefix, date, reason) are accepted by fix_text."""
    text = enqueue.fix_text(
        cfg,
        "Remove only the properties that now have a role.",
        [],
        [],
        VP_WORDS,
        context="c",
        acceptance=["a"],
        done="d",
    )
    assert VP_WORDS in text
