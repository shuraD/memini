"""The round gate (owner 2026-11-20): a slice may go through a second round by itself.

Rules: ``config.toml`` ships ``standing_reissue_words`` and ``max_rounds = 2``; ``max_rounds`` is an
integer of at least 1; every dead-end ``dispute`` carries the standing words; the Planner reissues
automatically while the task's earlier ``reissued`` rows number fewer than ``max_rounds - 1``, at
the limit it writes no ticket and asks vp-rnd once with the history; a dispute with the owner's
own different words is not limited; the counter is per task.
"""

# ruff: noqa: F811
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.gates.test_orchestrator import (  # noqa: F401  (env is a fixture)
    IMPL,
    SNEAKY,
    _cfg,
    _coder,
    _plan,
    _task,
    env,
)
from tests.gates.test_orchestrator_enqueue import MODULE, cfg  # noqa: F401  (cfg is a fixture)
from tests.gates.test_orchestrator_reissue import PARTS
from tests.gates.test_orchestrator_stages import (
    ID,
    PASSING,
    _enqueue,
    _line,
    _spec_md,
)
from tests.gates.test_orchestrator_stages import _cfg as _stage_cfg
from tests.gates.test_orchestrator_stages import _plan as _stage_plan
from tests.gates.test_orchestrator_stages import env as stage_env  # noqa: F401  (a fixture)
from tools.orchestrator import config, enqueue, moves, pipeline, specstage, state

ROOT = Path(__file__).resolve().parents[2]
OWN = "owner 2026-11-20 (own words): fix this one thing only"


def _plain(tmp_path: Path, **over: Any) -> config.Config:
    return config.load_config(ROOT, overrides={"state_dir": str(tmp_path / "state"), **over})


def _dispute(
    cfg: config.Config, task: str = "T-9", text: str = "a failure", words: str | None = None
) -> moves.Move:
    """Post a dispute carrying ``words`` (the standing words by default) for ``task``."""
    st = state.State(cfg)
    if st.task(task) is None:
        st.claim(task, "w", [MODULE])
        st.update(task, "rejected", reason="audit")
    if not any(t.id == task for t in enqueue.read_tickets(cfg.stages[0].queue)):
        enqueue.enqueue(cfg, task_id=task, module=MODULE, text="A slice ticket." + PARTS)
    w = cfg.standing_reissue_words if words is None else words
    move_id = moves.post(
        cfg, task, sender="dev4", to="planner", kind="dispute", text=text, owner_words=w
    )
    return moves.get(cfg, move_id)


def _asks(cfg: config.Config, task: str = "T-9") -> list[moves.Move]:
    return [m for m in moves.open_for(cfg, "vp-rnd") if m["task"] == task and m["kind"] == "ask"]


def _tickets(cfg: config.Config, task: str = "T-9") -> list[enqueue.Ticket]:
    return [t for t in enqueue.read_tickets(cfg.stages[0].queue) if t.id == task]


# ------------------------------------------------------------------------------ configuration
def test_the_shipped_config_has_two_rounds_and_the_standing_words(tmp_path: Path) -> None:
    """Rule: shipped max_rounds is 2 and the owner's standing words are present and non-empty."""
    cfg = _plain(tmp_path)
    assert cfg.max_rounds == 2
    assert cfg.standing_reissue_words.strip()


@pytest.mark.parametrize("bad", [0, -1, "x", "2", 2.5, 2.0, True, None, [2]])
def test_a_bad_max_rounds_is_refused_with_a_clear_error(tmp_path: Path, bad: Any) -> None:
    """Rule: max_rounds must be an integer >= 1; anything else is a ConfigError naming the key."""
    with pytest.raises(config.ConfigError, match="max_rounds"):
        _plain(tmp_path, max_rounds=bad)


@pytest.mark.parametrize("good", [1, 3, 10])
def test_a_valid_max_rounds_loads(tmp_path: Path, good: int) -> None:
    """Rule: the counter is configuration; any integer >= 1 loads as given."""
    assert _plain(tmp_path, max_rounds=good).max_rounds == good


@pytest.mark.parametrize("bad", [0, -3, "x", 1.5])
def test_a_bad_max_parallel_is_still_refused(tmp_path: Path, bad: Any) -> None:
    """Rule: the shared validator keeps max_parallel an integer >= 1 (no silent int() coercion)."""
    with pytest.raises(config.ConfigError, match="max_parallel"):
        _plain(tmp_path, max_parallel=bad)


def test_a_valid_max_parallel_loads(tmp_path: Path) -> None:
    """Rule: the shared validator accepts a valid max_parallel."""
    assert _plain(tmp_path, max_parallel=3).max_parallel == 3


# ------------------------------------------------------------------------------ dead ends
def _standing(cfg: config.Config) -> str:
    (move,) = moves.open_for(cfg, "planner")
    assert move["kind"] == "dispute"
    return str(move["payload"].get("owner_words"))


def test_a_rejected_task_dispute_carries_the_standing_words(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: a task that ends rejected sends its dispute with the standing words."""
    _plan(env, monkeypatch, coder=_coder({IMPL: SNEAKY}))
    cfg = _cfg(env)
    assert pipeline.run_task(cfg, _task(env)).status == "rejected"
    assert _standing(cfg) == cfg.standing_reissue_words


@pytest.mark.parametrize("status", [pipeline.FAILED, pipeline.DISPUTED])
def test_a_failed_or_disputed_stop_carries_the_standing_words(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    """Rule: a failed or disputed stop sends its dispute with the standing words."""

    def stop(self: Any) -> Any:
        raise pipeline._Stop(status, "some reason")

    _plan(env, monkeypatch)
    monkeypatch.setattr(pipeline._Run, "_go", stop)
    cfg = _cfg(env)
    assert pipeline.run_task(cfg, _task(env)).status == status
    assert _standing(cfg) == cfg.standing_reissue_words


def test_the_coders_own_dispute_carries_the_standing_words(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: the coder's TEST-DISPUTE move carries the standing words too."""
    _plan(env, monkeypatch, coder=[{"stdout": "TEST-DISPUTE: add must be commutative only\n"}])
    cfg = _cfg(env)
    assert pipeline.run_task(cfg, _task(env)).status == "disputed"
    assert _standing(cfg) == cfg.standing_reissue_words


def test_a_spec_stage_stop_carries_the_standing_words(
    stage_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: a spec stage that stops sends its dispute with the standing words."""
    cfg = _stage_cfg(stage_env)
    _enqueue(cfg, _line(stage_env))
    _stage_plan(stage_env, monkeypatch, {"SPEC.md": _spec_md(), "tests/unit/test_c.py": PASSING})
    assert specstage.run(cfg, cfg.stages[0], ID) == 1
    assert _standing(cfg) == cfg.standing_reissue_words


# ------------------------------------------------------------------------------ the gate


# ------------------------------------------------------------------------------ counters
def test_for_task_returns_only_that_task_and_kind(cfg: config.Config) -> None:
    """Rule: moves.for_task filters by task and by kind, oldest first, open or done alike."""
    a = moves.post(cfg, "T-1", sender="s", to="planner", kind="dispute", text="a")
    moves.post(cfg, "T-2", sender="s", to="planner", kind="dispute", text="other task")
    moves.post(cfg, "T-1", sender="s", to="planner", kind="tool", text="other kind")
    b = moves.post(cfg, "T-1", sender="s", to="planner", kind="dispute", text="b")
    assert [m["id"] for m in moves.for_task(cfg, "T-1", "dispute")] == [a, b]
    assert moves.for_task(cfg, "T-3", "dispute") == []
    assert moves.for_task(cfg, "T-1", "nothing") == []
    assert moves.for_task(cfg, "T-", "dispute") == []  # no prefix matching


def test_ops_count_counts_only_that_task_and_action(cfg: config.Config) -> None:
    """Rule: state.ops_count counts ledger rows of one action for one task; 0 without a ledger."""
    assert state.ops_count(cfg, "T-1", "reissued") == 0
    state.ops_log(cfg, "T-1", "reissued", "r")
    state.ops_log(cfg, "T-1", "reissued", "r")
    state.ops_log(cfg, "T-1", "released", "r")
    state.ops_log(cfg, "T-2", "reissued", "r")
    assert state.ops_count(cfg, "T-1", "reissued") == 2
    assert state.ops_count(cfg, "T-1", "released") == 1
    assert state.ops_count(cfg, "T-2", "reissued") == 1
    assert state.ops_count(cfg, "T-3", "reissued") == 0
    assert state.ops_count(cfg, "T-1", "nothing") == 0


def test_ops_count_survives_a_blank_line_in_the_ledger(cfg: config.Config) -> None:
    """Rule: a blank line in the ledger is skipped, not a crash."""
    state.ops_log(cfg, "T-1", "reissued", "r")
    path = cfg.state_dir / state.OPS_LEDGER
    path.write_text(path.read_text() + "\n" + json.dumps({"action": "x", "target": "T-1"}) + "\n")
    assert state.ops_count(cfg, "T-1", "reissued") == 1


# ------------------------------------------------------------------------------ prompt
def test_the_planner_prompt_asks_for_the_failed_check_to_pass() -> None:
    """Rule: the acceptance wording names the check that failed now passing."""
    text = (ROOT / "tools/orchestrator/prompts/planner_fix.txt").read_text()
    assert "the check that failed now passes" in text
