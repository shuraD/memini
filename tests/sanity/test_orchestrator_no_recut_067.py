"""B-orchestrator-067, owner 2026-11-29: "Planner re-cut (after a coder dispute) ... currently
remove all these". A dispute goes to the owner inbox; ticket line, spec and hold-out stay."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import cli, config, gates, moves, planner, specstage, stages, state

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools/not_a_code_queue_module.py"
LINE = f"T-9 {MODULE} - src.md 'Context: c. Acceptance: a. Done: d.'\n"


def test_a_dispute_reaches_the_owner_inbox_and_changes_nothing(tmp_path: Path) -> None:
    over = {
        "state_dir": str(tmp_path / "state"),
        "holdout_dir": str(tmp_path / "hold"),
        "spec_dir": str(tmp_path / "specs"),
    }
    cfg = config.load_config(ROOT, overrides=over, env={})
    queue = cfg.stages[0].queue
    queue.parent.mkdir(parents=True, exist_ok=True)
    queue.write_text(LINE)
    spec = specstage.spec_path(cfg, stages.StageItem("T-9", MODULE, (), (), ""))
    spec.parent.mkdir(parents=True)
    spec.write_text("the sealed spec")
    hold = gates.holdout_dir(cfg, "T-9")
    hold.mkdir(parents=True)
    (hold / "test_t9.py").write_text("def test_x() -> None:\n    pass\n")

    assert cli.HANDLERS["planner"]["dispute"] is planner.dispute
    move_id = moves.post(
        cfg, "T-9", sender="dev1", to="planner", kind="dispute", text="cannot be built as written"
    )
    result = planner.dispute(cfg, moves.get(cfg, move_id))

    assert result.startswith("waiting for the owner")
    inbox = cfg.inbox.read_text()
    assert "T-9" in inbox and "cannot be built as written" in inbox
    assert queue.read_text() == LINE
    assert spec.read_text() == "the sealed spec"
    assert (hold / "test_t9.py").is_file()
    assert not list(spec.parent.glob("*.superseded-*"))
    assert state.ops_count(cfg, "T-9", "reissued") == 0
