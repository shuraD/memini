"""B-orchestrator-072, owner 2026-11-29: "u never block u hold": a released ticket whose spec is
sealed goes to code unchanged and never waits; plan-set takes criteria and dod."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import cli, config, gates, plangraph, specstage, stages

ROOT = Path(__file__).resolve().parents[2]
MODULE = "tools/not_a_code_queue_module.py"


class _Session:
    def __init__(self) -> None:
        self.sets: list[object] = []

    def __enter__(self) -> _Session:
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    def run(self, query: str, **kw: object) -> list[dict[str, object]]:
        if "SET" in query:
            self.sets.append(kw["v"])
        return [{"old": None}]


class _Driver:
    def __init__(self) -> None:
        self.session_ = _Session()

    def session(self) -> _Session:
        return self.session_


def test_a_released_ticket_with_a_sealed_spec_goes_to_code_not_to_waiting(tmp_path: Path) -> None:
    over = {
        "state_dir": str(tmp_path / "state"),
        "holdout_dir": str(tmp_path / "hold"),
        "spec_dir": str(tmp_path / "specs"),
        "queue": str(tmp_path / "queue.txt"),
    }
    cfg = config.load_config(ROOT, overrides=over, env={})
    first = cfg.stages[0]
    first.queue.parent.mkdir(parents=True, exist_ok=True)
    first.queue.write_text(f"T-9 {MODULE} | a title\n")
    item = stages.read_stage_queue(first.queue)[0]
    stages.StageState(cfg, first.name).set("T-9", stages.ACTIVE, "x")
    spec = specstage.spec_path(cfg, item)
    spec.parent.mkdir(parents=True)
    spec.write_text("the sealed spec")
    hold = gates.holdout_dir(cfg, "T-9")
    hold.mkdir(parents=True)
    (hold / "test_t9.py").write_text("def test_x() -> None:\n    pass\n")

    assert cli._release_any(cfg, "T-9", "unblock", first.name) == "released"
    assert stages.StageState(cfg, first.name).status("T-9") == stages.DONE
    assert spec.read_text() == "the sealed spec"
    assert "T-9" in cfg.queue.read_text()


def test_plan_set_takes_criteria_one_per_line_and_dod() -> None:
    driver = _Driver()
    text = "Given a, Then b\nGiven c, Then d"
    plangraph.set_property(driver, "X06", "criteria", text, "owner words")
    plangraph.set_property(driver, "X06", "dod", "done", "owner words")
    assert driver.session_.sets == [["Given a, Then b", "Given c, Then d"], "done"]
