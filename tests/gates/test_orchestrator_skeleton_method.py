"""The architect's skeleton run reads the inventory and is logged; the check knows the entry points.

Owner 2026-11-22, tasks B to E and G: the architect may read the inventory folder and nothing
else of the private state folder; its prompt names the inventory, its summary and the names
command; every entry point of the repository is in the entry point table or is a top caller;
the run writes ``agent_started`` and ``agent_finished`` rows; flow-check lists the inventory
commands under step 2. Only the agent run and the model call are replaced (``Stage``).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from tests.gates.test_orchestrator_enqueue import cfg as enqueue_cfg  # noqa: F401  (a fixture)
from tests.gates.test_orchestrator_skeleton_stage import GOOD, STEPS, STEPS_GOOD, Stage
from tools.orchestrator import config, inventory, skeleton, skeletonstage, state
from tools.orchestrator.executor import Result
from tools.orchestrator.hooks import guard_worktree

TASK = skeletonstage.task("baseline")


def _drafted(base: config.Config, monkeypatch: pytest.MonkeyPatch) -> Stage:
    s = Stage(base, monkeypatch, GOOD)
    assert s.cli("skeleton-draft", "baseline") == 0
    assert s.serve("architect") == 1
    return s


@pytest.mark.parametrize(
    ("tool", "rel", "blocked"),
    [
        ("Read", "inventory/capabilities.json", False),
        ("Grep", "inventory", False),
        ("Glob", "inventory", False),
        ("Read", state.OPS_LEDGER, True),
        ("Read", "later.txt", True),
        ("Grep", ".", True),
        ("Write", "inventory/capabilities.json", True),
        ("Edit", "inventory/SUMMARY.md", True),
    ],
)
def test_the_architect_guard_opens_only_the_inventory_folder_for_reading(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tool: str,
    rel: str,
    blocked: bool,
) -> None:
    """Rule: the architect run may read and search the inventory folder, nothing else of the
    state folder (a file written there later included), and never writes in either."""
    s = _drafted(enqueue_cfg, monkeypatch)
    guard = json.loads((s.cfg.state_dir / "runs" / TASK / "01-guard.json").read_text())
    (s.cfg.state_dir / "later.txt").write_text("private\n")
    target = (s.cfg.state_dir / rel).resolve()
    key = "file_path" if tool in ("Read", "Write", "Edit") else "path"
    tool_input = {key: str(target), "content": "x", "old_string": "a", "new_string": "b"}
    event = {"tool_name": tool, "tool_input": tool_input, "cwd": guard["worktree"]}
    assert (guard_worktree.decide(event, guard) is not None) is blocked


def test_the_architect_prompt_names_the_inventory_its_summary_and_the_names_command(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: the rendered architect prompt carries $inventory, $inventory_summary and
    $names_command (inventory-check --names-from the skeleton document)."""
    s = _drafted(enqueue_cfg, monkeypatch)
    prompt = s.agent_prompts[0]
    full, summary = inventory.paths(s.cfg)
    assert str(full) in prompt
    assert str(summary) in prompt
    doc = s.cfg.skeleton.doc(skeletonstage.KIND, "baseline")
    assert f"inventory-check --names-from {doc}" in prompt
    assert "$inventory" not in prompt
    assert "$names_command" not in prompt


PYPROJECT = (
    '[project]\nname = "qa-app"\nversion = "0"\n\n[project.scripts]\nqa-tool = "app.cli:main"\n'
)
CLI_SRC = """import argparse

import click


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    sub.add_parser("serve-it")
    return parser


@click.command()
def sync_all():
    return 1


@click.group("push-now")
def pushing():
    return 2
"""
HEAD_IDS = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
OTHER = "| F9 | src/app/other.py | run | def run(): | A1 | app.other:run | - | Runs. NEW |\n"
MAIN = "| F1 | src/app/cli.py | main | def main(): | - | app.cli:main | - | Parses. NEW |\n"
SYNC = (
    "| F2 | src/app/cli.py | sync_all | def sync_all(): | - | app.cli:sync_all | - | Syncs. NEW |\n"
)


@pytest.mark.parametrize(
    ("name", "top_row"),
    [("qa-tool", MAIN), ("serve-it", None), ("sync_all", SYNC), ("push-now", None)],
)
def test_an_entry_point_must_be_in_the_entry_table_or_a_top_caller(
    tmp_path: Path, name: str, top_row: str | None
) -> None:
    """Rule: a packaging script, an add_parser sub-command and a decorated command are each
    refused unless the entry point table lists them or a row makes them a top caller."""
    repo = tmp_path / "r"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(PYPROJECT)
    (repo / "src" / "app" / "__init__.py").write_text("")
    (repo / "src" / "app" / "cli.py").write_text(CLI_SRC)
    cfg = config.load_config(repo, overrides={"state_dir": str(tmp_path / "state")})

    def problems(text: str) -> list[str]:
        doc = tmp_path / "skeleton.md"
        doc.write_text(text)
        rows, _ = skeleton.read(doc)
        spelled = (name, name.replace("_", "-"))  # a command may be named with dashes (click)
        found = skeletonstage.method_problems(cfg, doc, rows)
        return [p for p in found if any(n in p for n in spelled)]

    assert problems("# Skeleton\n\n" + HEAD_IDS + OTHER)
    command = name.replace("_", "-")  # the name a person types
    table = f"| Entry point | Function | Top caller row |\n|---|---|---|\n| {command} | x | F9 |\n"
    assert problems("# Skeleton\n\n" + HEAD_IDS + OTHER + "\n" + table) == []
    if top_row:
        assert problems("# Skeleton\n\n" + HEAD_IDS + OTHER + top_row) == []


def test_the_skeleton_run_logs_agent_started_before_and_agent_finished_after(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule: the architect run writes agent_started before the agent runs and agent_finished,
    with its exit code, after it."""
    seen: list[int] = []

    class Watched(Stage):
        def run(self, argv: Sequence[str], *, stdin: str | None = None, **kw: object) -> Result:
            seen.append(len(state.ops_rows(self.cfg, TASK, "agent_started")))
            seen.append(len(state.ops_rows(self.cfg, TASK, "agent_finished")))
            return super().run(argv, stdin=stdin, **kw)

    s = Watched(enqueue_cfg, monkeypatch, STEPS_GOOD)
    assert s.cli("skeleton-draft", "baseline") == 0
    assert s.serve("architect") == 1
    runs = 1 + len(STEPS)  # the skeleton run, then each step's own run
    assert seen == [n for k in range(runs) for n in (k + 1, k)]
    assert len(s.rows("agent_started")) == runs
    assert [r["details"].get("step") for r in s.rows("agent_started")] == [None, *STEPS]
    finished = s.rows("agent_finished")
    assert len(finished) == runs
    assert all(f["details"]["exit"] == 0 for f in finished)


def test_flow_check_lists_the_inventory_commands_under_step_2(
    enqueue_cfg: config.Config,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rule: flow-check step 2 (the author drafts) lists the inventory and inventory-check
    commands, each found."""
    s = Stage(enqueue_cfg, monkeypatch, GOOD)
    assert s.cli("flow-check") == 0
    lines = capsys.readouterr().out.splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("step 2 "))
    end = next(i for i, x in enumerate(lines) if x.startswith("step 3 "))
    block = [x.strip() for x in lines[start + 1 : end]]
    assert "command inventory: ok" in block
    assert "command inventory-check: ok" in block
