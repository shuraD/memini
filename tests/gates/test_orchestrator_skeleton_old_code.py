"""Every command of the old code has its own top caller in the skeleton.

When ``[skeleton] old_code`` is set, the old code's entry points are collected the way the
repository's are (packaging scripts of its ``pyproject.toml``, sub-commands registered in its
source roots), and each must be matched by a top caller of its own name, or by a row of the old
command table naming the top caller row that serves it and why. One top caller per command group
(``cmd_mem`` serving ``mem add``, ``mem update`` ...) no longer passes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.orchestrator import config, skeleton, skeletonstage

OLD_PYPROJECT = (
    '[project]\nname = "old-app"\nversion = "0"\n\n[project.scripts]\nold-tool = "old.cli:main"\n'
)
OLD_CLI = """import argparse

import click
import typer

app = typer.Typer()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    mem = sub.add_parser("mem")
    msub = mem.add_subparsers()
    msub.add_parser("add")
    msub.add_parser("update")
    msub.add_parser("delete")
    return parser


@app.command()
def sync_all():
    return 1


@click.command("push-now")
def pushing():
    return 2
"""
OLD_TEST = 'def test_it(sub):\n    sub.add_parser("from-a-test")\n'
OLD_COMMANDS = {"old-tool", "mem", "add", "update", "delete", "sync-all", "push-now"}
HEAD = (
    "# Skeleton\n\n"
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
OLD_TABLE = "\n| Old command | Top caller row | Why |\n|---|---|---|\n"


def _top(row_id: str, fn: str) -> str:
    return f"| {row_id} | src/app/cli.py | {fn} | def {fn}(): | - | app.cli:{fn} | - | x. NEW |\n"


def _cfg(tmp_path: Path, old_code: str | None) -> config.Config:
    repo = tmp_path / "r"
    repo.mkdir()
    old = tmp_path / "old"
    (old / "src" / "old").mkdir(parents=True)
    (old / "tests").mkdir()
    (old / "pyproject.toml").write_text(OLD_PYPROJECT)
    (old / "src" / "old" / "__init__.py").write_text("")
    (old / "src" / "old" / "cli.py").write_text(OLD_CLI)
    (old / "tests" / "test_cli.py").write_text(OLD_TEST)
    over: dict[str, object] = {"state_dir": str(tmp_path / "state")}
    over["skeleton"] = {"old_code": str(old) if old_code is None else old_code}
    return config.load_config(repo, overrides=over)


def _old(cfg: config.Config, tmp_path: Path, text: str) -> dict[str, str]:
    """Return old command -> its problem, for the method problems of the document ``text``."""
    doc = tmp_path / "skeleton.md"
    doc.write_text(text)
    rows, _ = skeleton.read(doc)
    found = skeletonstage.method_problems(cfg, doc, rows)
    return {p.split()[2]: p for p in found if p.startswith("old command ")}


def test_one_top_caller_per_group_leaves_every_other_old_command_reported(
    tmp_path: Path,
) -> None:
    """Rule: every packaging script and registered sub-command of the old code's source roots
    is refused, naming where the old code has it, unless a top caller has its name."""
    cfg = _cfg(tmp_path, None)
    found = _old(cfg, tmp_path, HEAD + _top("F1", "cmd_mem"))

    assert set(found) == OLD_COMMANDS - {"mem"}  # tests/ is not a source root
    assert "(src/old/cli.py:" in found["add"]
    assert "(old.cli:main)" in found["old-tool"]


def test_a_top_caller_of_the_command_s_own_name_serves_it(tmp_path: Path) -> None:
    """Rule: a top caller named as the command (dashes as underscores), or ending in _<name>,
    serves it."""
    cfg = _cfg(tmp_path, None)
    names = ["cmd_mem", "mem_add", "update", "cmd_delete", "sync_all", "push_now", "old_tool"]
    rows = "".join(_top(f"F{i}", n) for i, n in enumerate(names))
    assert _old(cfg, tmp_path, HEAD + rows) == {}


@pytest.mark.parametrize(
    ("row", "served"),
    [
        ("| add | F1 | mem parses add, update and delete in one place |", True),
        ("| add | F2 | F2 is not a top caller |", False),
        ("| add | F1 | - |", False),
        ("| add | F1 |  |", False),
    ],
)
def test_the_old_command_table_serves_a_command_with_a_top_caller_row_and_a_reason(
    tmp_path: Path, row: str, served: bool
) -> None:
    """Rule: a row of the old command table serves its command only when it names a top caller
    row and gives the reason."""
    cfg = _cfg(tmp_path, None)
    called = "| F2 | src/app/mem.py | add | def add(): | - | app.cli:cmd_mem | F1 | x. NEW |\n"
    found = _old(cfg, tmp_path, HEAD + _top("F1", "cmd_mem") + called + OLD_TABLE + row + "\n")
    assert ("add" not in found) is served
    assert {"update", "delete"} <= set(found)


@pytest.mark.parametrize("old_code", ["", "missing"])
def test_without_old_code_no_old_command_is_checked(tmp_path: Path, old_code: str) -> None:
    """Rule: with old_code empty, or not a folder, the old commands are not checked."""
    cfg = _cfg(tmp_path, str(tmp_path / old_code) if old_code else "")
    assert _old(cfg, tmp_path, HEAD + _top("F1", "cmd_mem")) == {}
