"""Three skeleton check fixes (owner 2026-11-23).

Entry-point modules (``[layout] entry_modules``) sit at the package top, outside the layers. A
top caller row the old command table names for several old commands is a group dispatcher: a
sub-command needs a top caller of its own. A row with no card whose Note names the rows that
call it (``used by G03, V04``, all rows of the document) is not extra.
"""

from __future__ import annotations

from pathlib import Path

from tests.gates.test_orchestrator_layout import _cfg as layout_cfg
from tests.gates.test_orchestrator_skeleton_old_code import HEAD, OLD_TABLE, _old, _top
from tests.gates.test_orchestrator_skeleton_old_code import _cfg as old_cfg
from tests.gates.test_orchestrator_skeleton_rw import HEAD_RW
from tools.orchestrator import layout, skeleton

CORE = "src/app/core/flow.py"


def _layout(tmp_path: Path, file: str) -> list[str]:
    rows = (
        f"| F1 | {file} | main | def main(): | A1 | app.cli:main | - | - | - | x |\n"
        f"| F2 | {CORE} | run | def run(): | A1 | app.cli:main | F1 | - | - | x |\n"
    )
    sizes = (
        "\n| File | Why it exists | Rows | Lines on main | Estimated lines |\n"
        "|---|---|---|---|---|\n"
        f"| {file} | the CLI | F1 | 0 | 50 |\n| {CORE} | the flow | F2 | 0 | 100 |\n"
    )
    doc = tmp_path / "SKELETON.md"
    doc.write_text("# Skeleton\n\n" + HEAD_RW + rows + sizes)
    rows_read, _ = skeleton.read(doc)
    over = {"layers": ["infra", "core"], "entry_modules": ["cli.py"]}
    return layout.problems(layout_cfg(tmp_path, over), doc, rows_read)


def test_an_entry_module_sits_at_the_package_top_outside_the_layers(tmp_path: Path) -> None:
    """Rule: a configured entry module at the package top is in no layer and passes; the same
    name deeper, or another name at the top, is still in no layer."""
    assert _layout(tmp_path, "src/app/cli.py") == []
    assert _layout(tmp_path, "src/app/extra/cli.py") == [
        "src/app/extra/cli.py: in no layer (infra, core)"
    ]
    assert _layout(tmp_path, "src/app/run.py") == ["src/app/run.py: in no layer (infra, core)"]


def test_a_group_top_caller_does_not_serve_its_sub_commands(tmp_path: Path) -> None:
    """Rule: a top caller row the old command table names for two old commands is refused for
    each; one old command mapped to a top caller of another name still passes."""
    cfg = old_cfg(tmp_path, None)
    rows = HEAD + _top("F1", "cmd_mem") + _top("F2", "run_sync")
    table = OLD_TABLE + "| mem add | F1 | mem parses it |\n| mem update | F1 | mem parses it |\n"
    table += "| sync-all | F2 | renamed |\n"
    found = _old(cfg, tmp_path, rows + table)
    assert "serves several old commands (add, update)" in found["add"]
    assert "serves several old commands (add, update)" in found["update"]
    assert "sync-all" not in found


def test_a_row_with_no_card_named_as_called_by_existing_rows_is_not_extra(
    tmp_path: Path,
) -> None:
    """Rule: 'used by F1' with F1 a row of the document: not extra; an unknown id: extra."""
    top = "app.core.flow:run"
    for note, extra in (("parses input, used by F1", 0), ("parses input, used by F9", 1)):
        doc = tmp_path / "SKELETON.md"
        doc.write_text(
            "# Skeleton\n\n"
            + HEAD_RW
            + f"| F1 | {CORE} | run | def run(): | A1 | {top} | - | - | - | x |\n"
            + f"| F2 | {CORE} | parse | def parse(): | - | {top} | F1 | - | - | {note} |\n"
        )
        rows, _ = skeleton.read(doc)
        assert len(skeleton.check(rows, "v1", {"A1": "v1"}, {}).extra) == extra
