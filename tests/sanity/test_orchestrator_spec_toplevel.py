"""spec.check and top-level package files: only a skeleton stub spec may list them (no network)."""

from __future__ import annotations

from pathlib import Path

import yaml
from tools.orchestrator import config, spec

ROOT = Path(__file__).resolve().parents[2]
TASK = "SK-1"
TOP_LEVEL = ["src/memini/cli.py", "src/memini/mcp_server.py"]


def _problems(tmp_path: Path, paths: list[str], skeleton: str | None) -> list[str]:
    header = {
        "id": TASK,
        "module": "calc",
        "paths": paths,
        "depends_on": [],
        "flag": "",
        "behavior": "b",
        "interface": "i",
        "acceptance": "a",
        "out_of_scope": "o",
        "size": "S",
    }
    if skeleton:
        header["skeleton"] = skeleton
    file = tmp_path / "spec.md"
    file.write_text("---\n" + yaml.safe_dump(header, sort_keys=False) + "---\nnotes\n")
    cfg = config.load_config(ROOT)
    return spec.check(cfg, spec.load(file), TASK, set())


def test_skeleton_spec_accepts_top_level_package_files(tmp_path: Path) -> None:
    """A spec with a skeleton may list top-level files (no module); allow/protected still apply."""
    paths = ["src/memini/core/calc/", *TOP_LEVEL]
    assert _problems(tmp_path, paths, "whole") == []
    outside = _problems(tmp_path, [*TOP_LEVEL, "tools/x.py"], "whole")
    assert any("allow list" in p for p in outside)
    protected = _problems(tmp_path, [*TOP_LEVEL, "src/memini/infra/flags.py"], "whole")
    assert any("protected" in p for p in protected)


def test_non_skeleton_spec_with_top_level_file_is_refused(tmp_path: Path) -> None:
    """Without a skeleton a top-level file still fails: paths must lie inside one module."""
    problems = _problems(tmp_path, ["src/memini/core/calc/", *TOP_LEVEL], None)
    assert any("paths must lie inside one module" in p for p in problems)
