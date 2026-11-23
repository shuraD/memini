"""The old code's interfaces: every code file of the whole tree, every kind the config names.

The old code is scanned whole, minus ``[skeleton] old_code_skip`` (tests, virtual environments,
build output, caches, hidden folders). An interface is any registration ``[inventory.interfaces]``
names, by kind: CLI sub-commands, the tools and resources of an MCP server, and the packaging
scripts. Each one needs a top caller of its own in the skeleton.
"""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config, inventory, skeleton, skeletonstage

PYPROJECT = (
    '[project]\nname = "old-app"\nversion = "0"\n\n[project.scripts]\nold-tool = "old.cli:main"\n'
)
CLI = """import argparse


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    sub.add_parser("mem")
"""
SERVER = """from mcp.server.fastmcp import FastMCP
from mcp.types import Tool

mcp = FastMCP("old")


def add(text):
    return text


mcp.tool(name="old_add", description="Add a unit.")(add)


@mcp.tool()
def old_search(query):
    return query


@mcp.tool(name="old_named")
def named():
    return 1


async def list_tools():
    return [Tool(name="old_low", description="Low level.", inputSchema={})]


@mcp.resource("old://handoff/{scope}")
def handoff(scope):
    return scope
"""
SKIPPED = 'sub.add_parser("from-{where}")\nmcp.tool(name="tool_from_{where}")(f)\n'
SKIPPED_AT = {
    "tests/test_server.py": "tests",
    "src/old/test_util.py": "test-file",
    ".venv/lib/site-packages/pkg/cli.py": "venv",
    "venv/lib/cli.py": "venv2",
    "lib/site-packages/pkg/cli.py": "site-packages",
    "build/lib/old/cli.py": "build",
    "dist/old/cli.py": "dist",
    "src/old/__pycache__/cli.py": "pycache",
    ".hidden/cli.py": "hidden",
}


def _old_tree(tmp_path: Path) -> Path:
    old = tmp_path / "old"
    files = {
        "pyproject.toml": PYPROJECT,
        "src/old/__init__.py": "",
        "src/old/cli.py": CLI,
        "mcp_server_old/__init__.py": "",
        "mcp_server_old/server.py": SERVER,
        **{rel: SKIPPED.format(where=w) for rel, w in SKIPPED_AT.items()},
    }
    for rel, text in files.items():
        (old / rel).parent.mkdir(parents=True, exist_ok=True)
        (old / rel).write_text(text)
    return old


def _cfg(tmp_path: Path, **skeleton_over: object) -> tuple[config.Config, Path]:
    old = _old_tree(tmp_path)
    repo = tmp_path / "r"
    repo.mkdir()
    over = {
        "state_dir": str(tmp_path / "state"),
        "skeleton": {"old_code": str(old), **skeleton_over},
    }
    return config.load_config(repo, overrides=over), old


def test_the_whole_old_tree_is_scanned_for_every_kind_minus_the_skip_list(
    tmp_path: Path,
) -> None:
    """Rule: every code file of the old tree is read, outside src/ too (an MCP server folder);
    CLI sub-commands, MCP tools (a tool(name=...) call, a @tool decorator with or without a name,
    a Tool(name=...) of a list_tools handler) and resources are found by kind; files under the
    skip list (tests, test_*.py, virtual environments, site-packages, build, dist, caches,
    hidden folders) are not."""
    cfg, old = _cfg(tmp_path)
    found = inventory.interfaces(cfg, old, cfg.skeleton.old_code_skip)

    assert set(found["command"]) == {"mem"}
    assert set(found["tool"]) == {"old_add", "old-search", "old_named", "old_low"}
    assert set(found["resource"]) == {"old://handoff/{scope}"}
    assert found["tool"]["old_add"].startswith("mcp_server_old/server.py:")
    assert (
        inventory.entry_points(cfg, old, cfg.skeleton.old_code_skip)["old-tool"] == "old.cli:main"
    )
    names = {n for kind in found.values() for n in kind}
    assert not [n for n in names if "from" in n]


def test_the_skip_list_comes_from_the_config(tmp_path: Path) -> None:
    """Rule: with an empty old_code_skip, the files it would skip are read too."""
    cfg, old = _cfg(tmp_path, old_code_skip=[])
    found = inventory.interfaces(cfg, old, cfg.skeleton.old_code_skip)
    assert {f"from-{w}" for w in SKIPPED_AT.values()} <= set(found["command"])


def test_an_old_mcp_tool_needs_a_top_caller_of_its_own(tmp_path: Path) -> None:
    """Rule: the skeleton check refuses an old MCP tool with no top caller of its name, in the
    format of the other old command problems, and a top caller of its name serves it."""
    cfg, _ = _cfg(tmp_path)
    head = (
        "# Skeleton\n\n| Id | File | Function | Signature | Cards | Top caller | Used by | Note |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )

    def problems(fns: list[str]) -> list[str]:
        rows_text = "".join(
            f"| F{i} | src/app/mcp.py | {f} | def {f}(): | - | app.mcp:{f} | - | x. NEW |\n"
            for i, f in enumerate(fns)
        )
        doc = tmp_path / "skeleton.md"
        doc.write_text(head + rows_text)
        rows, _ = skeleton.read(doc)
        return [p for p in skeletonstage.method_problems(cfg, doc, rows) if "old_add" in p]

    (found,) = problems(["main"])
    assert found.startswith("old command old_add (mcp_server_old/server.py:")
    assert problems(["main", "old_add"]) == []
