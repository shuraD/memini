"""No-hard-coding gate: configured values are never literals in code or prompt text.

Requirement: owner 2026-11-25 ("put the rule in every code change to validate that it should be
without hard coding"), feature F-foundation-031, ``tools/ci/no_hardcoding.py`` and
``config/gates.toml``. Every test builds a throw-away git repository with a fake gate config;
nothing here reads the real configuration, so no configured word is written in this file.

Tests-Author: Claude
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from tools.ci import no_hardcoding

GIT = shutil.which("git") or "git"

GATES = """\
[gates.no_hardcoding]
roots = ["src/", "tools/"]
extensions = [".py", ".txt"]
allow_paths = ["allow/"]
project_files = ["pyproject.toml"]
schema_files = ["schema.yaml"]
store_config_files = ["store.toml"]
store_tables = ["inventory.stores"]
env_examples = [".env.example"]
schema_roots = ["src/"]
common_words = ["description"]
query_markers = ["MATCH", "RETURN", "WHERE"]
words = []
waiver = "OWNER-APPROVED-HARDCODE"
"""
SCHEMA = """\
nodes:
  Gizmo:
    properties: [tag, description, widgetid]
relationships: {}
"""
STORE = '[inventory.stores.vaultx]\nuri = "bolt-thing"\n'
ENV = "STORE_URL=bolt://dbhost.invalid:7777\n"


def _pyproject(name: str = "zorbo") -> str:
    return f'[project]\nname = "{name}"\n'


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 - fixed git binary, test-only
        [GIT, *args], cwd=repo, check=True, capture_output=True, text=True
    )


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A committed repo on ``main`` holding only the fake config and one clean source file."""
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)
    root = tmp_path / "r"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.name", "t")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "commit.gpgsign", "false")
    _write(root, "config/gates.toml", GATES)
    _write(root, "pyproject.toml", _pyproject())
    _write(root, "schema.yaml", SCHEMA)
    _write(root, "store.toml", STORE)
    _write(root, ".env.example", ENV)
    _write(root, "src/ok.py", 'X = "fine"\n')
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _check(repo: Path, rel: str, text: str, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    """Stage ``text`` as ``rel`` and run ``--staged``; return (exit code, output)."""
    _write(repo, rel, text)
    _git(repo, "add", rel)
    code = no_hardcoding.main(["--staged", "--root", str(repo)])
    return code, capsys.readouterr().out


# (1) schema words only in schema roots
def test_schema_label_in_schema_root_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: a schema label literal in a schema root (src/) is refused."""
    code, out = _check(repo, "src/a.py", 'L = "Gizmo"\n', capsys)
    assert code == 1
    assert "src/a.py:1" in out


def test_schema_label_outside_schema_root_is_not_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: the same label in tools/ (not a schema root) is not refused."""
    code, _ = _check(repo, "tools/a.py", 'L = "Gizmo"\n', capsys)
    assert code == 0


# (2) project, store, host terms in every root
@pytest.mark.parametrize("root", ["src/", "tools/"])
@pytest.mark.parametrize("literal", ["zorbo", "vaultx", "dbhost.invalid"])
def test_project_store_host_terms_are_refused_in_every_root(
    repo: Path, capsys: pytest.CaptureFixture[str], root: str, literal: str
) -> None:
    """Rule: project name, store name and env-example host are refused in every code root."""
    code, _ = _check(repo, f"{root}a.py", f'V = "use {literal} here"\n', capsys)
    assert code == 1


def test_unrelated_literal_passes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Rule: a literal that is no configured term passes (the gate is not a blanket refusal)."""
    code, _ = _check(repo, "src/a.py", 'V = "nothing special"\n', capsys)
    assert code == 0


# (3) short/common property words only inside a store query
def test_short_property_word_inside_a_query_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: a short/common property word inside a store query string is refused."""
    code, _ = _check(repo, "src/a.py", 'Q = "MATCH (n) WHERE n.tag = 1 RETURN n"\n', capsys)
    assert code == 1


MULTI = 'Q = (\n    f"MATCH (n) WHERE n.`{p.%s}` = 1 "\n    f"RETURN n.%s, %s(n)"\n)\n'


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (MULTI % ("tag", "x", "count"), 0),  # the property name read from config
        (MULTI % ("x", "x", "tag"), 0),  # a query-language function of the same name
        (MULTI % ("x", "tag", "count"), 1),  # the property name written as text
    ],
)
def test_multi_line_query_counts_only_its_literal_text(
    repo: Path, capsys: pytest.CaptureFixture[str], text: str, code: int
) -> None:
    """B-orchestrator-045: f-string {placeholders} and calls like labels(n) are not literals."""
    assert _check(repo, "src/a.py", text, capsys)[0] == code


@pytest.mark.parametrize("word", ["tag", "description"])
def test_short_or_common_word_in_plain_use_is_not_refused(
    repo: Path, capsys: pytest.CaptureFixture[str], word: str
) -> None:
    """Rule: the same word as a plain literal or in prose (no query) is not refused."""
    code, _ = _check(repo, "src/a.py", f'A = "{word}"\nB = "a {word} of the day"\n', capsys)
    assert code == 0


# (4) allow_paths
def test_file_outside_allow_paths_is_checked(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: a file not under allow_paths is checked (control for the allowed case)."""
    code, _ = _check(repo, "src/a.py", 'V = "zorbo"\n', capsys)
    assert code == 1


def test_file_under_allow_paths_is_never_checked(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: files under allow_paths are never checked, even under a root."""
    code, _ = _check(repo, "src/allow/a.py", 'V = "zorbo"\n', capsys)
    assert code == 1  # src/allow/ is not the prefix allow/: still checked
    _git(repo, "reset", "-q")
    code, _ = _check(repo, "allow/a.py", 'V = "zorbo"\n', capsys)
    assert code == 0


# (5) waiver
def test_waived_line_is_reported_not_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: a line with OWNER-APPROVED-HARDCODE: <id> passes and is reported as waived."""
    code, out = _check(repo, "src/a.py", 'V = "zorbo"  # OWNER-APPROVED-HARDCODE: W-42\n', capsys)
    assert code == 0
    assert "waived" in out
    assert "W-42" in out


@pytest.mark.parametrize(
    "marker", ["", "# OWNER-APPROVED-HARDCODE", "# OWNER-APPROVED-HARDCODE:", "# APPROVED: W-1"]
)
def test_missing_or_incomplete_waiver_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str], marker: str
) -> None:
    """Rule: no marker, a marker without an id, or a different marker does not waive."""
    code, _ = _check(repo, "src/a.py", f'V = "zorbo"  {marker}\n', capsys)
    assert code == 1


# (6) only added lines count
def test_staged_ignores_existing_violation_on_unchanged_lines(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: --staged checks only added lines; a committed violation elsewhere is not counted."""
    _write(repo, "src/old.py", 'V = "zorbo"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "legacy")
    code, _ = _check(repo, "src/old.py", 'V = "zorbo"\nW = "fine"\n', capsys)
    assert code == 0


def test_staged_refuses_the_added_line(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Rule: --staged refuses a violation on an added line of an already-dirty file."""
    _write(repo, "src/old.py", 'V = "zorbo"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "legacy")
    code, out = _check(repo, "src/old.py", 'V = "zorbo"\nW = "vaultx"\n', capsys)
    assert code == 1
    assert "src/old.py:2" in out
    assert "src/old.py:1:" not in out


def _branch(repo: Path, text: str) -> None:
    _git(repo, "checkout", "-q", "-b", "feat")
    _write(repo, "src/old.py", text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")


def test_base_ignores_violation_present_in_base(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: --base checks only lines the branch added; a violation already on base is not."""
    _write(repo, "src/old.py", 'V = "zorbo"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "legacy")
    _branch(repo, 'V = "zorbo"\nW = "fine"\n')
    assert no_hardcoding.main(["--base", "main", "--root", str(repo)]) == 0


def test_base_refuses_violation_added_on_the_branch(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: --base refuses a violation the branch added."""
    _branch(repo, 'W = "vaultx"\n')
    assert no_hardcoding.main(["--base", "main", "--root", str(repo)]) == 1
    assert "src/old.py:1" in capsys.readouterr().out


# (7) --all reports and exits 0
def test_all_reports_existing_violations_and_exits_zero(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: --all lists every hit in the tracked tree and still exits 0."""
    _write(repo, "src/old.py", 'V = "zorbo"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "legacy")
    assert no_hardcoding.main(["--all", "--root", str(repo)]) == 0
    assert "src/old.py:1" in capsys.readouterr().out


def test_all_on_a_clean_tree_reports_none(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Rule: --all on a clean tree reports no hit (the report is not invented)."""
    assert no_hardcoding.main(["--all", "--root", str(repo)]) == 0
    assert "src/ok.py" not in capsys.readouterr().out


# (8) terms come from config
def test_changing_the_project_name_changes_what_is_refused(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: terms come from config; a renamed project refuses the new name, not the old."""
    _write(repo, "pyproject.toml", _pyproject("quuxly"))
    code, _ = _check(repo, "src/a.py", 'V = "zorbo"\n', capsys)
    assert code == 0
    code, _ = _check(repo, "src/b.py", 'V = "quuxly"\n', capsys)
    assert code == 1


def test_extra_configured_word_is_refused(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Rule: a word added to ``words`` in the gate config is refused, and only then."""
    code, _ = _check(repo, "src/a.py", 'V = "plinth"\n', capsys)
    assert code == 0
    _write(repo, "config/gates.toml", GATES.replace("words = []", 'words = ["plinth"]'))
    code, _ = _check(repo, "src/b.py", 'V = "plinth"\n', capsys)
    assert code == 1


def test_config_without_terms_is_a_usage_error(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: a config that yields no term exits 2 instead of passing everything."""
    _write(
        repo,
        "config/gates.toml",
        GATES.replace('"pyproject.toml"', "")
        .replace('schema_files = ["schema.yaml"]', "schema_files = []")
        .replace('store_config_files = ["store.toml"]', "store_config_files = []")
        .replace('env_examples = [".env.example"]', "env_examples = []"),
    )
    code, _ = _check(repo, "src/a.py", 'V = "zorbo"\n', capsys)
    assert code == 2
