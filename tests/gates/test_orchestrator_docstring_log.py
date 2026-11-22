"""The functionality docstring gate (owner 2026-11-22, task F) and the log command (task G).

``gates.docstring_problems(repo, base, rev, roots)`` refuses a function ``base..rev`` adds or
changes under ``roots`` without a docstring or with an empty first line; an unchanged function
is never refused, and an empty ``roots`` turns the gate off. ``log`` prints the ops-ledger rows
one line each in local ``HH:MM``, cut to the terminal width, with ``-n``, ``--task`` and ``-f``.
Every test builds real temp folders; git runs with no ``GIT_*`` variable of the caller.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from tools.orchestrator import cli, gates, state

GIT = shutil.which("git") or "git"


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No ``GIT_*`` variable of the caller reaches a git call of a test or of the gate."""
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        monkeypatch.delenv(name)


def _git(repo: Path, *args: str) -> str:
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(  # noqa: S603 — test-only, fixed git args
        [GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True, env=clean
    ).stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    return _git(repo, "rev-parse", "HEAD")


BASE = {
    "src/pkg/old.py": "def f_untouched():\n    return 1\n",
    "src/pkg/chg.py": 'def f_doc_removed():\n    """Return one."""\n    return 1\n',
}
REV = {
    "src/pkg/old.py": BASE["src/pkg/old.py"]
    + '\n\ndef f_added_next():\n    """Return two."""\n    return 2\n',
    "src/pkg/chg.py": "def f_doc_removed():\n    return 2\n",
    "src/pkg/new.py": (
        "def f_missing():\n    return 1\n\n\n"
        'def f_blank_first():\n    """\n    Return two.\n    """\n    return 2\n\n\n'
        'def f_documented():\n    """Return three."""\n    return 3\n\n\n'
        "class K:\n    def m_missing(self):\n        return 4\n"
    ),
    "tools/x.py": "def f_outside():\n    return 1\n",
}


@pytest.mark.parametrize(
    ("name", "refused"),
    [
        ("f_missing", True),
        ("f_blank_first", True),
        ("f_doc_removed", True),
        ("m_missing", True),
        ("f_documented", False),
        ("f_added_next", False),
        ("f_untouched", False),
        ("f_outside", False),
    ],
)
def test_a_changed_function_needs_its_functionality_line(
    tmp_path: Path, name: str, refused: bool
) -> None:
    """Rule: a function added or changed under the roots with no docstring or an empty first
    line is refused; a documented or unchanged one, or one outside the roots, never is; with no
    roots the gate refuses nothing."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "x")
    _git(repo, "config", "user.email", "t@example.invalid")
    base = _commit(repo, BASE)
    rev = _commit(repo, REV)
    problems = gates.docstring_problems(repo, base, rev, ["src/"])
    assert any(name in p for p in problems) is refused, problems
    assert gates.docstring_problems(repo, base, rev, []) == []


ROWS = [
    ("2026-11-22T10:05:00+00:00", "T-1", "first_row", "r"),
    ("2026-11-22T10:06:00+00:00", "T-2", "other_task", "r"),
    ("2026-11-22T10:07:00+00:00", "T-1", "long_row", "x" * 200),
    ("2026-11-22T10:08:00+00:00", "T-1", "last_row", "r"),
]


def _row(at: str, target: str, action: str, reason: str) -> str:
    rec = {"at": at, "actor": "orchestrator", "action": action, "target": target}
    return json.dumps({**rec, "reason": reason, "details": {}}) + "\n"


@pytest.fixture
def utc_plus_3() -> Iterator[None]:
    """The local time zone is UTC+3 for the test, restored after it."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TZ", "Etc/GMT-3")
        time.tzset()
        yield
    time.tzset()


@pytest.mark.usefixtures("utc_plus_3")
def test_log_prints_the_last_rows_of_a_task_in_local_time_cut_to_the_width(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rule: log prints the last -n rows, only --task's rows when given, each as local HH:MM
    cut to the terminal width; -f prints a row written while it runs and ends on Ctrl+C."""
    repo = tmp_path / "r"
    repo.mkdir()
    ledger = tmp_path / "state" / state.OPS_LEDGER
    ledger.parent.mkdir()
    ledger.write_text("".join(_row(*r) for r in ROWS))
    over = ["--config-json", json.dumps({"repo": str(repo), "state_dir": str(ledger.parent)})]
    monkeypatch.setenv("COLUMNS", "40")

    assert cli.main(["log", "-n", "2", *over]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("13:07 ")
    assert "long_row" in lines[0]
    assert "last_row" in lines[1]
    assert all(len(x) <= 40 for x in lines)

    assert cli.main(["log", "--task", "T-2", *over]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith("13:06 ")
    assert "other_task" in line

    sleeps: list[float] = []

    def tick(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 1:
            with ledger.open("a") as fh:
                fh.write(_row("2026-11-22T10:09:00+00:00", "T-1", "new_row", "r"))
            return
        raise KeyboardInterrupt  # the person stops it; also bounds a loop that never ends

    monkeypatch.setattr(time, "sleep", tick)
    assert cli.main(["log", "-f", "-n", "0", *over]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("13:09 ")
    assert "new_row" in lines[0]
