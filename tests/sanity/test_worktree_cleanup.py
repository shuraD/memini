"""The post-merge cleanup removes only finished linked worktrees and never fails a merge."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from tools import worktree_cleanup as wc

GIT = shutil.which("git") or "git"
ROOT = Path(__file__).resolve().parents[2]
OLD = time.time() - 3600 * 5


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    res = subprocess.run(  # noqa: S603 — fixed git args in a temp repo
        [GIT, "-C", str(cwd), *args], capture_output=True, text=True, check=True, env=env
    )
    return res.stdout


def _age(path: Path) -> None:
    for f in path.rglob("*"):
        if not f.is_symlink():
            os.utime(f, (OLD, OLD))


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    r = tmp_path / "main-checkout"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.name", "t")
    _git(r, "config", "user.email", "t@example.invalid")
    (r / "a.txt").write_text("a")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "x")
    monkeypatch.setattr(wc, "in_use", lambda _p: False)
    return r


def _linked(repo: Path, name: str) -> Path:
    path = repo.parent / name
    _git(repo, "worktree", "add", "-q", "-b", name, str(path))
    _age(path)
    return path


CFG: dict[str, object] = {"keep": [], "quiet_minutes": 30, "main_branch": "main"}


def test_a_merged_clean_old_worktree_is_removed_and_pruned(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finished work goes: removed line, directory gone, `git worktree prune` runs."""
    path = _linked(repo, "done")
    calls: list[tuple[str, ...]] = []
    real = wc._git

    def spy(r: Path, *args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return real(r, *args)

    monkeypatch.setattr(wc, "_git", spy)
    assert wc.clean(repo, CFG) == [f"removed {path}"]
    assert not path.exists()
    assert ("worktree", "prune") in calls


def test_every_removal_is_without_force_and_no_branch_is_deleted(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never --force, never `branch -d/-D`; the branch of a removed worktree survives."""
    _linked(repo, "done")
    calls: list[tuple[str, ...]] = []
    real = wc._git

    def spy(r: Path, *args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return real(r, *args)

    monkeypatch.setattr(wc, "_git", spy)
    wc.clean(repo, CFG)
    flat = [x for c in calls for x in c]
    assert "--force" not in flat and "-f" not in flat and "branch" not in flat
    assert "done" in _git(repo, "branch", "--list", "done")


def _unmerged(repo: Path) -> Path:
    path = _linked(repo, "wip")
    (path / "b.txt").write_text("b")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "wip")
    _age(path)
    return path


def _dirty(repo: Path) -> Path:
    path = _linked(repo, "dirty")
    (path / "u.txt").write_text("u")
    _age(path)
    return path


def _recent(repo: Path) -> Path:
    path = repo.parent / "fresh"  # created now: its files are not aged
    _git(repo, "worktree", "add", "-q", "-b", "fresh", str(path))
    return path


@pytest.mark.parametrize(
    ("make", "cfg", "why"),
    [
        (lambda r: _linked(r, "keepme"), {**CFG, "keep": ["keep*"]}, "keep"),
        (_dirty, CFG, "not clean"),
        (_unmerged, CFG, "not merged"),
        (_recent, CFG, "changed lately"),
    ],
    ids=["keep-pattern", "dirty", "unmerged", "recent-file"],
)
def test_a_worktree_that_is_not_finished_is_kept_with_its_reason(
    repo: Path, make: object, cfg: dict[str, object], why: str
) -> None:
    """Each safety check keeps the worktree and says why."""
    path = make(repo)  # type: ignore[operator]
    [line] = wc.clean(repo, cfg)
    assert line.startswith(f"kept {path}") and why in line
    assert path.exists()


def test_a_worktree_with_a_process_inside_is_kept(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process working in the worktree keeps it."""
    path = _linked(repo, "busy")
    monkeypatch.setattr(wc, "in_use", lambda p: p == path)
    [line] = wc.clean(repo, CFG)
    assert "kept" in line and "process" in line and path.exists()


def test_recently_changed_uses_the_given_now_and_ignores_git(tmp_path: Path) -> None:
    """A file newer than `minutes` before `now` counts; .git changes do not."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "x").write_text("x")
    f = tmp_path / "f"
    f.write_text("f")
    mtime = f.stat().st_mtime
    assert wc.recently_changed(tmp_path, 30, now=mtime + 60)
    assert not wc.recently_changed(tmp_path, 30, now=mtime + 31 * 60)
    os.utime(f, (OLD, OLD))
    assert not wc.recently_changed(tmp_path, 30)


def test_the_main_checkout_is_never_removed(repo: Path) -> None:
    """With no linked worktree nothing is reported and the main checkout stays."""
    assert wc.clean(repo, CFG) == []
    assert (repo / "a.txt").exists()


def test_nothing_runs_when_the_branch_is_not_main(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On another branch main() prints nothing, removes nothing, returns 0."""
    path = _linked(repo, "done")
    _git(repo, "checkout", "-q", "-b", "feature")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(wc, "load_config", lambda: CFG)
    assert wc.main() == 0
    assert capsys.readouterr().out == "" and path.exists()


def test_on_main_the_cleanup_prints_the_prefixed_line(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() on main removes the finished worktree and reports it."""
    path = _linked(repo, "done")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(wc, "load_config", lambda: CFG)
    assert wc.main() == 0
    assert f"worktree-cleanup: removed {path}" in capsys.readouterr().out
    assert not path.exists()


def test_main_returns_zero_when_anything_fails(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cleanup error never fails a merge."""
    monkeypatch.chdir(repo)

    def boom() -> dict[str, object]:
        raise RuntimeError("bad config")

    monkeypatch.setattr(wc, "load_config", boom)
    assert wc.main() == 0


def test_the_post_merge_hook_is_executable_and_exits_zero_when_python_fails(repo: Path) -> None:
    """The hook swallows a failing interpreter."""
    hook = ROOT / ".githooks" / "post-merge"
    assert os.access(hook, os.X_OK)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["MEMINI_PYTHON"] = "false"
    res = subprocess.run(  # noqa: S603 — the repo's own hook in a temp repo
        [str(hook)], cwd=repo, env=env, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0
