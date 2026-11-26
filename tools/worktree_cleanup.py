"""Remove the linked worktrees whose work is finished (called by ``.githooks/post-merge``).

A worktree goes only when it is clean, its HEAD is an ancestor of the main branch, no process
has its working directory inside it and no file in it changed lately; paths matching the
``keep`` patterns of ``worktree_cleanup.toml`` stay. Removal is ``git worktree remove`` without
force: no ``rm``, no branch deleted. Every worktree gets one line; the exit code is always 0 so
the hook never fails a merge. Standard library only.
"""

from __future__ import annotations

import fnmatch
import subprocess
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

CONFIG = Path(__file__).with_name("worktree_cleanup.toml")


def _run(*argv: str) -> subprocess.CompletedProcess[str]:
    """Run a fixed argv (no shell); never raise on a non-zero exit."""
    return subprocess.run(argv, capture_output=True, text=True, check=False)  # noqa: S603


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run("git", "-C", str(repo), *args)


def load_config(path: Path = CONFIG) -> dict[str, object]:
    """Return the ``[worktrees]`` table of ``path`` (empty when the file is absent)."""
    if not path.exists():
        return {}
    table: dict[str, object] = tomllib.loads(path.read_text(encoding="utf-8")).get("worktrees", {})
    return table


def worktrees(repo: Path) -> list[Path]:
    """Return every worktree path of ``repo``; the first is the main checkout."""
    out = _git(repo, "worktree", "list", "--porcelain").stdout
    return [
        Path(x.removeprefix("worktree ")) for x in out.splitlines() if x.startswith("worktree ")
    ]


def in_use(path: Path) -> bool:
    """Return True when a process has its working directory inside ``path``."""
    res = _run("lsof", "-a", "-d", "cwd", "-Fn")
    root = str(path.resolve())
    return any(
        line[1:] == root or line[1:].startswith(root + "/")
        for line in res.stdout.splitlines()
        if line.startswith("n")
    )


def recently_changed(path: Path, minutes: float, now: float | None = None) -> bool:
    """Return True when a file under ``path`` (outside ``.git``) changed within ``minutes``."""
    limit = (time.time() if now is None else now) - minutes * 60
    for f in path.rglob("*"):
        if ".git" in f.relative_to(path).parts[:1]:
            continue
        try:
            if f.lstat().st_mtime >= limit:
                return True
        except OSError:
            continue
    return False


def keep_reason(repo: Path, path: Path, cfg: dict[str, object], main: str) -> str:
    """Return why ``path`` stays, or "" when it may be removed."""
    patterns = [str(p) for p in cfg.get("keep", [])]  # type: ignore[attr-defined]
    quiet = float(cfg.get("quiet_minutes", 30))  # type: ignore[arg-type]
    checks: tuple[tuple[Callable[[], bool], str], ...] = (
        (
            lambda: any(
                fnmatch.fnmatch(str(path), p) or fnmatch.fnmatch(path.name, p) for p in patterns
            ),
            "listed in keep",
        ),
        (lambda: not path.exists(), "missing (pruned)"),
        (lambda: bool(_git(path, "status", "--porcelain").stdout.strip()), "not clean"),
        (
            lambda: _git(repo, "merge-base", "--is-ancestor", _head(path), main).returncode != 0,
            f"HEAD not merged into {main}",
        ),
        (lambda: in_use(path), "a process works in it"),
        (lambda: recently_changed(path, quiet), "changed lately"),
    )
    return next((why for test, why in checks if test()), "")


def _head(path: Path) -> str:
    return _git(path, "rev-parse", "HEAD").stdout.strip() or "HEAD"


def clean(repo: Path, cfg: dict[str, object]) -> list[str]:
    """Remove the finished worktrees of ``repo``; return one report line per worktree."""
    main = str(cfg.get("main_branch", "main"))
    lines = []
    for path in worktrees(repo)[1:]:
        why = keep_reason(repo, path, cfg, main)
        if not why:
            res = _git(repo, "worktree", "remove", str(path))
            why = "" if res.returncode == 0 else f"remove refused: {res.stderr.strip()[:120]}"
        lines.append(f"removed {path}" if not why else f"kept {path}: {why}")
    _git(repo, "worktree", "prune")
    return lines


def main() -> int:
    """Clean when the current branch is the main branch; always return 0."""
    try:
        repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip())
        cfg = load_config()
        branch = _git(repo, "branch", "--show-current").stdout.strip()
        if branch == cfg.get("main_branch", "main"):
            for line in clean(repo, cfg):
                print(f"worktree-cleanup: {line}")
    except Exception as exc:  # a cleanup problem never fails a merge
        print(f"worktree-cleanup: skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
