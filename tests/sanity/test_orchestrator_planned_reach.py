"""The reachability gate counts the approved skeleton's planned calls (owner 2026-11-27).

Owner words: "approve: reachability counts the skeleton's planned calls (A)". A callee ticket
runs beside the ticket that writes its caller's body, so the caller is still a stub: a function
is reached when a path of real calls or planned calls (``planned``) leads to it from the top
caller. A throwaway git repository with two commits; nothing under test is mocked.
"""

from __future__ import annotations

from pathlib import Path

from tests.gates.test_orchestrator_reachability import (  # noqa: F401  (_no_git_env: autouse)
    _commit,
    _git,
    _no_git_env,
)
from tools.orchestrator import gates

APP = "src/pkg/app.py"
STORE = "src/pkg/store.py"
STUB = "def main():\n    raise NotImplementedError\n"
WRITE = "def write(value):\n    return _fold(value)\n\n\ndef _fold(value):\n    return value\n"


def test_a_callee_reached_only_through_a_planned_call_and_its_real_helper_pass(
    tmp_path: Path,
) -> None:
    """Without planned edges the callee and its helper are refused; with the skeleton's edge
    main -> write both pass: write by the planned call, _fold by write's real call."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "x")
    _git(repo, "config", "user.email", "t@example.invalid")
    base = _commit(repo, {APP: STUB, STORE: "def write(value):\n    raise NotImplementedError\n"})
    rev = _commit(repo, {STORE: WRITE})
    top = "pkg.app:main"
    refused = gates.reachability_problems(repo, base, rev, top)
    assert refused == [
        f"{STORE}:_fold is not reachable from {top}",
        f"{STORE}:write is not reachable from {top}",
    ]
    planned = {(APP, "main"): [(STORE, "write")]}
    assert gates.reachability_problems(repo, base, rev, top, planned=planned) == []
