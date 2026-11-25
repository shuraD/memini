"""B-orchestrator-013: tests never see the git hook variables."""

from __future__ import annotations

import os


def test_no_git_hook_variable_is_visible_inside_tests() -> None:
    """Rule: tests/conftest strips every GIT_* variable; tmp-repo fixtures stay in their repo."""
    assert [n for n in os.environ if n.startswith("GIT_")] == []
