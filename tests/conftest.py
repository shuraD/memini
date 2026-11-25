"""Session-wide test protection: no git hook variable reaches a test.

When pytest runs from a git hook, git exports GIT_DIR, GIT_INDEX_FILE, GIT_WORK_TREE and
others; a fixture that builds a temporary repo would then act on the real repository
(B-orchestrator-013). Every GIT_* variable is removed for the whole session.
"""

from __future__ import annotations

import os


def pytest_configure() -> None:
    """Strip every GIT_* variable before any test or fixture runs."""
    for name in [n for n in os.environ if n.startswith("GIT_")]:
        del os.environ[name]
