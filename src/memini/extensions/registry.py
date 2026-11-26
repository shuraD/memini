"""The registry extension: check the capability registry and guard commits against it.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from pathlib import Path


def check_registry(path: Path | None = None) -> list[str]:
    """Check the registry at ``path`` (default file) and return the problems found."""
    raise NotImplementedError


def guard_commit(hook: str, message_file: Path | None = None) -> int:
    """Run the commit ``hook`` on ``message_file`` against the registry; return the exit code."""
    raise NotImplementedError
