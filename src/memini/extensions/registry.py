"""The registry extension: check the capability registry and guard commits against it.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

import logging
from pathlib import Path

_LOG = logging.getLogger(__name__)

APPROVAL_PREFIX = "OWNER-APPROVED-REMOVAL:"
"""The start of the owner approval line that lets a commit remove protected capabilities."""

COMMENT_PREFIX = "#"
"""Lines of a commit message starting with this are git comments and never count."""

PRE_COMMIT = "pre-commit"
COMMIT_MSG = "commit-msg"
HOOKS = (PRE_COMMIT, COMMIT_MSG)


def check_registry(path: Path | None = None) -> list[str]:
    """Check the registry at ``path`` (default file) and return the problems found."""
    raise NotImplementedError


def _has_approval(message_file: Path | None) -> bool:
    """Tell whether the message in ``message_file`` holds an owner approval line; return it.

    A line counts when, stripped of surrounding whitespace, it starts with ``APPROVAL_PREFIX``
    followed by a non-empty ref; git comment lines never count; ``None`` means no message.
    """
    if message_file is None:
        return False
    for line in message_file.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text.startswith(COMMENT_PREFIX) or not text.startswith(APPROVAL_PREFIX):
            continue
        if text[len(APPROVAL_PREFIX) :].strip():
            return True
    return False


def guard_commit(hook: str, message_file: Path | None = None) -> int:
    """Run the commit ``hook`` on ``message_file`` against the registry; return the exit code.

    ``hook`` is ``pre-commit`` (prints the problems, never blocks) or ``commit-msg``
    (prints the problems and returns 1 when the registry reports problems and the message
    has no owner approval line); any other value raises ``ValueError``.
    """
    if hook not in HOOKS:
        raise ValueError(f"unknown hook {hook!r}; expected one of {HOOKS}")
    problems = check_registry()
    if not problems:
        return 0
    if hook == COMMIT_MSG and _has_approval(message_file):
        return 0
    for problem in problems:
        _LOG.warning("%s: %s", hook, problem)
    return 1 if hook == COMMIT_MSG else 0
