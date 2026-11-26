"""Runtime plumbing shared by the entry points: settings, the production-host guard, the store.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from memini.infra.graph.store import GraphStore


def setting(
    section: str, key: str, env: str | None, default: Any, cast: Callable[[str], Any] = str
) -> Any:
    """Read ``key`` of ``section`` (``env`` overrides), cast it; return it or ``default``."""
    raise NotImplementedError


def refuse_production_host(action: str) -> None:
    """Raise when the configured database host is not local, naming ``action``; returns nothing."""
    raise NotImplementedError


def open_store(
    *, guard: bool, scope: str | None = None, project: str | None = None
) -> tuple[GraphStore, str]:
    """Connect a graph store (guarded when ``guard``) and return it with the resolved scope."""
    raise NotImplementedError
