"""Runtime plumbing shared by the entry points: settings, the production-host guard, the store.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable
from typing import Any

from memini.infra import paths
from memini.infra.graph.store import GraphStore

_RUNTIME_FILE = "runtime.toml"


def setting(
    section: str, key: str, env: str | None, default: Any, cast: Callable[[str], Any] = str
) -> Any:
    """Read ``key`` of ``section`` (``env`` overrides), cast it; return it or ``default``.

    Takes the TOML table ``section`` and its ``key`` in ``runtime.toml`` under
    ``config_dir()``, the environment variable name ``env`` (``None`` consults no
    environment), the ``default`` and the ``cast`` applied to a found value.
    Returns ``cast`` of the non-empty environment value, else ``cast`` of the file
    value, else ``default`` unchanged; a missing file, section or key falls through.
    """
    if env is not None:
        raw = os.environ.get(env)
        if raw:
            return cast(raw)
    path = paths.config_dir() / _RUNTIME_FILE
    if path.is_file():
        with path.open("rb") as handle:
            table = tomllib.load(handle).get(section)
        if isinstance(table, dict) and key in table:
            return cast(table[key])
    return default


def refuse_production_host(action: str) -> None:
    """Raise when the configured database host is not local, naming ``action``; returns nothing."""
    raise NotImplementedError


def open_store(
    *, guard: bool, scope: str | None = None, project: str | None = None
) -> tuple[GraphStore, str]:
    """Connect a graph store (guarded when ``guard``) and return it with the resolved scope."""
    raise NotImplementedError
