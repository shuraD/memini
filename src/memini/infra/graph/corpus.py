"""The corpus side of the graph: artifacts, their chunks, links, unit reads and the vocabulary.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.infra.graph.store import GraphStore


def register_artifact(
    store: GraphStore,
    scope: str,
    artifact: Mapping[str, Any],
    chunk_ids: Sequence[str],
    *,
    updated_by: str,
    structure: Mapping[str, Any] | None = None,
) -> str:
    """Write ``artifact`` of ``scope`` linked to its ``chunk_ids`` and return the artifact id."""
    raise NotImplementedError


def compose_artifact(store: GraphStore, scope: str, artifact_id: str) -> dict[str, Any] | None:
    """Rebuild artifact ``artifact_id`` of ``scope`` from its chunks; return it or None."""
    raise NotImplementedError


def select_artifacts(
    store: GraphStore,
    scope: str,
    *,
    only: Sequence[str] = (),
    force: bool = False,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Return the artifacts of ``scope`` still to process, filtered by ``only`` and ``limit``."""
    raise NotImplementedError


def write_links(store: GraphStore, scope: str, rel: str, rows: Sequence[Mapping[str, Any]]) -> int:
    """Write the ``rel`` relations described by ``rows`` in ``scope`` and return how many."""
    raise NotImplementedError


def read_units(
    store: GraphStore,
    scope: str,
    label: str,
    fields: Sequence[str],
    *,
    where: Mapping[str, Any] | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Read the ``fields`` of the ``label`` nodes of ``scope`` matching ``where``; return rows."""
    raise NotImplementedError


def vocabulary(store: GraphStore, scope: str) -> dict[str, list[str]]:
    """Return the vocabulary of ``scope``: each kind of name mapped to its known values."""
    raise NotImplementedError


def project_scope(
    store: GraphStore,
    *,
    scope: str | None = None,
    project: str | None = None,
    updated_by: str = "gateway",
) -> str:
    """Resolve the scope of ``project`` (or the given ``scope``), registering it; return it."""
    raise NotImplementedError
