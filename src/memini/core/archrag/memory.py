"""The ArchRAG memory: unit ingestion, placement into communities and hierarchy consolidation.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.infra.graph.store import GraphStore


def ingest_units(
    store: GraphStore,
    scope: str,
    items: Sequence[Mapping[str, Any]],
    *,
    label: str | None = None,
    updated_by: str = "api",
) -> list[str]:
    """Write and embed the memory ``items`` of ``scope`` and return their ids."""
    raise NotImplementedError


def attach_unit(store: GraphStore, scope: str, unit_id: str, vector: Sequence[float]) -> str | None:
    """Place unit ``unit_id`` in its nearest community by ``vector``; return it or None."""
    raise NotImplementedError


def maybe_consolidate(store: GraphStore, scope: str) -> bool:
    """Consolidate ``scope`` when its limits are reached and return whether it ran."""
    raise NotImplementedError


def consolidate(store: GraphStore, scope: str, *, full: bool = False) -> dict[str, Any]:
    """Rebuild or update the hierarchy of ``scope`` (fully when ``full``) and return a report."""
    raise NotImplementedError


def refresh_community_metrics(store: GraphStore, scope: str) -> dict[str, Any]:
    """Recompute the metrics of the communities of ``scope`` and return a report."""
    raise NotImplementedError


def build_hierarchy(store: GraphStore, scope: str) -> int:
    """Build the community levels of ``scope`` and return how many levels were built."""
    raise NotImplementedError


def link_communities(store: GraphStore, scope: str, level: int) -> int:
    """Link the communities of ``level`` in ``scope`` and return how many links were written."""
    raise NotImplementedError


def summarize_communities(
    store: GraphStore, scope: str, *, level: int | None = None, only_dirty: bool = True
) -> int:
    """Summarise the (dirty) communities of ``scope`` at ``level`` and return how many."""
    raise NotImplementedError
