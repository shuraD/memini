"""Extraction of entities and relations from a scope's artifacts, and their storage.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.infra.graph.store import GraphStore


def extract_scope(
    store: GraphStore,
    scope: str,
    *,
    only: Sequence[str] = (),
    limit: int = 0,
    force: bool = False,
    stamp_only: bool = False,
    relink_only: bool = False,
) -> dict[str, Any]:
    """Extract the selected artifacts of ``scope`` and return the run's report."""
    raise NotImplementedError


def extract_artifact(
    store: GraphStore,
    scope: str,
    artifact: Mapping[str, Any],
    text: str,
    persona: Mapping[str, Any],
    *,
    drop_fallbacks: bool = False,
    chain_kind: str | None = None,
) -> dict[str, Any]:
    """Extract and store the entities of ``artifact`` from ``text`` and return its report."""
    raise NotImplementedError


async def extract_entities(
    windows: Sequence[Mapping[str, Any]],
    persona: Mapping[str, Any],
    *,
    vocabulary: Mapping[str, Sequence[str]],
    labels: Sequence[str],
    parser_entities: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Ask the LLM for the entities of each of ``windows`` and return the merged entities."""
    raise NotImplementedError


def store_entities(
    store: GraphStore,
    scope: str,
    artifact_id: str,
    entities: Sequence[Mapping[str, Any]],
    *,
    updated_by: str,
    chain_kind: str | None = None,
) -> list[str]:
    """Write ``entities`` of artifact ``artifact_id`` into ``scope`` and return their ids."""
    raise NotImplementedError


def write_code_edges(store: GraphStore, scope: str, edges: Sequence[Mapping[str, Any]]) -> int:
    """Write the code ``edges`` into ``scope`` and return how many were written."""
    raise NotImplementedError
