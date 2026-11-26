"""Retrieval: the routes that collect the context of a question from a scope's graph.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.infra.graph.store import GraphStore


def retrieve(
    store: GraphStore, scope: str, question: str, params: Mapping[str, Any], route: str
) -> list[dict[str, Any]]:
    """Retrieve the results for ``question`` in ``scope`` along ``route`` and return them."""
    raise NotImplementedError


def structured_documents(
    store: GraphStore, scope: str, question: str, params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Return the documents of ``scope`` whose structured fields match ``question``."""
    raise NotImplementedError


def community_members(
    store: GraphStore, scope: str, vector: Sequence[float], params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Return the members of the communities of ``scope`` nearest to ``vector``."""
    raise NotImplementedError


def community_summaries(
    store: GraphStore, scope: str, vector: Sequence[float], params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Return the summaries of the communities of ``scope`` nearest to ``vector``."""
    raise NotImplementedError


def entity_search(
    store: GraphStore, scope: str, vector: Sequence[float], params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Return the entities of ``scope`` nearest to ``vector`` with their neighbours."""
    raise NotImplementedError


def enumerate_units(
    store: GraphStore, scope: str, question: str, params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Return every unit of ``scope`` that the listing ``question`` asks for."""
    raise NotImplementedError
