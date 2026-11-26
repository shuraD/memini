"""Entities of an extraction: validation, relations, labels, attribute text and embeddings.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.core.archrag.links import Relation
from memini.infra.graph.store import GraphStore


def validate_entities(
    replies: Sequence[Mapping[str, Any]], artifact_id: str, source: str
) -> list[dict[str, Any]]:
    """Validate the entities in LLM ``replies`` for ``artifact_id`` and return the kept ones."""
    raise NotImplementedError


def extract_relations(
    entities: Sequence[Mapping[str, Any]], replies: Sequence[Mapping[str, Any]], source: str
) -> list[Relation]:
    """Read the relations between ``entities`` from LLM ``replies`` and return them."""
    raise NotImplementedError


def derive_labels(artifact: Mapping[str, Any], topics: Sequence[str]) -> list[str]:
    """Derive the labels of ``artifact`` from its fields and ``topics`` and return them."""
    raise NotImplementedError


def attribute_text(entity: Mapping[str, Any], labels: Sequence[str]) -> str:
    """Compose the text to embed for ``entity`` with its ``labels`` and return it."""
    raise NotImplementedError


def embed_entities(
    entities: Sequence[Mapping[str, Any]], labels: Sequence[str]
) -> list[dict[str, Any]]:
    """Embed the attribute text of ``entities`` and return them with their vectors."""
    raise NotImplementedError


def reembed_scope(store: GraphStore, scope: str) -> int:
    """Re-embed every entity of ``scope`` and return how many were embedded."""
    raise NotImplementedError
