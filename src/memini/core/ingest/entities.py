"""Entities of an extraction: validation, relations, labels, attribute text and embeddings.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.core.archrag.links import Relation
from memini.infra.graph.corpus import read_units
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, get_driver, write_vectors
from memini.infra.llm.client import embed_texts

EMBED_BATCH = 128
"""How many attribute texts one embedding call receives during a re-embed (card T98)."""

ARTIFACT_LABELS = "artifact_labels"
"""The read_units field holding the labels of the artifact that owns an entity."""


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
    """Re-embed every entity of ``scope`` in the connected ``store``; return how many were written.

    Each entity's attribute text is composed from the entity row and the labels of the
    artifact that owns it, embedded in batches of :data:`EMBED_BATCH`, and written as the
    entity's main embedding property; nothing else on the node changes.
    """
    names = load_schema().names
    label = names.labels.entity
    p = names.properties
    fields = [p.id, p.name, p.type, p.summary, ARTIFACT_LABELS]
    rows = read_units(store, scope, label, fields)
    if not rows:
        return 0
    texts = [attribute_text(row, list(row.get(ARTIFACT_LABELS) or [])) for row in rows]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        vectors.extend(embed_texts(texts[start : start + EMBED_BATCH]))
    by_id = {str(row[p.id]): vector for row, vector in zip(rows, vectors, strict=True)}
    return write_vectors(get_driver(), label, p.embedding, scope, by_id, database=store.database)
