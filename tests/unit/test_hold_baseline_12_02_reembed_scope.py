"""baseline-12-02 acceptance (T98): ``entities.reembed_scope`` against the test Neo4j.

The Neo4j settings come only from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE.
Entity nodes are seeded and read back through a plain driver; each test uses its own scopes
(prefix ``qa-b1202-``), removed before and after. The stubbed collaborators (read_units,
attribute_text, embed_texts / embed_whole) are faked through their frozen signatures; the
vector write goes to the real database.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import neo4j
import pytest

from memini.core.ingest import entities
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b1202-"
SCOPE = PREFIX + "main"
OTHER = PREFIX + "other"
EMPTY = PREFIX + "empty"
BIG = PREFIX + "big"
NAMES = load_schema().names
P = NAMES.properties
ENTITY = NAMES.labels.entity
LABELS_PROP = "labels"  # the entity node's own labels property (never used for the text)
ARTIFACT_LABELS = "artifact_labels"  # the owning artifact's labels, as read_units returns them
BATCH = 128
BIG_COUNT = 130

OLD_VEC = [9.0, 9.0, 9.0]
OLD_CODE = [7.0, 7.0, 7.0]

ROWS: dict[str, list[dict[str, Any]]] = {
    SCOPE: [
        {
            P.id: "e1",
            P.name: "alpha",
            P.type: "thing",
            P.summary: "first",
            LABELS_PROP: ["own1"],
            ARTIFACT_LABELS: ["x"],
        },
        {
            P.id: "e2",
            P.name: "beta",
            P.type: "item",
            P.summary: "second",
            LABELS_PROP: ["own2"],
            ARTIFACT_LABELS: None,
        },
    ],
    OTHER: [
        {
            P.id: "e1",
            P.name: "alpha",
            P.type: "thing",
            P.summary: "first",
            LABELS_PROP: ["own1"],
            ARTIFACT_LABELS: ["x"],
        },
    ],
    EMPTY: [],
    BIG: [
        {
            P.id: f"b{i}",
            P.name: f"n{i}",
            P.type: "t",
            P.summary: "s",
            LABELS_PROP: ["own"],
            ARTIFACT_LABELS: ["a"],
        }
        for i in range(BIG_COUNT)
    ],
}


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


def _vector(text: str) -> list[float]:
    """A deterministic vector per text."""
    return [float(len(text)), float(sum(map(ord, text)) % 997), 0.5]


class Fakes:
    """Fakes for the stubbed collaborators; they record what they receive."""

    def __init__(self) -> None:
        self.reads: list[tuple[str, str, list[str]]] = []
        self.attr_calls: list[tuple[dict[str, Any], list[str]]] = []
        self.embedded: list[str] = []
        self.text_batches: list[int] = []
        self.whole_batches: list[int] = []

    def read_units(
        self,
        store: Any,
        scope: str,
        label: str,
        fields: Sequence[str],
        *,
        where: Mapping[str, Any] | None = None,
        limit: int = 0,
    ) -> list[dict[str, Any]]:
        self.reads.append((scope, label, list(fields)))
        if label != ENTITY:
            return []
        return [dict(row) for row in ROWS.get(scope, [])]

    def attribute_text(self, entity: Mapping[str, Any], labels: Sequence[str]) -> str:
        self.attr_calls.append((dict(entity), list(labels)))
        return f"{entity[P.name]}|{entity[P.type]}|{','.join(labels)}"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.text_batches.append(len(texts))
        self.embedded.extend(texts)
        return [_vector(t) for t in texts]

    def embed_whole(
        self, texts: Sequence[str], *, batch: int = 100, fail_open: bool = False
    ) -> list[list[float] | None]:
        self.whole_batches.append(batch)
        self.embedded.extend(texts)
        return [_vector(t) for t in texts]


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Fakes:
    fake = Fakes()
    monkeypatch.setattr("memini.infra.graph.corpus.read_units", fake.read_units)
    monkeypatch.setattr(entities, "read_units", fake.read_units, raising=False)
    monkeypatch.setattr(entities, "attribute_text", fake.attribute_text)
    monkeypatch.setattr("memini.infra.llm.client.embed_texts", fake.embed_texts)
    monkeypatch.setattr("memini.infra.llm.client.embed_whole", fake.embed_whole)
    monkeypatch.setattr(entities, "embed_texts", fake.embed_texts, raising=False)
    monkeypatch.setattr(entities, "embed_whole", fake.embed_whole, raising=False)
    return fake


class Probe:
    """A plain driver to seed entity nodes and read back their embeddings."""

    def __init__(self) -> None:
        self.driver = neo4j.GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )

    def cleanup(self) -> None:
        self.driver.execute_query(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix DETACH DELETE n",
            {"prefix": PREFIX},
            database_=_database(),
        )

    def seed(self, scope: str) -> None:
        for row in ROWS[scope]:
            self.driver.execute_query(
                f"CREATE (n:`{ENTITY}`) SET n = $props, n.`{P.scope}` = $scope, "
                f"n.`{P.embedding}` = $old, n.`{P.embedding_code}` = $code",
                {
                    "props": {
                        k: v for k, v in row.items() if v is not None and k != ARTIFACT_LABELS
                    },
                    "scope": scope,
                    "old": OLD_VEC,
                    "code": OLD_CODE,
                },
                database_=_database(),
            )

    def vectors(self, scope: str) -> dict[str, tuple[list[float], list[float]]]:
        records, _, _ = self.driver.execute_query(
            f"MATCH (n:`{ENTITY}`) WHERE n.`{P.scope}` = $scope "
            f"RETURN n.`{P.id}` AS key, n.`{P.embedding}` AS emb, "
            f"n.`{P.embedding_code}` AS code",
            {"scope": scope},
            database_=_database(),
        )
        return {
            r["key"]: ([float(x) for x in r["emb"]], [float(x) for x in r["code"]]) for r in records
        }


@pytest.fixture
def probe() -> Iterator[Probe]:
    p = Probe()
    p.cleanup()
    try:
        yield p
    finally:
        p.cleanup()
        p.driver.close()


@pytest.fixture
def store() -> Iterator[GraphStore]:
    s = GraphStore().connect()
    try:
        yield s
    finally:
        s.close()
        close_driver()


def _expected(row: Mapping[str, Any]) -> list[float]:
    labels = row[ARTIFACT_LABELS] or []
    return _vector(f"{row[P.name]}|{row[P.type]}|{','.join(labels)}")


def test_t98_reembed_writes_main_embedding_from_attribute_text(
    fakes: Fakes, probe: Probe, store: GraphStore
) -> None:
    """T98: every entity's main embedding becomes the vector of its attribute text."""
    probe.seed(SCOPE)
    count = entities.reembed_scope(store, SCOPE)
    assert count == 2
    stored = probe.vectors(SCOPE)
    for row in ROWS[SCOPE]:
        emb, code = stored[row[P.id]]
        assert emb == pytest.approx(_expected(row))
        assert code == OLD_CODE


def test_t98_other_scope_and_code_embedding_untouched(
    fakes: Fakes, probe: Probe, store: GraphStore
) -> None:
    """T98: only this scope's main embeddings change."""
    probe.seed(SCOPE)
    probe.seed(OTHER)
    entities.reembed_scope(store, SCOPE)
    other = probe.vectors(OTHER)
    assert other["e1"] == (OLD_VEC, OLD_CODE)
    assert all(code == OLD_CODE for _, code in probe.vectors(SCOPE).values())


def test_t98_reads_entities_and_composes_text_with_labels(
    fakes: Fakes, probe: Probe, store: GraphStore
) -> None:
    """T98: read_units reads the scope's entities; attribute_text gets artifact labels."""
    probe.seed(SCOPE)
    entities.reembed_scope(store, SCOPE)
    entity_reads = [r for r in fakes.reads if r[1] == ENTITY]
    assert entity_reads
    scope, _, fields = entity_reads[0]
    assert scope == SCOPE
    assert {P.id, P.name, P.type, P.summary, ARTIFACT_LABELS} <= set(fields)
    by_id = {entity[P.id]: labels for entity, labels in fakes.attr_calls}
    assert by_id == {"e1": ["x"], "e2": []}
    for entity, _ in fakes.attr_calls:
        source = next(r for r in ROWS[SCOPE] if r[P.id] == entity[P.id])
        assert entity[P.name] == source[P.name]
    assert sorted(fakes.embedded) == sorted(["alpha|thing|x", "beta|item|"])


def test_t98_embeds_in_batches_of_128(fakes: Fakes, probe: Probe, store: GraphStore) -> None:
    """T98: the attribute texts are embedded in batches of 128."""
    probe.seed(BIG)
    count = entities.reembed_scope(store, BIG)
    assert count == BIG_COUNT
    assert len(fakes.embedded) == BIG_COUNT
    assert fakes.text_batches or fakes.whole_batches
    if fakes.whole_batches:
        assert all(b == BATCH for b in fakes.whole_batches)
    if fakes.text_batches:
        assert fakes.text_batches == [BATCH, BIG_COUNT - BATCH]
    stored = probe.vectors(BIG)
    assert len(stored) == BIG_COUNT
    for row in ROWS[BIG]:
        emb, code = stored[row[P.id]]
        assert emb == pytest.approx(_expected(row))
        assert code == OLD_CODE


def test_t98_empty_scope_returns_zero(fakes: Fakes, probe: Probe, store: GraphStore) -> None:
    """T98: a scope with no entities re-embeds nothing."""
    probe.seed(OTHER)
    assert entities.reembed_scope(store, EMPTY) == 0
    assert fakes.embedded == []
    assert probe.vectors(OTHER)["e1"] == (OLD_VEC, OLD_CODE)
