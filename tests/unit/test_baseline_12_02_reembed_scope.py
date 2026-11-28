"""baseline-12-02 (T98) acceptance: reembed_scope re-embeds every entity of one scope.

The graph is the sandbox's real test Neo4j (settings only from NEO4J_URI / NEO4J_USER /
NEO4J_PASSWORD / NEO4J_DATABASE); the writer is the real ``write_vectors``. Only the stubs of
other tickets (``read_units``, ``attribute_text``, ``embed_texts`` / ``embed_whole``) are
replaced, both in their home module and as attributes of ``memini.core.ingest.entities``.
Each test isolates itself with scopes prefixed ``qa-b1202-``, removed before and after.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import neo4j
import pytest

import memini.core.ingest.entities as entities_mod
import memini.infra.graph.corpus as corpus_mod
import memini.infra.llm.client as client_mod
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b1202-"
DEFAULT_DIMENSION = 4
NAMES = load_schema().names
ENTITY = NAMES.labels.entity
CHUNK = NAMES.labels.chunk
P = NAMES.properties
ARTIFACT_LABELS = "artifact_labels"


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to seed the graph and read back what reembed_scope did."""

    def __init__(self) -> None:
        self.driver = neo4j.GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )

    def rows(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(query, params, database_=_database())
        return [record.data() for record in records]

    def cleanup(self) -> None:
        self.rows(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix DETACH DELETE n",
            prefix=PREFIX,
        )

    def dimension(self) -> int:
        """The dimension of the existing Entity.embedding vector index, else a small default."""
        for row in self.rows(
            "SHOW INDEXES YIELD type, labelsOrTypes, properties, options "
            "RETURN type, labelsOrTypes, properties, options"
        ):
            props = row["properties"] or []
            if (
                str(row["type"]).upper() == "VECTOR"
                and row["labelsOrTypes"] == [ENTITY]
                and props
                and props[0] == P.embedding
            ):
                config = (row["options"] or {}).get("indexConfig") or {}
                return int(config.get("vector.dimensions") or DEFAULT_DIMENSION)
        return DEFAULT_DIMENSION

    def seed(self, label: str, scope: str, nodes: Sequence[Mapping[str, Any]]) -> None:
        self.rows(
            f"UNWIND $nodes AS row CREATE (n:`{label}`) SET n = row, n.`{P.scope}` = $scope",
            nodes=[dict(n) for n in nodes],
            scope=scope,
        )

    def props(self, label: str, scope: str) -> dict[str, dict[str, Any]]:
        found = self.rows(
            f"MATCH (n:`{label}` {{`{P.scope}`: $scope}}) RETURN properties(n) AS props",
            scope=scope,
        )
        return {str(r["props"][P.id]): r["props"] for r in found}


def vector_of(text: str, dim: int) -> list[float]:
    """A deterministic non-zero vector for ``text``, exactly representable as float32."""
    return [(b + 1) / 256.0 for b in hashlib.shake_256(text.encode()).digest(dim)]


def old_vector(dim: int) -> list[float]:
    return [0.5] * dim


def fake_text(entity: Mapping[str, Any], labels: Sequence[str]) -> str:
    return f"text:{entity[P.id]}:{'|'.join(labels)}"


class Fakes:
    """Stand-ins for the not-yet-built collaborators, recording how they were called."""

    def __init__(self, rows_by_scope: Mapping[str, list[dict[str, Any]]], dim: int) -> None:
        self.rows_by_scope = rows_by_scope
        self.dim = dim
        self.read_calls: list[dict[str, Any]] = []
        self.text_calls: list[tuple[dict[str, Any], Any]] = []
        self.embed_texts_calls: list[list[str]] = []
        self.embed_whole_calls: list[tuple[list[str], dict[str, Any]]] = []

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
        self.read_calls.append(
            {"store": store, "scope": scope, "label": label, "fields": list(fields)}
        )
        return [dict(r) for r in self.rows_by_scope.get(scope, [])]

    def attribute_text(self, entity: Mapping[str, Any], labels: Sequence[str]) -> str:
        self.text_calls.append((dict(entity), labels))
        return fake_text(entity, labels)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_texts_calls.append(list(texts))
        return [vector_of(t, self.dim) for t in texts]

    def embed_whole(
        self, texts: Sequence[str], *, batch: int = 100, fail_open: bool = False
    ) -> list[list[float] | None]:
        self.embed_whole_calls.append((list(texts), {"batch": batch, "fail_open": fail_open}))
        return [vector_of(t, self.dim) for t in texts]

    def embedded_texts(self) -> list[str]:
        out = [t for call in self.embed_texts_calls for t in call]
        out += [t for texts, _ in self.embed_whole_calls for t in texts]
        return out

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(corpus_mod, "read_units", self.read_units)
        monkeypatch.setattr(entities_mod, "read_units", self.read_units, raising=False)
        monkeypatch.setattr(entities_mod, "attribute_text", self.attribute_text)
        monkeypatch.setattr(client_mod, "embed_texts", self.embed_texts)
        monkeypatch.setattr(client_mod, "embed_whole", self.embed_whole)
        monkeypatch.setattr(entities_mod, "embed_texts", self.embed_texts, raising=False)
        monkeypatch.setattr(entities_mod, "embed_whole", self.embed_whole, raising=False)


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
def store(probe: Probe) -> Iterator[GraphStore]:
    s = GraphStore().connect()
    try:
        yield s
    finally:
        s.close()
        close_driver()


def entity_node(i: int, dim: int) -> dict[str, Any]:
    return {
        P.id: f"e{i:03d}",
        P.name: f"name {i}",
        P.type: "kind",
        P.summary: f"summary {i}",
        P.labels: [f"own-{i}"],
        P.embedding: old_vector(dim),
        P.embedding_code: [0.25] * dim,
    }


def row_of(node: Mapping[str, Any], artifact_labels: list[str] | None) -> dict[str, Any]:
    row = {k: node[k] for k in (P.id, P.name, P.type, P.summary, P.labels)}
    row[ARTIFACT_LABELS] = artifact_labels
    return row


SCOPE = PREFIX + "main"
OTHER = PREFIX + "other"


@pytest.fixture
def small(probe: Probe, monkeypatch: pytest.MonkeyPatch) -> tuple[Fakes, list[dict[str, Any]]]:
    """Three entities in SCOPE (one with no artifact labels), a twin in OTHER, a Chunk in SCOPE."""
    dim = probe.dimension()
    nodes = [entity_node(i, dim) for i in range(3)]
    probe.seed(ENTITY, SCOPE, nodes)
    probe.seed(ENTITY, OTHER, [entity_node(0, dim)])
    probe.seed(CHUNK, SCOPE, [{P.id: "e000", P.content: "c", P.embedding: old_vector(dim)}])
    rows = [
        row_of(nodes[0], ["art-a", "art-b"]),
        row_of(nodes[1], None),
        row_of(nodes[2], ["art-c"]),
    ]
    fakes = Fakes({SCOPE: rows, OTHER: [row_of(entity_node(0, dim), ["art-z"])]}, dim)
    fakes.install(monkeypatch)
    return fakes, rows


def expected_labels(row: Mapping[str, Any]) -> list[str]:
    return list(row[ARTIFACT_LABELS] or [])


def test_embedding_is_vector_of_attribute_text_and_count_returned(
    probe: Probe, store: GraphStore, small: tuple[Fakes, list[dict[str, Any]]]
) -> None:
    fakes, rows = small
    count = entities_mod.reembed_scope(store, SCOPE)
    assert count == 3
    stored = probe.props(ENTITY, SCOPE)
    for row in rows:
        want = vector_of(fake_text(row, expected_labels(row)), fakes.dim)
        assert stored[row[P.id]][P.embedding] == pytest.approx(want, rel=1e-6)
    assert sorted(fakes.embedded_texts()) == sorted(fake_text(r, expected_labels(r)) for r in rows)


def test_embedding_code_and_other_scope_unchanged(
    probe: Probe, store: GraphStore, small: tuple[Fakes, list[dict[str, Any]]]
) -> None:
    fakes, _ = small
    entities_mod.reembed_scope(store, SCOPE)
    dim = fakes.dim
    for props in probe.props(ENTITY, SCOPE).values():
        assert props[P.embedding_code] == pytest.approx([0.25] * dim)
        assert props[P.embedding] != pytest.approx(old_vector(dim))
    twin = probe.props(ENTITY, OTHER)["e000"]
    assert twin[P.embedding] == pytest.approx(old_vector(dim))
    assert twin[P.embedding_code] == pytest.approx([0.25] * dim)
    chunk = probe.props(CHUNK, SCOPE)["e000"]
    assert chunk[P.embedding] == pytest.approx(old_vector(dim))


def test_nothing_but_main_embedding_changes(
    probe: Probe, store: GraphStore, small: tuple[Fakes, list[dict[str, Any]]]
) -> None:
    fakes, _ = small
    before = probe.props(ENTITY, SCOPE)
    entities_mod.reembed_scope(store, SCOPE)
    after = probe.props(ENTITY, SCOPE)
    assert set(after) == set(before)
    for key, props in before.items():
        rest_before = {k: v for k, v in props.items() if k != P.embedding}
        rest_after = {k: v for k, v in after[key].items() if k != P.embedding}
        assert rest_after == rest_before
    assert probe.props(ENTITY, OTHER) == {"e000": {**entity_node(0, fakes.dim), P.scope: OTHER}}


def test_read_units_and_attribute_text_calls(
    store: GraphStore, small: tuple[Fakes, list[dict[str, Any]]]
) -> None:
    fakes, rows = small
    entities_mod.reembed_scope(store, SCOPE)
    assert fakes.read_calls, "read_units was not called"
    for call in fakes.read_calls:
        assert call["scope"] == SCOPE
        assert call["label"] == ENTITY
        assert {P.id, P.name, P.type, P.summary, ARTIFACT_LABELS} <= set(call["fields"])
    assert len(fakes.text_calls) == len(rows)
    by_id = {entity[P.id]: (entity, labels) for entity, labels in fakes.text_calls}
    assert set(by_id) == {r[P.id] for r in rows}
    for row in rows:
        entity, labels = by_id[row[P.id]]
        assert isinstance(labels, list)
        assert labels == expected_labels(row)
        assert row[P.labels][0] not in labels
        assert entity[P.id] == row[P.id]
        assert entity[P.name] == row[P.name]
        assert entity[P.summary] == row[P.summary]
    assert by_id["e001"][1] == []


def test_130_entities_embedded_in_batches_of_128(
    probe: Probe, store: GraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    dim = probe.dimension()
    nodes = [entity_node(i, dim) for i in range(130)]
    probe.seed(ENTITY, SCOPE, nodes)
    rows = [row_of(n, [f"art-{i % 3}"]) for i, n in enumerate(nodes)]
    fakes = Fakes({SCOPE: rows}, dim)
    fakes.install(monkeypatch)

    count = entities_mod.reembed_scope(store, SCOPE)

    assert count == 130
    if fakes.embed_whole_calls:
        assert not fakes.embed_texts_calls
        assert all(kw["batch"] == 128 for _, kw in fakes.embed_whole_calls)
    else:
        assert [len(c) for c in fakes.embed_texts_calls] == [128, 2]
    assert len(fakes.embedded_texts()) == 130
    stored = probe.props(ENTITY, SCOPE)
    assert len(stored) == 130
    for row in rows:
        want = vector_of(fake_text(row, expected_labels(row)), dim)
        assert stored[row[P.id]][P.embedding] == pytest.approx(want, rel=1e-6)


def test_empty_scope_returns_zero_and_embeds_nothing(
    probe: Probe, store: GraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    fakes = Fakes({}, probe.dimension())
    fakes.install(monkeypatch)
    assert entities_mod.reembed_scope(store, PREFIX + "empty") == 0
    assert fakes.embedded_texts() == []
    assert fakes.text_calls == []
