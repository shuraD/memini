"""baseline-01-06 hidden acceptance: corpus.write_links against the test Neo4j (A82, A83).

The Neo4j settings come only from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE.
Each test isolates itself with its own ``scope`` values (prefix ``qa-b0106-``), removed
before and after the test. Every graph name comes from the schema's typed names.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import neo4j
import pytest

from memini.infra.graph.corpus import write_links
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b0106-"
SCOPE = PREFIX + "a"
OTHER = PREFIX + "b"
NAMES = load_schema().names
P = NAMES.properties
UNIT = NAMES.labels.entity
ARTIFACT = NAMES.labels.artifact
REL = NAMES.relationships.related_to


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to create nodes and read back what write_links wrote."""

    def __init__(self) -> None:
        self.driver = neo4j.GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )

    def rows(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(query, params, database_=_database())
        return [record.data() for record in records]

    def cleanup(self) -> None:
        self.driver.execute_query(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix DETACH DELETE n",
            {"prefix": PREFIX},
            database_=_database(),
        )

    def nodes(self, label: str, scope: str, ids: list[str]) -> None:
        self.driver.execute_query(
            f"UNWIND $ids AS k CREATE (:`{label}` {{`{P.scope}`: $part, `{P.id}`: k}})",
            {"ids": ids, "part": scope},
            database_=_database(),
        )

    def edges(self, scope: str) -> list[dict[str, Any]]:
        return self.rows(
            f"MATCH (a)-[r:`{REL}`]->(b) WHERE a.`{P.scope}` = $part "
            f"RETURN a.`{P.id}` AS src, labels(a) AS src_labels, b.`{P.id}` AS dst, "
            f"labels(b) AS dst_labels, properties(r) AS props ORDER BY src, dst",
            part=scope,
        )

    def count_nodes(self) -> int:
        return int(
            self.rows(
                f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix RETURN count(n) AS c",
                prefix=PREFIX,
            )[0]["c"]
        )

    def count_edges(self) -> int:
        return int(
            self.rows(
                f"MATCH (a)-[r]->(b) WHERE a.`{P.scope}` STARTS WITH $prefix RETURN count(r) AS c",
                prefix=PREFIX,
            )[0]["c"]
        )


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
    close_driver()
    s = GraphStore().connect()
    try:
        yield s
    finally:
        s.close()
        close_driver()


def _spy_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record every Driver.execute_query call made while the patch is active."""
    calls: list[Any] = []
    original = neo4j.Driver.execute_query

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(args[0] if args else kwargs.get("query_"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(neo4j.Driver, "execute_query", spy)
    return calls


# --- A82: RELATES relations are written in batches ---------------------------------------


def test_a82_many_rows_written_in_batches(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [f"u{i:02d}" for i in range(50)]
    probe.nodes(UNIT, SCOPE, [*ids, "hub"])
    rows = [{"source": s, "target": t} for s in ids for t in ids if s != t]
    rows += [{"source": s, "target": "hub"} for s in ids]
    assert len(rows) == 2500
    with monkeypatch.context() as m:
        calls = _spy_calls(m)
        written = write_links(store, SCOPE, REL, rows)
    assert written == 2500
    assert 1 <= len(calls) <= 3, len(calls)
    assert len(probe.edges(SCOPE)) == 2500


def test_a82_duplicate_rows_fold_into_one_relation(store: GraphStore, probe: Probe) -> None:
    probe.nodes(UNIT, SCOPE, ["a", "b", "c"])
    rows = [
        {"source": "a", "target": "b", "description": "first", "kind": "extracted"},
        {"source": "a", "target": "b", "description": "second"},
        {"source": "b", "target": "c", "description": "only"},
    ]
    assert write_links(store, SCOPE, REL, rows) == 2
    edges = probe.edges(SCOPE)
    assert [(e["src"], e["dst"]) for e in edges] == [("a", "b"), ("b", "c")]
    assert edges[0]["props"]["description"] == "second"
    assert edges[0]["props"]["kind"] == "extracted"
    assert edges[1]["props"]["description"] == "only"


def test_a82_rewrite_is_idempotent_and_updates(store: GraphStore, probe: Probe) -> None:
    probe.nodes(UNIT, SCOPE, ["a", "b", "c"])
    first = [
        {"source": "a", "target": "b", "description": "v1"},
        {"source": "a", "target": "c", "description": "v1"},
    ]
    assert write_links(store, SCOPE, REL, first) == 2
    second = [
        {"source": "a", "target": "b", "description": "v2"},
        {"source": "a", "target": "c", "description": "v2"},
    ]
    assert write_links(store, SCOPE, REL, second) == 2
    edges = probe.edges(SCOPE)
    assert len(edges) == 2
    assert {e["props"]["description"] for e in edges} == {"v2"}


def test_a82_missing_endpoint_skipped_no_node_created(store: GraphStore, probe: Probe) -> None:
    probe.nodes(UNIT, SCOPE, ["a", "b"])
    probe.nodes(UNIT, OTHER, ["x"])
    before = probe.count_nodes()
    rows = [
        {"source": "a", "target": "b"},
        {"source": "a", "target": "ghost"},
        {"source": "a", "target": "x"},
    ]
    assert write_links(store, SCOPE, REL, rows) == 1
    assert [(e["src"], e["dst"]) for e in probe.edges(SCOPE)] == [("a", "b")]
    assert probe.count_nodes() == before
    assert probe.count_edges() == 1


def test_a82_empty_rows_make_no_database_call(
    store: GraphStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as m:
        calls = _spy_calls(m)
        assert write_links(store, SCOPE, REL, []) == 0
    assert calls == []


def test_a82_unknown_relationship_type_refused(store: GraphStore, probe: Probe) -> None:
    probe.nodes(UNIT, SCOPE, ["a", "b"])
    unknown = "QA_NOT_A_SCHEMA_TYPE"
    assert unknown not in load_schema().relationships
    with pytest.raises(ValueError):
        write_links(store, SCOPE, unknown, [{"source": "a", "target": "b"}])
    assert probe.count_edges() == 0


# --- A83: a single RELATES edge between unit or artifact endpoints -----------------------


def test_a83_single_edge_unit_to_artifact(store: GraphStore, probe: Probe) -> None:
    probe.nodes(UNIT, SCOPE, ["same"])
    probe.nodes(ARTIFACT, SCOPE, ["same", "doc"])
    row = {
        "source": "same",
        "target": "doc",
        "target_label": ARTIFACT,
        "description": "cites",
        "kind": "extracted",
    }
    assert write_links(store, SCOPE, REL, [row]) == 1
    edges = probe.edges(SCOPE)
    assert len(edges) == 1
    edge = edges[0]
    assert (edge["src"], edge["dst"]) == ("same", "doc")
    assert edge["src_labels"] == [UNIT]
    assert edge["dst_labels"] == [ARTIFACT]
    assert edge["props"]["description"] == "cites"
    assert edge["props"]["kind"] == "extracted"
    assert "source" not in edge["props"] and "target_label" not in edge["props"]


def test_a83_single_edge_between_artifacts_in_row_direction(
    store: GraphStore, probe: Probe
) -> None:
    probe.nodes(ARTIFACT, SCOPE, ["d1", "d2"])
    probe.nodes(UNIT, SCOPE, ["d1", "d2"])
    row = {"source": "d2", "target": "d1", "source_label": ARTIFACT, "target_label": ARTIFACT}
    assert write_links(store, SCOPE, REL, [row]) == 1
    edges = probe.edges(SCOPE)
    assert len(edges) == 1
    assert (edges[0]["src"], edges[0]["dst"]) == ("d2", "d1")
    assert edges[0]["src_labels"] == [ARTIFACT]
    assert edges[0]["dst_labels"] == [ARTIFACT]


def test_a83_unknown_endpoint_label_refused(store: GraphStore, probe: Probe) -> None:
    probe.nodes(UNIT, SCOPE, ["a", "b"])
    unknown = "QaNotASchemaLabel"
    assert unknown not in load_schema().nodes
    with pytest.raises(ValueError):
        write_links(store, SCOPE, REL, [{"source": "a", "target": "b", "target_label": unknown}])
    assert probe.count_edges() == 0
