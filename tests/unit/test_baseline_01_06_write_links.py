"""baseline-01-06 acceptance (A82, A83): ``corpus.write_links`` against the test Neo4j.

The Neo4j settings come only from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE.
Nodes are seeded and read back through a plain driver; each test uses its own scopes
(prefix ``qa-b0106-``), removed before and after. Graph names come from the schema's typed names.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import neo4j
import pytest

from memini.infra.graph import corpus
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver, get_driver

PREFIX = "qa-b0106-"
SCHEMA = load_schema()
NAMES = SCHEMA.names
P = NAMES.properties
UNIT = NAMES.labels.entity
ARTIFACT = NAMES.labels.artifact
RELATED = NAMES.relationships.related_to
CODE_LINK = NAMES.relationships.code_link


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to seed nodes and read back what write_links wrote."""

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

    def seed(self, label: str, scope: str, ids: list[str]) -> None:
        self.driver.execute_query(
            f"UNWIND $ids AS i CREATE (:`{label}` {{`{P.scope}`: $scope, `{P.id}`: i}})",
            {"ids": ids, "scope": scope},
            database_=_database(),
        )

    def node_count(self) -> int:
        return self.rows(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix RETURN count(n) AS c",
            prefix=PREFIX,
        )[0]["c"]

    def rels(self, rel: str) -> list[dict[str, Any]]:
        return self.rows(
            f"MATCH (a)-[r:`{rel}`]->(b) "
            f"WHERE a.`{P.scope}` STARTS WITH $prefix OR b.`{P.scope}` STARTS WITH $prefix "
            f"RETURN a.`{P.id}` AS source, labels(a) AS source_labels, "
            f"b.`{P.id}` AS target, labels(b) AS target_labels, properties(r) AS props "
            f"ORDER BY source, target",
            prefix=PREFIX,
        )

    def all_rel_count(self) -> int:
        return self.rows(
            f"MATCH (a)-[r]-() WHERE a.`{P.scope}` STARTS WITH $prefix RETURN count(r) AS c",
            prefix=PREFIX,
        )[0]["c"]


class Calls:
    """Records the calls made to the shared driver's execute_query."""

    def __init__(self) -> None:
        self.count = 0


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
    s = GraphStore()
    s.connect()
    try:
        yield s
    finally:
        s.close()
        close_driver()


@pytest.fixture
def calls(store: GraphStore, monkeypatch: pytest.MonkeyPatch) -> Calls:
    """Count execute_query calls on the store's shared driver (after connect)."""
    driver = get_driver()
    real = driver.execute_query
    recorded = Calls()

    def spy(*args: Any, **kwargs: Any) -> Any:
        recorded.count += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(driver, "execute_query", spy)
    return recorded


# --- A82 -------------------------------------------------------------------------------------


def test_2500_rows_written_in_at_most_3_calls(
    store: GraphStore, probe: Probe, calls: Calls
) -> None:
    scope = PREFIX + "bulk"
    ids = [f"u{i:05d}" for i in range(2501)]
    probe.seed(UNIT, scope, ids)
    rows = [{"source": ids[i], "target": ids[i + 1], "line": i} for i in range(2500)]
    calls.count = 0
    written = corpus.write_links(store, scope, CODE_LINK, rows)
    made = calls.count
    assert written == 2500
    assert 1 <= made <= 3
    found = probe.rels(CODE_LINK)
    assert len(found) == 2500
    assert {(r["source"], r["target"]) for r in found} == {
        (ids[i], ids[i + 1]) for i in range(2500)
    }
    assert {r["props"]["line"] for r in found} == set(range(2500))
    assert probe.node_count() == 2501


def test_repeated_pairs_fold_later_value_wins(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "fold"
    probe.seed(UNIT, scope, ["a", "b", "c"])
    rows = [
        {"source": "a", "target": "b", "description": "first", "type": "t1"},
        {"source": "a", "target": "c", "description": "other"},
        {"source": "a", "target": "b", "description": "second"},
    ]
    written = corpus.write_links(store, scope, RELATED, rows)
    assert written == 2
    found = probe.rels(RELATED)
    assert [(r["source"], r["target"]) for r in found] == [("a", "b"), ("a", "c")]
    assert found[0]["props"]["description"] == "second"
    assert found[1]["props"]["description"] == "other"


def test_same_rows_twice_is_idempotent_and_updates(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "twice"
    probe.seed(UNIT, scope, ["a", "b", "c"])
    first = [
        {"source": "a", "target": "b", "description": "v1"},
        {"source": "b", "target": "c", "description": "v1"},
    ]
    assert corpus.write_links(store, scope, RELATED, first) == 2
    second = [
        {"source": "a", "target": "b", "description": "v2"},
        {"source": "b", "target": "c", "description": "v2"},
    ]
    assert corpus.write_links(store, scope, RELATED, second) == 2
    found = probe.rels(RELATED)
    assert [(r["source"], r["target"]) for r in found] == [("a", "b"), ("b", "c")]
    assert [r["props"]["description"] for r in found] == ["v2", "v2"]


def test_missing_or_foreign_target_is_skipped(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "here"
    other = PREFIX + "there"
    probe.seed(UNIT, scope, ["a", "b"])
    probe.seed(UNIT, other, ["x", "a", "b"])
    before = probe.node_count()
    rows = [
        {"source": "a", "target": "b", "description": "ok"},
        {"source": "a", "target": "missing"},
        {"source": "a", "target": "x"},
        {"source": "missing", "target": "b"},
    ]
    written = corpus.write_links(store, scope, RELATED, rows)
    assert written == 1
    assert probe.node_count() == before
    found = probe.rels(RELATED)
    assert len(found) == 1
    assert (found[0]["source"], found[0]["target"]) == ("a", "b")
    scoped = probe.rows(
        f"MATCH (a)-[r:`{RELATED}`]->(b) RETURN a.`{P.scope}` AS s, b.`{P.scope}` AS t",
    )
    assert [r for r in scoped if (r["s"] or "").startswith(PREFIX)] == [{"s": scope, "t": scope}]


def test_empty_rows_returns_zero_without_database_call(store: GraphStore, calls: Calls) -> None:
    calls.count = 0
    assert corpus.write_links(store, PREFIX + "empty", RELATED, []) == 0
    assert calls.count == 0


def test_unknown_rel_raises_and_writes_nothing(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "badrel"
    probe.seed(UNIT, scope, ["a", "b"])
    bad = "QA_NOT_A_RELATIONSHIP"
    assert bad not in SCHEMA.relationships
    with pytest.raises(ValueError):
        corpus.write_links(store, scope, bad, [{"source": "a", "target": "b"}])
    assert probe.rels(bad) == []
    assert probe.all_rel_count() == 0


# --- A83 -------------------------------------------------------------------------------------


def test_unit_to_artifact_edge_with_properties(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "mixed"
    probe.seed(UNIT, scope, ["u1"])
    probe.seed(ARTIFACT, scope, ["u1", "doc1"])
    rows = [
        {
            "source": "u1",
            "target": "doc1",
            "target_label": ARTIFACT,
            "description": "mentions",
            "type": "ref",
        }
    ]
    assert corpus.write_links(store, scope, RELATED, rows) == 1
    found = probe.rels(RELATED)
    assert len(found) == 1
    edge = found[0]
    assert (edge["source"], edge["target"]) == ("u1", "doc1")
    assert edge["source_labels"] == [UNIT]
    assert edge["target_labels"] == [ARTIFACT]
    assert edge["props"]["description"] == "mentions"
    assert edge["props"]["type"] == "ref"
    assert "source_label" not in edge["props"]
    assert "target_label" not in edge["props"]
    assert probe.node_count() == 3


def test_artifact_to_artifact_edge_in_row_direction(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "arts"
    probe.seed(ARTIFACT, scope, ["d1", "d2"])
    probe.seed(UNIT, scope, ["d1", "d2"])
    rows = [
        {
            "source": "d2",
            "target": "d1",
            "source_label": ARTIFACT,
            "target_label": ARTIFACT,
        }
    ]
    assert corpus.write_links(store, scope, RELATED, rows) == 1
    found = probe.rels(RELATED)
    assert len(found) == 1
    edge = found[0]
    assert (edge["source"], edge["target"]) == ("d2", "d1")
    assert edge["source_labels"] == [ARTIFACT]
    assert edge["target_labels"] == [ARTIFACT]


def test_unknown_endpoint_label_raises_and_writes_nothing(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "badlabel"
    probe.seed(UNIT, scope, ["a", "b"])
    bad = "QaNotALabel"
    assert bad not in SCHEMA.nodes
    rows = [
        {"source": "a", "target": "b"},
        {"source": "a", "target": "b", "target_label": bad},
    ]
    with pytest.raises(ValueError):
        corpus.write_links(store, scope, RELATED, rows)
    with pytest.raises(ValueError):
        corpus.write_links(
            store, scope, RELATED, [{"source": "a", "target": "b", "source_label": bad}]
        )
    assert probe.all_rel_count() == 0
