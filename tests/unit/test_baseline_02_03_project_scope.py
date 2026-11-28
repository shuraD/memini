"""baseline-02-03 acceptance (I49): ``corpus.project_scope`` against the test Neo4j.

The Neo4j settings come only from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE.
Nodes are read back through a plain driver; every test uses its own names (prefix
``qa-b0203-``), removed before and after. Graph names come from the schema's typed names.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import neo4j
import neo4j.time
import pytest

from memini.infra.graph import corpus
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver, get_driver

PREFIX = "qa-b0203-"
NAMES = load_schema().names
P = NAMES.properties
PROJECT = NAMES.labels.project


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to read back what project_scope wrote."""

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
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix "
            f"OR n.`{P.name}` STARTS WITH $prefix DETACH DELETE n",
            {"prefix": PREFIX},
            database_=_database(),
        )

    def projects(self) -> list[dict[str, Any]]:
        """Every Project node touching the test prefix, as its properties."""
        return self.rows(
            f"MATCH (n:`{PROJECT}`) WHERE n.`{P.scope}` STARTS WITH $prefix "
            f"OR n.`{P.name}` STARTS WITH $prefix "
            f"RETURN properties(n) AS props ORDER BY n.`{P.scope}`, n.`{P.name}`",
            prefix=PREFIX,
        )

    def projects_in(self, scope: str) -> list[dict[str, Any]]:
        return self.rows(
            f"MATCH (n:`{PROJECT}`) WHERE n.`{P.scope}` = $scope "
            f"RETURN properties(n) AS props ORDER BY n.`{P.name}`",
            scope=scope,
        )

    def node_count(self) -> int:
        return self.rows(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix "
            f"OR n.`{P.name}` STARTS WITH $prefix RETURN count(n) AS c",
            prefix=PREFIX,
        )[0]["c"]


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


def test_project_only_returns_project_and_registers_one_node(
    store: GraphStore, probe: Probe
) -> None:
    project = PREFIX + "p-a"
    result = corpus.project_scope(store, project=project, updated_by="qa-author")
    assert result == project
    found = probe.projects()
    assert len(found) == 1
    props = found[0]["props"]
    assert props[P.scope] == project
    assert props[P.name] == project
    assert props[P.updated_by] == "qa-author"
    assert isinstance(props[P.updated_at], neo4j.time.DateTime)


def test_scope_and_project_registers_under_given_scope(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "s-1"
    project = PREFIX + "p-a"
    result = corpus.project_scope(store, scope=scope, project=project, updated_by="qa-author")
    assert result == scope
    found = probe.projects()
    assert len(found) == 1
    assert found[0]["props"][P.scope] == scope
    assert found[0]["props"][P.name] == project
    assert probe.projects_in(project) == []


def test_scope_only_writes_no_project_node(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "s-1"
    result = corpus.project_scope(store, scope=scope)
    assert result == scope
    assert probe.projects() == []
    assert probe.node_count() == 0


def test_same_call_twice_is_idempotent(store: GraphStore, probe: Probe) -> None:
    project = PREFIX + "p-a"
    first = corpus.project_scope(store, project=project, updated_by="qa-author")
    second = corpus.project_scope(store, project=project, updated_by="qa-author")
    assert first == second == project
    found = probe.projects()
    assert len(found) == 1
    assert (found[0]["props"][P.scope], found[0]["props"][P.name]) == (project, project)


def test_same_scope_and_project_twice_is_idempotent(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "s-1"
    project = PREFIX + "p-a"
    first = corpus.project_scope(store, scope=scope, project=project)
    second = corpus.project_scope(store, scope=scope, project=project)
    assert first == second == scope
    assert len(probe.projects_in(scope)) == 1


def test_two_projects_stay_in_disjoint_scopes(store: GraphStore, probe: Probe) -> None:
    pa = PREFIX + "p-a"
    pb = PREFIX + "p-b"
    assert corpus.project_scope(store, project=pa) == pa
    assert corpus.project_scope(store, project=pb) == pb
    in_a = probe.projects_in(pa)
    in_b = probe.projects_in(pb)
    assert [r["props"][P.name] for r in in_a] == [pa]
    assert [r["props"][P.name] for r in in_b] == [pb]
    assert len(probe.projects()) == 2


def test_default_updated_by_is_gateway(store: GraphStore, probe: Probe) -> None:
    project = PREFIX + "p-a"
    corpus.project_scope(store, project=project)
    found = probe.projects()
    assert len(found) == 1
    assert found[0]["props"][P.updated_by] == "gateway"


BAD_ARGS = [
    {},
    {"scope": None, "project": None},
    {"scope": ""},
    {"project": ""},
    {"scope": "   "},
    {"project": " \t\n"},
    {"scope": "", "project": "  "},
]


@pytest.mark.parametrize("kwargs", BAD_ARGS)
def test_missing_scope_and_project_raises_on_unconnected_store(kwargs: dict[str, Any]) -> None:
    store = GraphStore()
    with pytest.raises(ValueError):
        corpus.project_scope(store, **kwargs)


@pytest.mark.parametrize("kwargs", BAD_ARGS)
def test_missing_scope_and_project_writes_nothing(
    kwargs: dict[str, Any], store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch
) -> None:
    driver = get_driver()
    real = driver.execute_query
    calls: list[Any] = []

    def spy(*args: Any, **kw: Any) -> Any:
        calls.append(args)
        return real(*args, **kw)

    monkeypatch.setattr(driver, "execute_query", spy)
    with pytest.raises(ValueError):
        corpus.project_scope(store, updated_by=PREFIX + "author", **kwargs)
    monkeypatch.undo()
    assert calls == []
    assert probe.projects() == []
    leftovers = probe.rows(
        f"MATCH (n:`{PROJECT}`) WHERE n.`{P.updated_by}` = $who RETURN count(n) AS c",
        who=PREFIX + "author",
    )
    assert leftovers[0]["c"] == 0
