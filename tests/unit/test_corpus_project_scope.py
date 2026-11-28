"""baseline-02-03 hidden acceptance: project_scope resolves and registers a project's scope (I49).

Runs against the sandbox's test Neo4j (NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD /
NEO4J_DATABASE from the environment). Every scope and name used here starts with PREFIX and
is removed before and after each test.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import neo4j
import pytest

from memini.infra.graph.corpus import project_scope
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b0203-"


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
            "MATCH (n) WHERE n.scope STARTS WITH $prefix OR n.name STARTS WITH $prefix "
            "DETACH DELETE n",
            {"prefix": PREFIX},
            database_=_database(),
        )

    def projects(self) -> list[dict[str, Any]]:
        return [
            r["props"]
            for r in self.rows(
                "MATCH (n:Project) WHERE n.scope STARTS WITH $prefix "
                "RETURN properties(n) AS props ORDER BY n.scope, n.name",
                prefix=PREFIX,
            )
        ]

    def projects_in(self, scope: str) -> list[dict[str, Any]]:
        return [p for p in self.projects() if p["scope"] == scope]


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


# I49: a project name alone is its scope; one Project node is registered.
def test_i49_project_alone_is_its_scope_and_is_registered(store: GraphStore, probe: Probe) -> None:
    name = PREFIX + "alpha"
    result = project_scope(store, project=name, updated_by="qa-writer")
    assert result == name
    nodes = probe.projects()
    assert len(nodes) == 1, nodes
    node = nodes[0]
    assert node["scope"] == name
    assert node["name"] == name
    assert node["updated_by"] == "qa-writer"
    assert node.get("updated_at") is not None


# I49: a given scope wins; the project is registered under that scope by name.
def test_i49_given_scope_wins_and_project_named_inside_it(store: GraphStore, probe: Probe) -> None:
    scope, name = PREFIX + "s1", PREFIX + "alpha"
    result = project_scope(store, scope=scope, project=name, updated_by="qa-writer")
    assert result == scope
    nodes = probe.projects()
    assert [(n["scope"], n["name"]) for n in nodes] == [(scope, name)]
    assert probe.projects_in(name) == []


# I49: a scope alone (no project) returns the scope and registers no Project node.
def test_i49_scope_alone_registers_no_project(store: GraphStore, probe: Probe) -> None:
    scope = PREFIX + "s2"
    assert project_scope(store, scope=scope, updated_by="qa-writer") == scope
    assert probe.projects() == []
    assert probe.rows("MATCH (n:Project) WHERE n.name = $name RETURN n", name=scope) == []


# I49: registering is idempotent; a repeat call adds no second node.
def test_i49_repeat_call_keeps_one_project_node(store: GraphStore, probe: Probe) -> None:
    name = PREFIX + "alpha"
    first = project_scope(store, project=name, updated_by="qa-writer")
    second = project_scope(store, project=name, updated_by="qa-writer")
    assert first == second == name
    assert len(probe.projects_in(name)) == 1


# I49: several projects run side by side, each in its own disjoint scope.
def test_i49_two_projects_do_not_mix(store: GraphStore, probe: Probe) -> None:
    a, b = PREFIX + "alpha", PREFIX + "beta"
    assert project_scope(store, project=a, updated_by="qa-writer") == a
    assert project_scope(store, project=b, updated_by="qa-writer") == b
    in_a = probe.projects_in(a)
    in_b = probe.projects_in(b)
    assert [n["name"] for n in in_a] == [a]
    assert [n["name"] for n in in_b] == [b]
    assert len(probe.projects()) == 2


# I49: the same project name in two scopes gives two separate trees.
def test_i49_same_name_in_two_scopes_stays_apart(store: GraphStore, probe: Probe) -> None:
    name, other = PREFIX + "alpha", PREFIX + "s3"
    assert project_scope(store, project=name, updated_by="qa-writer") == name
    assert project_scope(store, scope=other, project=name, updated_by="qa-writer") == other
    assert [(n["scope"], n["name"]) for n in probe.projects()] == [
        (name, name),
        (other, name),
    ]


# I49: the default author is "gateway".
def test_i49_default_author_is_gateway(store: GraphStore, probe: Probe) -> None:
    name = PREFIX + "alpha"
    project_scope(store, project=name)
    nodes = probe.projects_in(name)
    assert len(nodes) == 1
    assert nodes[0]["updated_by"] == "gateway"


# I49: nothing to resolve is refused before any write, even on an unconnected store.
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"scope": None, "project": None},
        {"scope": ""},
        {"project": ""},
        {"scope": "   "},
        {"project": "  \t"},
        {"scope": "", "project": ""},
    ],
)
def test_i49_nothing_to_resolve_raises_value_error(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        project_scope(GraphStore(), **kwargs)


# I49: a refused call writes nothing to the database.
def test_i49_refused_call_writes_nothing(store: GraphStore, probe: Probe) -> None:
    with pytest.raises(ValueError):
        project_scope(store, scope="", project="")
    assert probe.projects() == []
