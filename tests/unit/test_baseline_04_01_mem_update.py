"""baseline-04-01 acceptance: ``memini.cli.mem_update`` supersedes a memory unit by id.

The handler opens the store through ``memini.infra.runtime.open_store``, writes the new text
through ``memini.core.archrag.memory.ingest_units`` and links new -> old through the real
``GraphStore.supersede`` on the test Neo4j (settings only from the NEO4J_* environment).

open_store and ingest_units belong to other tasks (baseline-02-02, baseline-01-01) and are not
built yet: they are faked here through their frozen signatures. The fakes hand back a REAL
connected GraphStore and write the new unit through the REAL ``GraphStore.write``, so the
supersede and everything read back go through the real database. Each test uses its own
scope (prefix ``qa-b0401-``), removed before and after.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import neo4j
import pytest

from memini import cli
from memini.core.archrag import memory
from memini.infra import runtime
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b0401-"
NAMES = load_schema().names
P = NAMES.properties
ENTITY = NAMES.labels.entity
SUPERSEDES = NAMES.relationships.supersedes


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to seed and read back the graph."""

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

    def units(self, scope: str) -> dict[str, dict[str, Any]]:
        found = self.rows(
            f"MATCH (n:`{ENTITY}`) WHERE n.`{P.scope}` = $scope RETURN properties(n) AS props",
            scope=scope,
        )
        return {r["props"][P.id]: r["props"] for r in found}

    def edges(self, scope: str) -> list[dict[str, Any]]:
        return self.rows(
            f"MATCH (a {{`{P.scope}`: $scope}})-[:`{SUPERSEDES}`]->(b {{`{P.scope}`: $scope}}) "
            "RETURN a.`" + P.id + "` AS src, b.`" + P.id + "` AS dst",
            scope=scope,
        )

    def count_all(self) -> int:
        return self.rows(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix RETURN count(n) AS c",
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
    s = GraphStore().connect()
    try:
        yield s
    finally:
        s.close()
        close_driver()


def _unit_id(text: str) -> str:
    return "u-" + hashlib.sha256(text.encode()).hexdigest()[:16]


class Fakes:
    """Records the calls of the faked open_store and ingest_units."""

    def __init__(self, store: GraphStore, resolved_scope: str) -> None:
        self.store = store
        self.resolved_scope = resolved_scope
        self.open_calls: list[dict[str, Any]] = []
        self.ingest_calls: list[dict[str, Any]] = []

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, self.resolved_scope

    def ingest_units(
        self,
        store: GraphStore,
        scope: str,
        items: Sequence[Mapping[str, Any]],
        *,
        label: str | None = None,
        updated_by: str = "api",
    ) -> list[str]:
        self.ingest_calls.append(
            {
                "store": store,
                "scope": scope,
                "items": [dict(i) for i in items],
                "label": label,
                "updated_by": updated_by,
            }
        )
        rows = []
        for item in items:
            text = str(item[P.summary])
            rows.append(
                {
                    P.id: _unit_id(text),
                    P.summary: text,
                    P.content_hash: hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        return store.write(label or ENTITY, scope, rows, updated_by=updated_by)


def _install(monkeypatch: pytest.MonkeyPatch, fakes: Fakes) -> None:
    monkeypatch.setattr(runtime, "open_store", fakes.open_store)
    monkeypatch.setattr(memory, "ingest_units", fakes.ingest_units)
    # The handler may have bound the callees by name at import time.
    monkeypatch.setattr(cli, "open_store", fakes.open_store, raising=False)
    monkeypatch.setattr(cli, "ingest_units", fakes.ingest_units, raising=False)


def _seed(store: GraphStore, scope: str, text: str) -> str:
    uid = _unit_id(text)
    written = store.write(
        ENTITY,
        scope,
        [{P.id: uid, P.summary: text, P.content_hash: hashlib.sha256(text.encode()).hexdigest()}],
        updated_by="qa-seed",
    )
    assert written == [uid]
    return uid


def _args(old_id: str, text: str, scope: str | None, project: str | None) -> argparse.Namespace:
    return argparse.Namespace(id=old_id, text=text, scope=scope, project=project)


def test_update_supersedes_old_unit_on_real_database(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    scope = PREFIX + "main"
    old = _seed(store, scope, "qa old text")
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_update(_args(old, "qa new text", scope, None))

    assert code == 0
    units = probe.units(scope)
    new_ids = [i for i, u in units.items() if u.get(P.summary) == "qa new text"]
    assert len(new_ids) == 1
    new = new_ids[0]
    assert new != old
    assert units[new][P.status] == NAMES.statuses.active
    assert old in units
    assert units[old][P.status] == NAMES.statuses.superseded
    assert units[old][P.updated_by] == "cli"
    assert units[old][P.summary] == "qa old text"
    assert probe.edges(scope) == [{"src": new, "dst": old}]


def test_update_uses_scope_returned_by_open_store(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    resolved = PREFIX + "resolved"
    decoy = PREFIX + "decoy"
    old = _seed(store, resolved, "qa scoped old")
    decoy_old = _seed(store, decoy, "qa scoped old")
    assert decoy_old == old
    fakes = Fakes(store, resolved)
    _install(monkeypatch, fakes)

    code = cli.mem_update(_args(old, "qa scoped new", None, "qa-project"))

    assert code == 0
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": "qa-project"}]
    assert len(fakes.ingest_calls) == 1
    assert fakes.ingest_calls[0]["scope"] == resolved
    assert fakes.ingest_calls[0]["store"] is store
    resolved_units = probe.units(resolved)
    assert resolved_units[old][P.status] == NAMES.statuses.superseded
    assert len(probe.edges(resolved)) == 1
    decoy_units = probe.units(decoy)
    assert set(decoy_units) == {old}
    assert decoy_units[old][P.status] == NAMES.statuses.active
    assert probe.edges(decoy) == []


def test_ingest_units_gets_one_item_with_summary_and_cli_author(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    scope = PREFIX + "ingest"
    old = _seed(store, scope, "qa ingest old")
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    assert cli.mem_update(_args(old, "qa ingest new", scope, None)) == 0

    assert len(fakes.ingest_calls) == 1
    call = fakes.ingest_calls[0]
    assert len(call["items"]) == 1
    assert call["items"][0][P.summary] == "qa ingest new"
    assert call["updated_by"] == "cli"
    assert call["label"] is None


def test_success_prints_one_stdout_line_with_both_ids(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    scope = PREFIX + "print"
    old = _seed(store, scope, "qa print old")
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_update(_args(old, "qa print new", scope, None))

    assert code == 0
    new = _unit_id("qa print new")
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert new in lines[0]
    assert old in lines[0]


def test_unknown_id_returns_1_with_stderr_line_and_no_stdout(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    scope = PREFIX + "missing"
    other = PREFIX + "missing-other"
    elsewhere = _seed(store, other, "qa lives elsewhere")
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_update(_args(elsewhere, "qa missing new", scope, None))

    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    err_lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(err_lines) == 1
    assert elsewhere in err_lines[0]
    assert probe.units(other)[elsewhere][P.status] == NAMES.statuses.active
    assert probe.edges(scope) == []
    assert probe.edges(other) == []


def test_update_deletes_nothing(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    scope = PREFIX + "keep"
    old = _seed(store, scope, "qa keep old")
    _seed(store, scope, "qa keep bystander")
    before = probe.count_all()
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    assert cli.mem_update(_args(old, "qa keep new", scope, None)) == 0

    assert probe.count_all() == before + 1
    units = probe.units(scope)
    assert units[old][P.status] == NAMES.statuses.superseded
    assert units[_unit_id("qa keep bystander")][P.status] == NAMES.statuses.active
    assert probe.edges(scope) == [{"src": _unit_id("qa keep new"), "dst": old}]
