"""baseline-04-01 acceptance: the ``mem update`` CLI handler (card lines T94, A76).

Runs against the sandbox's test Neo4j (NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD /
NEO4J_DATABASE). The callees of other tickets that are still stubs (``open_store`` and
``ingest_units``) are faked through their frozen signatures; the fakes use a real
``GraphStore`` on the test database, so every result is read back from it.
Each test uses its own scope (prefix ``qa-b0401-``), removed before and after.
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
ACTIVE = NAMES.statuses.active
SUPERSEDED = NAMES.statuses.superseded


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to set up and read back the database."""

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
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix DETACH DELETE n", prefix=PREFIX
        )

    def unit(self, scope: str, text: str) -> str:
        unit_id = _hash(text)
        self.rows(
            f"CREATE (:`{ENTITY}` {{`{P.scope}`: $scope, `{P.id}`: $id, `{P.summary}`: $text, "
            f"`{P.content_hash}`: $id, `{P.status}`: $status, `{P.updated_by}`: 'qa-setup'}})",
            scope=scope,
            id=unit_id,
            text=text,
            status=ACTIVE,
        )
        return unit_id

    def units(self, scope: str) -> dict[str, dict[str, Any]]:
        return {
            r["props"][P.id]: r["props"]
            for r in self.rows(
                f"MATCH (n:`{ENTITY}`) WHERE n.`{P.scope}` = $scope RETURN properties(n) AS props",
                scope=scope,
            )
        }

    def supersedes(self, scope: str) -> list[tuple[str, str]]:
        return [
            (r["new"], r["old"])
            for r in self.rows(
                f"MATCH (a {{`{P.scope}`: $scope}})-[:`{SUPERSEDES}`]->(b {{`{P.scope}`: $scope}}) "
                f"RETURN a.`{P.id}` AS new, b.`{P.id}` AS old",
                scope=scope,
            )
        ]

    def close(self) -> None:
        self.driver.close()


class Calls:
    """Records the calls of the faked callees."""

    def __init__(self) -> None:
        self.open_store: list[dict[str, Any]] = []
        self.ingest: list[dict[str, Any]] = []
        self.stores: list[GraphStore] = []


@pytest.fixture
def probe() -> Iterator[Probe]:
    probe = Probe()
    probe.cleanup()
    yield probe
    probe.cleanup()
    probe.close()


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[Calls]:
    """Fake open_store and ingest_units (stubs of other tickets) on the real test database."""
    record = Calls()
    resolved: dict[str, str] = {"scope": PREFIX + "resolved"}

    def fake_open_store(
        *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        record.open_store.append({"guard": guard, "scope": scope, "project": project})
        store = GraphStore().connect()
        record.stores.append(store)
        return store, scope if scope is not None else resolved["scope"]

    def fake_ingest_units(
        store: GraphStore,
        scope: str,
        items: Sequence[Mapping[str, Any]],
        *,
        label: str | None = None,
        updated_by: str = "api",
    ) -> list[str]:
        record.ingest.append(
            {"scope": scope, "items": [dict(i) for i in items], "label": label, "by": updated_by}
        )
        rows = [
            {
                P.id: _hash(str(i[P.summary])),
                P.summary: i[P.summary],
                P.content_hash: _hash(str(i[P.summary])),
            }
            for i in items
        ]
        return store.write(label or ENTITY, scope, rows, updated_by=updated_by)

    monkeypatch.setattr(runtime, "open_store", fake_open_store)
    monkeypatch.setattr(cli, "open_store", fake_open_store, raising=False)
    monkeypatch.setattr(memory, "ingest_units", fake_ingest_units)
    monkeypatch.setattr(cli, "ingest_units", fake_ingest_units, raising=False)
    close_driver()
    yield record
    close_driver()


def _args(unit_id: str, text: str, scope: str | None, project: str | None = None) -> Any:
    return argparse.Namespace(id=unit_id, text=text, scope=scope, project=project)


def test_t94_update_supersedes_old_unit_in_real_database(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """T94: the new unit is stored active, the old one kept as superseded and linked."""
    scope = PREFIX + "t94"
    old_id = probe.unit(scope, "the old fact")
    probe.unit(scope, "an unrelated fact")

    code = cli.mem_update(_args(old_id, "the new fact", scope))

    assert code == 0
    new_id = _hash("the new fact")
    units = probe.units(scope)
    assert set(units) == {old_id, new_id, _hash("an unrelated fact")}
    assert units[new_id][P.summary] == "the new fact"
    assert units[new_id][P.status] == ACTIVE
    assert units[old_id][P.summary] == "the old fact"
    assert units[old_id][P.status] == SUPERSEDED
    assert units[old_id][P.updated_by] == "cli"
    assert units[_hash("an unrelated fact")][P.status] == ACTIVE
    assert probe.supersedes(scope) == [(new_id, old_id)]


def test_t94_open_store_guarded_and_resolved_scope_used(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """T94: open_store is guarded, gets scope and project; the resolved scope is used."""
    scope = PREFIX + "resolved"
    old_id = probe.unit(scope, "first wording")

    code = cli.mem_update(_args(old_id, "second wording", None, "qa-project"))

    assert code == 0
    assert calls.open_store == [{"guard": True, "scope": None, "project": "qa-project"}]
    assert [c["scope"] for c in calls.ingest] == [scope]
    units = probe.units(scope)
    assert units[old_id][P.status] == SUPERSEDED
    assert probe.supersedes(scope) == [(_hash("second wording"), old_id)]


def test_t94_ingest_units_gets_one_item_with_the_new_text(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """T94: ingest_units receives exactly one item holding the text, written by "cli"."""
    scope = PREFIX + "item"
    old_id = probe.unit(scope, "before")

    assert cli.mem_update(_args(old_id, "after", scope)) == 0

    assert len(calls.ingest) == 1
    call = calls.ingest[0]
    assert len(call["items"]) == 1
    assert call["items"][0][P.summary] == "after"
    assert call["by"] == "cli"
    assert call["label"] in (None, ENTITY)
    assert probe.units(scope)[_hash("after")][P.updated_by] == "cli"


def test_t94_done_nothing_deleted_after_update(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """T94 done: after mem update every earlier unit is still stored; the old one superseded."""
    scope = PREFIX + "done"
    first = probe.unit(scope, "version one")

    assert cli.mem_update(_args(first, "version two", scope)) == 0
    second = _hash("version two")
    assert cli.mem_update(_args(second, "version three", scope)) == 0
    third = _hash("version three")

    units = probe.units(scope)
    assert set(units) == {first, second, third}
    assert units[first][P.status] == SUPERSEDED
    assert units[second][P.status] == SUPERSEDED
    assert units[third][P.status] == ACTIVE
    assert sorted(probe.supersedes(scope)) == sorted([(second, first), (third, second)])


def test_a76_success_returns_zero_and_prints_both_ids(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """A76: a successful update returns 0 and prints one line holding both ids."""
    scope = PREFIX + "a76ok"
    old_id = probe.unit(scope, "old line")

    code = cli.mem_update(_args(old_id, "new line", scope))

    out = capsys.readouterr().out
    assert code == 0
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert _hash("new line") in lines[0]
    assert old_id in lines[0]


def test_a76_unknown_old_id_returns_one_with_error_on_stderr(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """A76: an id naming no unit of the scope returns 1 and reports it on stderr."""
    scope = PREFIX + "a76missing"
    probe.unit(scope, "some fact")
    missing = "qa-no-such-unit"

    code = cli.mem_update(_args(missing, "replacement", scope))

    captured = capsys.readouterr()
    assert code == 1
    assert missing in captured.err
    assert captured.out.strip() == ""
    assert probe.supersedes(scope) == []
    assert probe.units(scope)[_hash("some fact")][P.status] == ACTIVE


def test_a76_done_handler_reports_by_exit_code(
    probe: Probe, calls: Calls, capsys: pytest.CaptureFixture[str]
) -> None:
    """A76 done: the handler supersedes by id and reports success and failure by exit code."""
    scope = PREFIX + "a76done"
    old_id = probe.unit(scope, "kept text")

    assert cli.mem_update(_args("qa-absent", "other text", scope)) == 1
    assert cli.mem_update(_args(old_id, "fresh text", scope)) == 0
    assert probe.units(scope)[old_id][P.status] == SUPERSEDED
    assert (_hash("fresh text"), old_id) in probe.supersedes(scope)
