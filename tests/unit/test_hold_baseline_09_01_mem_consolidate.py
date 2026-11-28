"""baseline-09-01 acceptance (T94, T97, A76): ``memini.cli.mem_consolidate`` on the test Neo4j.

The Neo4j settings come only from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE.
``open_store`` (baseline-02-02) and ``consolidate`` (baseline-09-02) belong to other tasks and
are faked through their frozen signatures: the fake ``open_store`` returns a real connected
``GraphStore`` and a resolved scope; the fake ``consolidate`` writes a community node through
the real ``GraphStore.write`` and returns a report. The database is always the real one.
Each test uses its own scopes (prefix ``qa-b0901-``), removed before and after.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from typing import Any

import neo4j
import pytest

from memini import cli
from memini.core.archrag import memory
from memini.infra import runtime
from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b0901-"
NAMES = load_schema().names
P = NAMES.properties
COMMUNITY = NAMES.labels.community


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class Probe:
    """A plain driver to read back what the command wrote."""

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

    def communities(self, scope: str) -> list[str]:
        rows = self.rows(
            f"MATCH (c:`{COMMUNITY}`) WHERE c.`{P.scope}` = $scope RETURN c.`{P.id}` AS id",
            scope=scope,
        )
        return sorted(str(r["id"]) for r in rows)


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


class Fakes:
    """Records the calls to the faked callees of other tasks."""

    def __init__(self, store: GraphStore, resolved_scope: str) -> None:
        self.store = store
        self.resolved_scope = resolved_scope
        self.open_calls: list[dict[str, Any]] = []
        self.consolidate_calls: list[dict[str, Any]] = []
        self.reports: list[dict[str, Any]] = []

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, self.resolved_scope

    def consolidate(self, store: GraphStore, scope: str, *, full: bool = False) -> dict[str, Any]:
        self.consolidate_calls.append({"store": store, "scope": scope, "full": full})
        key = "qa-comm-full" if full else "qa-comm-incr"
        store.write(COMMUNITY, scope, [{P.id: key, P.level: 0}], updated_by="qa-fake")
        report = {
            "plan": "rebuild" if full else "reuse",
            "levels": 4 if full else 0,
            "placed": 0 if full else 3,
            "metrics": {"count": 1},
        }
        self.reports.append(report)
        return report


def _install(monkeypatch: pytest.MonkeyPatch, fakes: Fakes) -> None:
    monkeypatch.setattr(runtime, "open_store", fakes.open_store)
    monkeypatch.setattr(memory, "consolidate", fakes.consolidate)
    # Also cover a direct ``from ... import`` binding in the cli module.
    monkeypatch.setattr(cli, "open_store", fakes.open_store, raising=False)
    monkeypatch.setattr(cli, "consolidate", fakes.consolidate, raising=False)


def _args(**fields: Any) -> argparse.Namespace:
    base: dict[str, Any] = {"scope": None, "project": None}
    base.update(fields)
    return argparse.Namespace(**base)


def test_t94_mode_all_consolidates_on_real_db(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # T94 / T94 done
    scope = PREFIX + "all"
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_consolidate(_args(scope=scope, mode="all"))

    assert code == 0
    assert fakes.open_calls == [{"guard": True, "scope": scope, "project": None}]
    assert len(fakes.consolidate_calls) == 1
    call = fakes.consolidate_calls[0]
    assert call["store"] is store
    assert call["scope"] == scope
    assert call["full"] is True
    assert probe.communities(scope) == ["qa-comm-full"]


def test_t97_mode_all_prints_report_with_level_counts(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # T97 / T97 done
    scope = PREFIX + "print"
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_consolidate(_args(scope=scope, mode="all"))
    captured = capsys.readouterr()

    assert code == 0
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == fakes.reports[0]
    assert lines[0] == json.dumps(fakes.reports[0], sort_keys=True, default=str)
    assert json.loads(lines[0])["levels"] == 4
    assert probe.communities(scope) == ["qa-comm-full"]


@pytest.mark.parametrize("mode", ["incremental", None])
def test_a76_incremental_mode_uses_resolved_scope(
    store: GraphStore,
    probe: Probe,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    mode: str | None,
) -> None:
    # A76
    resolved = PREFIX + "resolved"
    fakes = Fakes(store, resolved)
    _install(monkeypatch, fakes)

    code = cli.mem_consolidate(_args(project="qa-project", mode=mode))
    captured = capsys.readouterr()

    assert code == 0
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": "qa-project"}]
    assert len(fakes.consolidate_calls) == 1
    assert fakes.consolidate_calls[0]["scope"] == resolved
    assert fakes.consolidate_calls[0]["full"] is False
    lines = captured.out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == fakes.reports[0]
    assert probe.communities(resolved) == ["qa-comm-incr"]


def test_a76_missing_mode_attribute_is_incremental(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # A76
    scope = PREFIX + "nomode"
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_consolidate(_args(scope=scope))

    assert code == 0
    assert [c["full"] for c in fakes.consolidate_calls] == [False]
    assert probe.communities(scope) == ["qa-comm-incr"]


def test_a76_unknown_mode_returns_2_without_opening_store(
    store: GraphStore, probe: Probe, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # A76 done
    scope = PREFIX + "bad"
    fakes = Fakes(store, scope)
    _install(monkeypatch, fakes)

    code = cli.mem_consolidate(_args(scope=scope, mode="qa-no-such-mode"))
    captured = capsys.readouterr()

    assert code == 2
    assert captured.out == ""
    err_lines = captured.err.strip().splitlines()
    assert len(err_lines) == 1
    assert "qa-no-such-mode" in err_lines[0]
    assert fakes.open_calls == []
    assert fakes.consolidate_calls == []
    assert probe.communities(scope) == []
