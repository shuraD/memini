"""Acceptance tests of baseline-09-01: the ``mem consolidate`` CLI handler.

Card lines: T94 (the operator CLI consolidates memory units), T97 (the hierarchy rebuild prints
its level counts) and A76 (a CLI covers admin actions and memory CRUD).

open_store (baseline-02-02) and consolidate (baseline-09-02) are still stubs of other tickets:
they are replaced here through their frozen signatures, on their own modules (and on memini.cli,
which also imports open_store by name). The database itself is never faked: one test runs the
handler against the real test Neo4j read from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD /
NEO4J_DATABASE.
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
from memini.infra.graph.store import GraphStore, close_driver

PREFIX = "qa-b0901-"

REPORT: dict[str, Any] = {
    "scope": "resolved-scope",
    "levels": 4,
    "communities": {"0": 7, "1": 3, "2": 2, "3": 1},
    "mode": "rebuild",
}


class _Fakes:
    def __init__(self, store: GraphStore, resolved_scope: str, report: dict[str, Any]) -> None:
        self.store = store
        self.resolved_scope = resolved_scope
        self.report = report
        self.open_calls: list[dict[str, Any]] = []
        self.consolidate_calls: list[tuple[GraphStore, str, bool]] = []
        self.on_consolidate: Any = None

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, self.resolved_scope

    def consolidate(self, store: GraphStore, scope: str, *, full: bool = False) -> dict[str, Any]:
        self.consolidate_calls.append((store, scope, full))
        if self.on_consolidate is not None:
            self.on_consolidate(store, scope)
        return self.report


def _install(monkeypatch: pytest.MonkeyPatch, fake: _Fakes) -> None:
    monkeypatch.setattr(runtime, "open_store", fake.open_store)
    monkeypatch.setattr(cli, "open_store", fake.open_store)
    monkeypatch.setattr(memory, "consolidate", fake.consolidate)


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    fake = _Fakes(GraphStore(), "resolved-scope", REPORT)
    _install(monkeypatch, fake)
    return fake


def _args(**over: Any) -> argparse.Namespace:
    values: dict[str, Any] = {"scope": "s1", "project": None, "mode": "all"}
    values.update(over)
    return argparse.Namespace(**values)


def _lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


# --- T94 ---------------------------------------------------------------------------------


def test_t94_mode_all_opens_guarded_store_and_consolidates_fully(fakes: _Fakes) -> None:
    code = cli.mem_consolidate(_args(scope="s1", project="proj-a", mode="all"))
    assert fakes.open_calls == [{"guard": True, "scope": "s1", "project": "proj-a"}]
    assert len(fakes.consolidate_calls) == 1
    store, scope, full = fakes.consolidate_calls[0]
    assert store is fakes.store
    assert scope == "resolved-scope"
    assert full is True
    assert type(code) is int
    assert code == 0


# --- T97 ---------------------------------------------------------------------------------


def test_t97_mode_all_prints_exactly_one_json_line_of_the_report(
    fakes: _Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.mem_consolidate(_args(mode="all"))
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert len(lines) == 1
    assert lines[0] == json.dumps(REPORT, sort_keys=True, default=str)
    assert code == 0


def test_t97_done_printed_json_equals_report_including_levels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"zeta": [1, 2], "levels": 3, "alpha": {"b": 1, "a": 2}}
    fake = _Fakes(GraphStore(), "other-scope", report)
    _install(monkeypatch, fake)
    code = cli.mem_consolidate(_args(mode="all", scope="other-scope"))
    out = capsys.readouterr().out
    printed = json.loads(out)
    assert printed == report
    assert printed["levels"] == 3
    assert out.strip() == json.dumps(report, sort_keys=True, default=str)
    assert fake.consolidate_calls[0][2] is True
    assert code == 0


def test_t97_report_values_not_json_native_are_printed_with_str(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = object()
    report = {"levels": 4, "ref": marker}
    fake = _Fakes(GraphStore(), "s1", report)
    _install(monkeypatch, fake)
    code = cli.mem_consolidate(_args(mode="all"))
    out = capsys.readouterr().out
    assert out.strip() == json.dumps(report, sort_keys=True, default=str)
    assert code == 0


# --- A76 ---------------------------------------------------------------------------------


def test_a76_mode_incremental_consolidates_without_full(
    fakes: _Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.mem_consolidate(_args(mode="incremental"))
    assert fakes.open_calls == [{"guard": True, "scope": "s1", "project": None}]
    assert len(fakes.consolidate_calls) == 1
    store, scope, full = fakes.consolidate_calls[0]
    assert store is fakes.store
    assert scope == "resolved-scope"
    assert full is False
    assert _lines(capsys.readouterr().out) == [json.dumps(REPORT, sort_keys=True, default=str)]
    assert code == 0


def test_a76_mode_none_means_incremental(fakes: _Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.mem_consolidate(_args(mode=None))
    assert [c[2] for c in fakes.consolidate_calls] == [False]
    assert _lines(capsys.readouterr().out) == [json.dumps(REPORT, sort_keys=True, default=str)]
    assert code == 0


def test_a76_missing_mode_attribute_means_incremental(
    fakes: _Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(scope="s1", project=None)
    code = cli.mem_consolidate(args)
    assert [c[2] for c in fakes.consolidate_calls] == [False]
    assert _lines(capsys.readouterr().out) == [json.dumps(REPORT, sort_keys=True, default=str)]
    assert code == 0


def test_a76_project_only_call_resolves_scope_through_open_store(fakes: _Fakes) -> None:
    code = cli.mem_consolidate(_args(scope=None, project="proj-b", mode="incremental"))
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": "proj-b"}]
    store, scope, full = fakes.consolidate_calls[0]
    assert store is fakes.store
    assert scope == "resolved-scope"
    assert full is False
    assert code == 0


def test_a76_unknown_mode_returns_2_without_opening_store(
    fakes: _Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.mem_consolidate(_args(mode="bogus-mode"))
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    err_lines = _lines(captured.err)
    assert len(err_lines) == 1
    assert "bogus-mode" in err_lines[0]
    assert fakes.open_calls == []
    assert fakes.consolidate_calls == []


# --- T94 done / A76 done: against the real test database ---------------------------------


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


class _Probe:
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
            "MATCH (n) WHERE n.scope STARTS WITH $prefix DETACH DELETE n",
            {"prefix": PREFIX},
            database_=_database(),
        )


@pytest.fixture
def probe() -> Iterator[_Probe]:
    p = _Probe()
    p.cleanup()
    try:
        yield p
    finally:
        p.cleanup()
        p.driver.close()


@pytest.fixture
def real_store(probe: _Probe) -> Iterator[GraphStore]:
    close_driver()
    store = GraphStore().connect()
    try:
        yield store
    finally:
        store.close()
        close_driver()


def test_t94_done_what_consolidate_wrote_is_in_the_real_database(
    monkeypatch: pytest.MonkeyPatch,
    probe: _Probe,
    real_store: GraphStore,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scope = PREFIX + "all"
    report = {"scope": scope, "levels": 1, "written": 1}
    fake = _Fakes(real_store, scope, report)

    def write_in_db(store: GraphStore, resolved: str) -> None:
        store.write(
            "Entity",
            resolved,
            [{"id": "qa-e1", "content_hash": "qa-h1", "name": "Alpha", "type": "concept"}],
            updated_by="qa-consolidate",
        )

    fake.on_consolidate = write_in_db
    _install(monkeypatch, fake)
    code = cli.mem_consolidate(_args(scope=scope, mode="all"))
    assert code == 0
    assert fake.consolidate_calls[0][0] is real_store
    assert fake.consolidate_calls[0][2] is True
    rows = probe.rows(
        "MATCH (n:Entity) WHERE n.scope = $scope RETURN n.id AS id, n.updated_by AS by",
        scope=scope,
    )
    assert rows == [{"id": "qa-e1", "by": "qa-consolidate"}]
    assert json.loads(capsys.readouterr().out) == report
