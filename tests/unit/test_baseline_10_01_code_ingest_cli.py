"""Hidden acceptance tests of baseline-10-01: the ``code ingest`` CLI handler.

Card lines: I89 (a tool ingests an AST code graph as memory units with call and import edges)
and A76 (a CLI covers admin actions and memory CRUD).

open_store (baseline-02-02) and ingest_code_graph (baseline-10-02) are still stubs of other
tickets: they are faked here through their frozen signatures, as module attributes of memini.cli.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from memini import cli
from memini.infra.graph.store import GraphStore


class _RecordingStore(GraphStore):
    """A store that is never connected; it only counts its close calls."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = 0

    def close(self) -> None:
        self.closed += 1
        super().close()


class _Fakes:
    def __init__(self, report: dict[str, Any], resolved_scope: str) -> None:
        self.report = report
        self.resolved_scope = resolved_scope
        self.store = _RecordingStore()
        self.open_calls: list[dict[str, Any]] = []
        self.ingest_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.ingest_error: Exception | None = None

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, self.resolved_scope

    def ingest_code_graph(
        self,
        store: GraphStore,
        scope: str,
        graph_json: Path,
        *,
        joern_dir: Path | None = None,
        judge: bool = False,
    ) -> dict[str, Any]:
        self.ingest_calls.append(
            ((store, scope, graph_json), {"joern_dir": joern_dir, "judge": judge})
        )
        if self.ingest_error is not None:
            raise self.ingest_error
        return self.report


REPORT: dict[str, Any] = {
    "units": 3,
    "edges": {"calls": 2, "imports": 1},
    "scope": "resolved-scope",
}


@pytest.fixture
def graph_file(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    return path


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    fake = _Fakes(REPORT, "resolved-scope")
    monkeypatch.setattr(cli, "open_store", fake.open_store)
    monkeypatch.setattr(cli, "ingest_code_graph", fake.ingest_code_graph)
    return fake


def _args(graph: Path, **over: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "graph_json": str(graph),
        "scope": "s1",
        "project": None,
        "joern_dir": None,
        "judge": False,
    }
    values.update(over)
    return argparse.Namespace(**values)


def test_i89_ingests_the_graph_file_into_the_resolved_scope(
    fakes: _Fakes, graph_file: Path
) -> None:
    # I89: one ingest of the graph file, into the store and scope open_store resolved
    cli.code_ingest(_args(graph_file))
    assert len(fakes.ingest_calls) == 1
    (store, scope, graph_json), kwargs = fakes.ingest_calls[0]
    assert store is fakes.store
    assert scope == "resolved-scope"
    assert isinstance(graph_json, Path)
    assert graph_json == graph_file
    assert kwargs == {"joern_dir": None, "judge": False}


def test_i89_passes_joern_dir_as_path_and_judge(
    fakes: _Fakes, graph_file: Path, tmp_path: Path
) -> None:
    # I89: the optional second export and the guard judging reach the ingest
    joern = tmp_path / "joern"
    joern.mkdir()
    cli.code_ingest(_args(graph_file, joern_dir=str(joern), judge=True))
    (_, _, _), kwargs = fakes.ingest_calls[0]
    assert isinstance(kwargs["joern_dir"], Path)
    assert kwargs["joern_dir"] == joern
    assert kwargs["judge"] is True


def test_i89_done_prints_the_ingest_report_as_json(
    fakes: _Fakes, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # I89 done: the report of units with call and import edges is printed as JSON
    code = cli.code_ingest(_args(graph_file))
    out = capsys.readouterr().out
    assert json.loads(out) == REPORT
    assert code == 0


def test_a76_opens_a_guarded_store_with_scope_and_project(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the admin action opens the store guarded against the production host
    cli.code_ingest(_args(graph_file, scope=None, project="proj-a"))
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": "proj-a"}]
    cli.code_ingest(_args(graph_file, scope="s2", project=None))
    assert fakes.open_calls[1] == {"guard": True, "scope": "s2", "project": None}


def test_a76_closes_the_store_after_the_ingest(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the opened store is closed once after the ingest
    cli.code_ingest(_args(graph_file))
    assert fakes.store.closed == 1


def test_a76_closes_the_store_when_the_ingest_raises(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the store is closed and the ingest error propagates unchanged
    error = ValueError("bad graph")
    fakes.ingest_error = error
    with pytest.raises(ValueError) as caught:
        cli.code_ingest(_args(graph_file))
    assert caught.value is error
    assert fakes.store.closed == 1


def test_a76_open_store_refusal_propagates_without_ingest(
    monkeypatch: pytest.MonkeyPatch, graph_file: Path
) -> None:
    # A76: a refused store (e.g. production host) stops the action before any ingest
    fake = _Fakes(REPORT, "resolved-scope")

    def refusing_open_store(
        *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        raise RuntimeError("refused")

    monkeypatch.setattr(cli, "open_store", refusing_open_store)
    monkeypatch.setattr(cli, "ingest_code_graph", fake.ingest_code_graph)
    with pytest.raises(RuntimeError, match="refused"):
        cli.code_ingest(_args(graph_file))
    assert fake.ingest_calls == []


def test_a76_done_returns_exit_code_zero(fakes: _Fakes, graph_file: Path) -> None:
    # A76 done: the handler works (no NotImplementedError) and returns the int 0
    code = cli.code_ingest(_args(graph_file))
    assert type(code) is int
    assert code == 0
