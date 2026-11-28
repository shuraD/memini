"""Hidden acceptance tests of baseline-16-01: the ``code backfill`` CLI handler.

Card lines: T104 (deterministic code-graph fields backfilled in place), T105 (LLM guard
verdicts backfilled onto code sinks) and A76 (a CLI covers admin actions and memory CRUD).

open_store (baseline-02-02) and backfill_code_graph (baseline-16-02) belong to other tickets:
they are faked here through their frozen signatures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from memini import cli
from memini.extensions import codegraph
from memini.infra import runtime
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
    def __init__(self, counts: dict[str, int], resolved_scope: str) -> None:
        self.counts = counts
        self.resolved_scope = resolved_scope
        self.store = _RecordingStore()
        self.open_calls: list[dict[str, Any]] = []
        self.backfill_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.ingest_calls = 0
        self.backfill_error: Exception | None = None

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[GraphStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, self.resolved_scope

    def backfill_code_graph(
        self, store: GraphStore, scope: str, graph_json: Path, *, guards: bool = False
    ) -> dict[str, int]:
        self.backfill_calls.append(((store, scope, graph_json), {"guards": guards}))
        if self.backfill_error is not None:
            raise self.backfill_error
        return dict(self.counts)

    def ingest_code_graph(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.ingest_calls += 1
        return {}


COUNTS: dict[str, int] = {"updated": 4, "sinks": 2, "edges": 1, "skipped": 3}


@pytest.fixture
def graph_file(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    return path


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    fake = _Fakes(COUNTS, "resolved-scope")
    monkeypatch.setattr(cli, "open_store", fake.open_store)
    monkeypatch.setattr(runtime, "open_store", fake.open_store)
    monkeypatch.setattr(codegraph, "backfill_code_graph", fake.backfill_code_graph)
    monkeypatch.setattr(cli, "backfill_code_graph", fake.backfill_code_graph, raising=False)
    monkeypatch.setattr(cli, "ingest_code_graph", fake.ingest_code_graph)
    monkeypatch.setattr(codegraph, "ingest_code_graph", fake.ingest_code_graph)
    return fake


def _args(graph: Path, **over: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "graph_json": str(graph),
        "scope": "s1",
        "project": None,
        "guards": False,
    }
    values.update(over)
    return argparse.Namespace(**values)


def test_t104_backfills_the_graph_file_into_the_resolved_scope(
    fakes: _Fakes, graph_file: Path
) -> None:
    # T104: one in-place backfill of the graph file, into the store and scope open_store resolved
    cli.code_backfill(_args(graph_file))
    assert len(fakes.backfill_calls) == 1
    (store, scope, graph_json), kwargs = fakes.backfill_calls[0]
    assert store is fakes.store
    assert scope == "resolved-scope"
    assert isinstance(graph_json, Path)
    assert graph_json == graph_file
    assert kwargs == {"guards": False}
    assert kwargs["guards"] is False
    # no re-ingest through the CLI
    assert fakes.ingest_calls == 0


def test_t104_done_prints_the_counts_as_one_sorted_json_line(
    fakes: _Fakes, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # T104 done: the backfill counts are printed as one sorted-key JSON line, exit code 0
    code = cli.code_backfill(_args(graph_file))
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0]) == COUNTS
    assert lines[0] == json.dumps(COUNTS, sort_keys=True)
    assert code == 0


def test_t105_guards_flag_reaches_the_backfill_as_bool(fakes: _Fakes, graph_file: Path) -> None:
    # T105: the LLM guard verdicts are asked for with guards=True (a real bool)
    cli.code_backfill(_args(graph_file, guards=1))
    (_, _, graph_json), kwargs = fakes.backfill_calls[0]
    assert kwargs["guards"] is True
    assert graph_json == graph_file


def test_t105_done_guard_backfill_reports_counts(
    fakes: _Fakes, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # T105 done: with guards the printed JSON is the returned counts and the exit code is 0
    code = cli.code_backfill(_args(graph_file, guards=True))
    out = capsys.readouterr().out
    assert json.loads(out) == COUNTS
    assert code == 0
    assert len(fakes.backfill_calls) == 1


def test_a76_opens_a_guarded_store_with_scope_and_project(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the admin action opens the store guarded against the production host
    cli.code_backfill(_args(graph_file, scope=None, project="proj-a"))
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": "proj-a"}]
    cli.code_backfill(_args(graph_file, scope="s2", project=None))
    assert fakes.open_calls[1] == {"guard": True, "scope": "s2", "project": None}


def test_a76_missing_attributes_take_their_defaults(fakes: _Fakes, graph_file: Path) -> None:
    # A76: no scope, project or guards attribute -> None, None, False
    code = cli.code_backfill(argparse.Namespace(graph_json=str(graph_file)))
    assert code == 0
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": None}]
    assert fakes.backfill_calls[0][1]["guards"] is False


def test_a76_closes_the_store_once_after_the_backfill(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the opened store is closed exactly once
    cli.code_backfill(_args(graph_file))
    assert fakes.store.closed == 1


def test_a76_closes_the_store_when_the_backfill_raises(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the error propagates and the store is still closed
    fakes.backfill_error = RuntimeError("backfill failed")
    with pytest.raises(RuntimeError, match="backfill failed"):
        cli.code_backfill(_args(graph_file))
    assert fakes.store.closed == 1


def test_a76_missing_graph_file_returns_2_without_opening_a_store(
    fakes: _Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76: a missing graph JSON is refused before any store is opened
    missing = tmp_path / "absent.json"
    code = cli.code_backfill(_args(missing))
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert str(missing) in captured.err
    assert len([line for line in captured.err.splitlines() if line.strip()]) == 1
    assert fakes.open_calls == []
    assert fakes.backfill_calls == []


def test_a76_done_code_backfill_is_an_admin_action_reporting_json(
    fakes: _Fakes, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76 done: guarded store, one backfill, counts as JSON, store closed, exit code 0
    code = cli.code_backfill(_args(graph_file, scope="s3", project="p3", guards=True))
    out = capsys.readouterr().out
    assert code == 0
    assert fakes.open_calls == [{"guard": True, "scope": "s3", "project": "p3"}]
    assert len(fakes.backfill_calls) == 1
    assert json.loads(out) == COUNTS
    assert fakes.store.closed == 1
