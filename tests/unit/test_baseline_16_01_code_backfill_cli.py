"""Acceptance tests of baseline-16-01: the ``code backfill`` CLI handler.

Card lines: T104 (deterministic code-graph fields backfilled in place), T105 (LLM guard
verdicts backfilled onto code sinks) and A76 (a CLI covers admin actions).

open_store (baseline-02-02) and backfill_code_graph (baseline-16-02) are still stubs of other
tickets: they are faked here through their frozen signatures, as the module attributes the
handler calls (memini.cli.open_store and memini.extensions.codegraph.backfill_code_graph).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from memini import cli
from memini.extensions import codegraph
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
        self.ingest_calls: list[Any] = []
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
        return self.counts

    def ingest_code_graph(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.ingest_calls.append((args, kwargs))
        return {}


COUNTS: dict[str, int] = {
    "sinks": 4,
    "fingerprints": 7,
    "imports": 2,
    "anon": 1,
}

GUARD_COUNTS: dict[str, int] = {
    "skipped": 3,
    "guards": 5,
    "fingerprints": 7,
}


@pytest.fixture
def graph_file(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    return path


def _install(monkeypatch: pytest.MonkeyPatch, fake: _Fakes) -> _Fakes:
    monkeypatch.setattr(cli, "open_store", fake.open_store)
    monkeypatch.setattr(codegraph, "backfill_code_graph", fake.backfill_code_graph)
    monkeypatch.setattr(cli, "ingest_code_graph", fake.ingest_code_graph)
    monkeypatch.setattr(codegraph, "ingest_code_graph", fake.ingest_code_graph)
    return fake


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> _Fakes:
    return _install(monkeypatch, _Fakes(COUNTS, "resolved-scope"))


def _args(graph: Path | str, **over: Any) -> argparse.Namespace:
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
    # T104: one backfill of the file, into the store and the scope open_store resolved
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
    assert fakes.ingest_calls == []


def test_t104_done_prints_the_counts_as_one_sorted_json_line(
    fakes: _Fakes, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # T104 done: the deterministic counts are printed as one sorted-key JSON line
    code = cli.code_backfill(_args(graph_file))
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == COUNTS
    assert lines[0] == json.dumps(COUNTS, sort_keys=True)
    assert code == 0


@pytest.mark.parametrize("truthy", [True, 1, "yes"])
def test_t105_truthy_guards_reach_the_backfill_as_bool_true(
    fakes: _Fakes, graph_file: Path, truthy: Any
) -> None:
    # T105: any truthy guards value asks the backfill for the LLM guard verdicts
    cli.code_backfill(_args(graph_file, guards=truthy))
    assert len(fakes.backfill_calls) == 1
    (store, scope, graph_json), kwargs = fakes.backfill_calls[0]
    assert kwargs["guards"] is True
    assert store is fakes.store
    assert scope == "resolved-scope"
    assert graph_json == graph_file


def test_t105_done_prints_the_guard_counts_and_returns_zero(
    monkeypatch: pytest.MonkeyPatch, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # T105 done: with guards the printed JSON equals the returned counts, exit code 0
    _install(monkeypatch, _Fakes(GUARD_COUNTS, "resolved-scope"))
    code = cli.code_backfill(_args(graph_file, guards=True))
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == GUARD_COUNTS
    assert lines[0] == json.dumps(GUARD_COUNTS, sort_keys=True)
    assert code == 0


def test_a76_opens_a_guarded_store_with_scope_and_project(fakes: _Fakes, graph_file: Path) -> None:
    # A76: the admin action opens the store guarded, with the scope and project of args
    cli.code_backfill(_args(graph_file, scope="s1", project="proj-a"))
    assert fakes.open_calls == [{"guard": True, "scope": "s1", "project": "proj-a"}]


def test_a76_missing_attributes_take_their_defaults(fakes: _Fakes, graph_file: Path) -> None:
    # A76: no scope, project or guards attribute -> None, None, False
    cli.code_backfill(argparse.Namespace(graph_json=str(graph_file)))
    assert fakes.open_calls == [{"guard": True, "scope": None, "project": None}]
    assert len(fakes.backfill_calls) == 1
    _, kwargs = fakes.backfill_calls[0]
    assert kwargs["guards"] is False


def test_a76_closes_the_store_once_on_success(fakes: _Fakes, graph_file: Path) -> None:
    # A76: on success the store is closed exactly once
    cli.code_backfill(_args(graph_file))
    assert fakes.store.closed == 1


def test_a76_closes_the_store_when_the_backfill_raises(
    fakes: _Fakes, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76: the backfill error propagates unchanged and the store is still closed once
    error = ValueError("bad graph")
    fakes.backfill_error = error
    with pytest.raises(ValueError) as caught:
        cli.code_backfill(_args(graph_file))
    assert caught.value is error
    assert fakes.store.closed == 1
    assert capsys.readouterr().out == ""


def test_a76_missing_graph_file_returns_two_without_store(
    fakes: _Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76: a path that does not exist -> exit 2, one stderr line naming it, nothing else
    missing = tmp_path / "absent" / "graph.json"
    code = cli.code_backfill(_args(missing))
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    err_lines = captured.err.strip().splitlines()
    assert len(err_lines) == 1
    assert str(missing) in err_lines[0]
    assert fakes.open_calls == []
    assert fakes.backfill_calls == []


def test_a76_directory_is_not_an_existing_file(
    fakes: _Fakes, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76: a directory is not an existing file -> exit 2, no store, no backfill
    folder = tmp_path / "graphdir"
    folder.mkdir()
    code = cli.code_backfill(_args(folder))
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert str(folder) in captured.err
    assert fakes.open_calls == []
    assert fakes.backfill_calls == []


def test_a76_done_returns_exit_code_zero(fakes: _Fakes, graph_file: Path) -> None:
    # A76 done: the handler runs through the guarded store and returns the int 0
    code = cli.code_backfill(_args(graph_file))
    assert type(code) is int
    assert code == 0
    assert fakes.open_calls[0]["guard"] is True
    assert fakes.store.closed == 1
