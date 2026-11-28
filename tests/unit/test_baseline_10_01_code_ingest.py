"""baseline-10-01 acceptance: ``memini.cli.code_ingest`` ingests a code graph file.

The handler opens the guarded store through ``open_store``, hands the graph file to
``ingest_code_graph``, prints the report as JSON, closes the store and returns 0.

Both callees are stubs of other tickets (baseline-02-02 and baseline-10-02); the spec
names them as module attributes of ``memini.cli``, so they are replaced there with fakes
that keep the frozen signatures and record every call. The real database run is
baseline-10-E2E.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from memini import cli


class FakeStore:
    def __init__(self, log: list[str]) -> None:
        self.log = log
        self.closed = 0

    def close(self) -> None:
        self.closed += 1
        self.log.append("close")


class Recorder:
    def __init__(self) -> None:
        self.log: list[str] = []
        self.store = FakeStore(self.log)
        self.resolved_scope = "resolved-scope"
        self.report: dict[str, Any] = {
            "units": 7,
            "edges": {"calls": 4, "imports": 2},
            "scope": "resolved-scope",
        }
        self.open_error: Exception | None = None
        self.ingest_error: Exception | None = None
        self.open_calls: list[dict[str, Any]] = []
        self.ingest_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[FakeStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        self.log.append("open")
        if self.open_error is not None:
            raise self.open_error
        return self.store, self.resolved_scope

    def ingest_code_graph(
        self,
        store: Any,
        scope: str,
        graph_json: Path,
        *,
        joern_dir: Path | None = None,
        judge: bool = False,
    ) -> dict[str, Any]:
        self.ingest_calls.append(
            ((store, scope, graph_json), {"joern_dir": joern_dir, "judge": judge})
        )
        self.log.append("ingest")
        if self.ingest_error is not None:
            raise self.ingest_error
        return json.loads(json.dumps(self.report))


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(cli, "open_store", recorder.open_store)
    monkeypatch.setattr(cli, "ingest_code_graph", recorder.ingest_code_graph, raising=False)
    return recorder


@pytest.fixture
def graph_file(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    return path


def _args(graph_json: Path, **overrides: Any) -> argparse.Namespace:
    fields: dict[str, Any] = {
        "graph_json": str(graph_json),
        "scope": None,
        "project": None,
        "joern_dir": None,
        "judge": False,
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


def test_ingest_called_once_with_resolved_store_scope_and_path(
    rec: Recorder, graph_file: Path
) -> None:
    rec.resolved_scope = "s1-resolved"
    code = cli.code_ingest(_args(graph_file, scope="s1"))
    assert code == 0
    assert len(rec.ingest_calls) == 1
    (store, scope, graph_json), kwargs = rec.ingest_calls[0]
    assert store is rec.store
    assert scope == "s1-resolved"
    assert isinstance(graph_json, Path)
    assert graph_json == Path(str(graph_file))
    assert kwargs == {"joern_dir": None, "judge": False}


def test_joern_dir_passed_as_path_and_judge_true(
    rec: Recorder, graph_file: Path, tmp_path: Path
) -> None:
    joern = tmp_path / "joern"
    joern.mkdir()
    code = cli.code_ingest(_args(graph_file, scope="s2", joern_dir=str(joern), judge=True))
    assert code == 0
    assert len(rec.ingest_calls) == 1
    _, kwargs = rec.ingest_calls[0]
    assert isinstance(kwargs["joern_dir"], Path)
    assert kwargs["joern_dir"] == Path(str(joern))
    assert kwargs["judge"] is True


def test_stdout_is_exactly_the_report(
    rec: Recorder, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec.report = {"units": 12, "edges": {"calls": 9, "imports": 3}, "stubs": 1}
    code = cli.code_ingest(_args(graph_file, scope="s3"))
    assert code == 0
    out = capsys.readouterr().out
    assert json.loads(out) == {"units": 12, "edges": {"calls": 9, "imports": 3}, "stubs": 1}


def test_open_store_guarded_with_scope_and_project(rec: Recorder, graph_file: Path) -> None:
    code = cli.code_ingest(_args(graph_file, scope="s4", project="proj-a"))
    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": "s4", "project": "proj-a"}]


def test_open_store_with_project_only(rec: Recorder, graph_file: Path) -> None:
    rec.resolved_scope = "proj-scope"
    code = cli.code_ingest(_args(graph_file, project="proj-b"))
    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": None, "project": "proj-b"}]
    (_, scope, _), _ = rec.ingest_calls[0]
    assert scope == "proj-scope"


def test_store_closed_once_after_ingest(rec: Recorder, graph_file: Path) -> None:
    code = cli.code_ingest(_args(graph_file, scope="s5"))
    assert code == 0
    assert rec.store.closed == 1
    assert rec.log == ["open", "ingest", "close"]


def test_store_closed_when_ingest_raises(rec: Recorder, graph_file: Path) -> None:
    boom = RuntimeError("ingest failed")
    rec.ingest_error = boom
    with pytest.raises(RuntimeError) as caught:
        cli.code_ingest(_args(graph_file, scope="s6"))
    assert caught.value is boom
    assert rec.store.closed == 1
    assert rec.log == ["open", "ingest", "close"]


def test_open_store_error_propagates_and_no_ingest(
    rec: Recorder, graph_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = PermissionError("refusing the production host")
    rec.open_error = refusal
    with pytest.raises(PermissionError) as caught:
        cli.code_ingest(_args(graph_file, scope="s7"))
    assert caught.value is refusal
    assert rec.ingest_calls == []
    assert capsys.readouterr().out == ""


def test_returns_int_zero(rec: Recorder, graph_file: Path) -> None:
    code = cli.code_ingest(_args(graph_file, scope="s8", judge=True))
    assert type(code) is int
    assert code == 0
