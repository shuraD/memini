"""Acceptance tests of baseline-21-01: the ``code validate`` CLI handler.

Card lines: T106 (the extractor's precision pass can be validated offline from the graph JSON)
and A76 (a CLI covers admin actions and memory CRUD).

analyze_code_graph (baseline-21-02) is still a stub of another ticket: it is faked here through
its frozen signature, as an attribute of the memini.extensions.codegraph module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from memini import cli
from memini.extensions import codegraph


class _FakeAnalysis:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(
        self,
        question: str,
        *,
        store: Any = None,
        scope: str | None = None,
        graph_json: Path | None = None,
        sample: int = 8,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                (question,),
                {"store": store, "scope": scope, "graph_json": graph_json, "sample": sample},
            )
        )
        return self.result


def _forbid_store(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_store(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("code_validate must not open a store")

    monkeypatch.setattr(cli, "open_store", _no_store)
    monkeypatch.setattr(cli.runtime, "open_store", _no_store)


def _graph_file(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    return path


def test_calls_analysis_once_offline_with_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = _graph_file(tmp_path)
    fake = _FakeAnalysis({"dead_code": {"raw": 3}})
    monkeypatch.setattr(codegraph, "analyze_code_graph", fake)
    _forbid_store(monkeypatch)
    args = argparse.Namespace(graph_json=str(graph), question="which code is dead?", sample=5)

    code = cli.code_validate(args)

    assert code == 0
    assert len(fake.calls) == 1
    positional, keywords = fake.calls[0]
    assert positional == ("which code is dead?",)
    assert keywords["store"] is None
    assert keywords["scope"] is None
    assert keywords["graph_json"] == Path(str(graph))
    assert isinstance(keywords["graph_json"], Path)
    assert keywords["sample"] == 5


def test_prints_analysis_as_json_and_returns_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = _graph_file(tmp_path)
    result = {
        "dead_code": {"raw": 4, "after_exclusions": 2, "sample": ["a.f", "b.g"]},
        "cycles": [["m1", "m2"]],
        "clones": [],
    }
    fake = _FakeAnalysis(result)
    monkeypatch.setattr(codegraph, "analyze_code_graph", fake)
    _forbid_store(monkeypatch)
    args = argparse.Namespace(graph_json=str(graph), question="precision", sample=2)

    code = cli.code_validate(args)

    out = capsys.readouterr().out
    assert code == 0
    assert json.loads(out) == result


def test_non_json_values_are_written_with_str(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = _graph_file(tmp_path)
    fake = _FakeAnalysis({"graph": graph, "count": 1})
    monkeypatch.setattr(codegraph, "analyze_code_graph", fake)
    _forbid_store(monkeypatch)
    args = argparse.Namespace(graph_json=str(graph), question="precision", sample=1)

    code = cli.code_validate(args)

    out = capsys.readouterr().out
    assert code == 0
    assert json.loads(out) == {"graph": str(graph), "count": 1}


def test_missing_graph_file_returns_two_without_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "absent" / "graph.json"
    fake = _FakeAnalysis({"never": True})
    monkeypatch.setattr(codegraph, "analyze_code_graph", fake)
    _forbid_store(monkeypatch)
    args = argparse.Namespace(graph_json=str(missing), question="precision", sample=3)

    code = cli.code_validate(args)

    captured = capsys.readouterr()
    assert code == 2
    assert fake.calls == []
    assert captured.out == ""
    assert str(missing) in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_returns_int_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = _graph_file(tmp_path)
    monkeypatch.setattr(codegraph, "analyze_code_graph", _FakeAnalysis({}))
    _forbid_store(monkeypatch)

    ok = cli.code_validate(argparse.Namespace(graph_json=str(graph), question="q", sample=1))
    missing = cli.code_validate(
        argparse.Namespace(graph_json=str(tmp_path / "nope.json"), question="q", sample=1)
    )

    assert type(ok) is int and ok == 0
    assert type(missing) is int and missing == 2
