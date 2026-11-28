"""Hidden acceptance tests for baseline-21-01: the code validate CLI handler (T106, A76)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from memini import cli
from memini.extensions import codegraph


def _install_fake(monkeypatch: pytest.MonkeyPatch, result: dict[str, Any]) -> list[tuple]:
    calls: list[tuple] = []

    def fake_analyze(question: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((question, kwargs))
        return result

    monkeypatch.setattr(codegraph, "analyze_code_graph", fake_analyze)
    monkeypatch.setattr(cli, "analyze_code_graph", fake_analyze, raising=False)
    return calls


def _graph_file(tmp_path: Path) -> Path:
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    return path


def test_t106_code_validate_analyzes_graph_json_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # T106: the precision pass is validated offline from the graph JSON (store=None).
    result = {"precision": 0.75, "sampled": 4, "items": ["a", "b"]}
    calls = _install_fake(monkeypatch, result)
    graph = _graph_file(tmp_path)
    args = argparse.Namespace(graph_json=str(graph), question="check precision", sample=4)

    code = cli.code_validate(args)

    assert code == 0
    assert len(calls) == 1
    question, kwargs = calls[0]
    assert question == "check precision"
    assert kwargs.get("store") is None
    assert kwargs.get("scope") is None
    assert kwargs["graph_json"] == graph
    assert kwargs["sample"] == 4


def test_t106_done_code_validate_prints_analysis_as_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # T106 done: the analysis is printed as JSON and the exit code is 0.
    result = {"precision": 1.0, "sampled": 2, "details": {"ok": True}}
    _install_fake(monkeypatch, result)
    graph = _graph_file(tmp_path)
    args = argparse.Namespace(graph_json=str(graph), question="q", sample=2)

    code = cli.code_validate(args)

    out = capsys.readouterr().out
    assert code == 0
    assert json.loads(out) == result


def test_a76_code_validate_missing_file_returns_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76: the CLI handler refuses a missing input file with exit code 2.
    calls = _install_fake(monkeypatch, {"precision": 0.0})
    missing = tmp_path / "absent.json"
    args = argparse.Namespace(graph_json=str(missing), question="q", sample=8)

    code = cli.code_validate(args)

    captured = capsys.readouterr()
    assert code == 2
    assert calls == []
    assert captured.out == ""
    assert str(missing) in captured.err


def test_a76_done_code_validate_is_a_cli_handler_returning_int(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A76 done: a working CLI handler taking a Namespace and returning an int exit code.
    _install_fake(monkeypatch, {"precision": 0.5})
    graph = _graph_file(tmp_path)
    ok = cli.code_validate(argparse.Namespace(graph_json=str(graph), question="q", sample=1))
    bad = cli.code_validate(
        argparse.Namespace(graph_json=str(tmp_path / "none.json"), question="q", sample=1)
    )
    assert isinstance(ok, int) and ok == 0
    assert isinstance(bad, int) and bad == 2
