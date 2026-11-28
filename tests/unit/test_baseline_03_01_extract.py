"""baseline-03-01 acceptance: ``memini.cli.extract`` runs extract_scope on one scope.

The handler opens the guarded store through ``memini.cli.open_store``, runs
``memini.cli.extract_scope`` with the run options, prints the report as sorted JSON on
stdout, closes the store exactly once and returns 0.

open_store (baseline-02-02) and extract_scope (baseline-03-02) belong to other tasks and
are not built yet: they are replaced at their memini.cli attribute with fakes that follow
the frozen signatures and record every call. The real database run is baseline-03-E2E.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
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
    def __init__(
        self,
        report: dict[str, Any] | None = None,
        error: Exception | None = None,
        resolved_scope: str = "resolved-scope",
    ) -> None:
        self.log: list[str] = []
        self.store = FakeStore(self.log)
        self.report = (
            report
            if report is not None
            else {"skipped": 3, "extracted": 2, "artifacts": ["b", "a"]}
        )
        self.error = error
        self.resolved_scope = resolved_scope
        self.open_calls: list[dict[str, Any]] = []
        self.extract_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[FakeStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        self.log.append("open")
        return self.store, self.resolved_scope

    def extract_scope(
        self,
        store: Any,
        scope: str,
        *,
        only: Sequence[str] = (),
        limit: int = 0,
        force: bool = False,
        stamp_only: bool = False,
        relink_only: bool = False,
    ) -> dict[str, Any]:
        self.extract_calls.append(
            (
                (store, scope),
                {
                    "only": only,
                    "limit": limit,
                    "force": force,
                    "stamp_only": stamp_only,
                    "relink_only": relink_only,
                },
            )
        )
        self.log.append("extract")
        if self.error is not None:
            raise self.error
        return self.report


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(cli, "open_store", recorder.open_store, raising=False)
    monkeypatch.setattr(cli, "extract_scope", recorder.extract_scope, raising=False)
    return recorder


def _printed(capsys: pytest.CaptureFixture[str], report: dict[str, Any]) -> None:
    out = capsys.readouterr().out
    assert out == json.dumps(report, sort_keys=True, default=str) + "\n"
    assert json.loads(out) == report


def test_stamp_only_reaches_extract_scope_and_prints_report(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.extract(argparse.Namespace(scope="s1", stamp_only=True))
    assert code == 0
    assert len(rec.extract_calls) == 1
    (store, scope), kw = rec.extract_calls[0]
    assert store is rec.store
    assert scope == "resolved-scope"
    assert kw["stamp_only"] is True
    assert kw["relink_only"] is False
    assert kw["force"] is False
    _printed(capsys, rec.report)


def test_default_run_resumes(rec: Recorder, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.extract(argparse.Namespace(scope="s1"))
    assert code == 0
    assert len(rec.extract_calls) == 1
    _, kw = rec.extract_calls[0]
    assert kw["force"] is False
    assert tuple(kw["only"]) == ()
    assert isinstance(kw["only"], tuple)
    assert kw["limit"] == 0
    assert kw["stamp_only"] is False
    assert kw["relink_only"] is False
    _printed(capsys, rec.report)
    assert rec.report["skipped"] == 3


def test_explicit_none_values_take_defaults(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(
        scope="s1",
        project=None,
        only=None,
        limit=None,
        force=False,
        stamp_only=False,
        relink_only=False,
    )
    assert cli.extract(args) == 0
    _, kw = rec.extract_calls[0]
    assert kw["only"] == ()
    assert kw["limit"] == 0
    capsys.readouterr()


def test_empty_only_list_becomes_empty_tuple(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.extract(argparse.Namespace(scope="s1", only=[])) == 0
    _, kw = rec.extract_calls[0]
    assert kw["only"] == ()
    capsys.readouterr()


def test_force_only_limit_reach_extract_scope_unchanged(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(scope="s1", force=True, only=["a1", "a2"], limit=5)
    assert cli.extract(args) == 0
    assert len(rec.extract_calls) == 1
    _, kw = rec.extract_calls[0]
    assert kw["force"] is True
    assert kw["only"] == ("a1", "a2")
    assert isinstance(kw["only"], tuple)
    assert kw["limit"] == 5
    _printed(capsys, rec.report)


def test_relink_only_reaches_extract_scope(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.extract(argparse.Namespace(scope="s1", relink_only=True))
    assert code == 0
    assert len(rec.extract_calls) == 1
    _, kw = rec.extract_calls[0]
    assert kw["relink_only"] is True
    assert kw["stamp_only"] is False
    assert kw["force"] is False
    assert kw["only"] == ()
    assert kw["limit"] == 0
    _printed(capsys, rec.report)


def test_opens_guarded_store_with_scope_and_project_and_closes_once(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.extract(argparse.Namespace(scope="s-alpha", project="p-beta"))
    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": "s-alpha", "project": "p-beta"}]
    (store, scope), _ = rec.extract_calls[0]
    assert store is rec.store
    assert scope == "resolved-scope"
    assert rec.store.closed == 1
    assert rec.log == ["open", "extract", "close"]
    _printed(capsys, rec.report)


def test_missing_scope_and_project_default_to_none(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.extract(argparse.Namespace()) == 0
    assert rec.open_calls == [{"guard": True, "scope": None, "project": None}]
    assert rec.extract_calls[0][0][1] == "resolved-scope"
    assert rec.store.closed == 1
    capsys.readouterr()


def test_report_printed_sorted_with_default_str(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = object()
    report = {"zeta": 1, "alpha": marker, "mid": [1, 2]}
    recorder = Recorder(report=report)
    monkeypatch.setattr(cli, "open_store", recorder.open_store, raising=False)
    monkeypatch.setattr(cli, "extract_scope", recorder.extract_scope, raising=False)
    assert cli.extract(argparse.Namespace(scope="s1")) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(report, sort_keys=True, default=str) + "\n"
    assert out.index('"alpha"') < out.index('"mid"') < out.index('"zeta"')


def test_extract_scope_error_propagates_and_store_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    err = RuntimeError("boom-extract")
    recorder = Recorder(error=err)
    monkeypatch.setattr(cli, "open_store", recorder.open_store, raising=False)
    monkeypatch.setattr(cli, "extract_scope", recorder.extract_scope, raising=False)
    with pytest.raises(RuntimeError) as info:
        cli.extract(argparse.Namespace(scope="s1"))
    assert info.value is err
    assert recorder.store.closed == 1
    assert recorder.log == ["open", "extract", "close"]
    assert capsys.readouterr().out == ""


def test_open_store_error_propagates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    err = LookupError("boom-open")
    calls: list[str] = []

    def failing_open(*, guard: bool, scope: str | None = None, project: str | None = None) -> Any:
        raise err

    def never_extract(*a: Any, **k: Any) -> dict[str, Any]:
        calls.append("extract")
        return {}

    monkeypatch.setattr(cli, "open_store", failing_open, raising=False)
    monkeypatch.setattr(cli, "extract_scope", never_extract, raising=False)
    with pytest.raises(LookupError) as info:
        cli.extract(argparse.Namespace(scope="s1"))
    assert info.value is err
    assert calls == []
    assert capsys.readouterr().out == ""
