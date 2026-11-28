"""Acceptance tests for baseline-03-01: the extract CLI handler (card lines I15, I21, T99, A76).

open_store (baseline-02-02) and extract_scope (baseline-03-02) are other tasks' stubs, so they
are faked here through their frozen signatures, as the names memini.cli.open_store and
memini.cli.extract_scope.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

import pytest

from memini import cli


class FakeStore:
    """Stands in for the graph store returned by open_store; counts close() calls."""

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class Recorder:
    """Fakes open_store and extract_scope and records how they were called."""

    def __init__(self, report: dict[str, Any], *, resolved: str = "scope-resolved") -> None:
        self.report = report
        self.resolved = resolved
        self.store = FakeStore()
        self.open_calls: list[dict[str, Any]] = []
        self.extract_calls: list[tuple[Any, str, dict[str, Any]]] = []
        self.raise_on_extract: Exception | None = None

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[FakeStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, self.resolved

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
                store,
                scope,
                {
                    "only": only,
                    "limit": limit,
                    "force": force,
                    "stamp_only": stamp_only,
                    "relink_only": relink_only,
                },
            )
        )
        if self.raise_on_extract is not None:
            raise self.raise_on_extract
        return self.report


def _install(monkeypatch: pytest.MonkeyPatch, rec: Recorder) -> None:
    monkeypatch.setattr(cli, "open_store", rec.open_store)
    monkeypatch.setattr(cli, "extract_scope", rec.extract_scope)


def _printed(capsys: pytest.CaptureFixture[str]) -> Any:
    out = capsys.readouterr().out
    return json.loads(out)


def _ns(**kw: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "scope": "scope-a",
        "project": None,
        "only": None,
        "limit": None,
        "force": False,
        "stamp_only": False,
        "relink_only": False,
    }
    base.update(kw)
    return argparse.Namespace(**base)


# A76: the handler serves the extract admin action from parsed arguments.
def test_a76_extract_opens_guarded_store_runs_prints_closes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"extracted": 2, "skipped": 1, "entities": 7}
    rec = Recorder(report)
    _install(monkeypatch, rec)

    code = cli.extract(_ns(scope="scope-a", project="proj-x"))

    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": "scope-a", "project": "proj-x"}]
    assert len(rec.extract_calls) == 1
    store, scope, _ = rec.extract_calls[0]
    assert store is rec.store
    assert scope == "scope-resolved"
    assert _printed(capsys) == report
    assert rec.store.closed == 1


# A76: the report is printed as sorted JSON on one line.
def test_a76_report_printed_as_sorted_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"zeta": 1, "alpha": [1, 2], "mid": {"b": 2, "a": 1}}
    rec = Recorder(report)
    _install(monkeypatch, rec)

    assert cli.extract(_ns()) == 0

    out = capsys.readouterr().out
    assert out == json.dumps(report, sort_keys=True, default=str) + "\n"


# A76: an error from extract_scope propagates and the store is still closed.
def test_a76_error_propagates_and_store_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = Recorder({})
    rec.raise_on_extract = ValueError("boom")
    _install(monkeypatch, rec)

    with pytest.raises(ValueError, match="boom"):
        cli.extract(_ns())

    assert rec.store.closed == 1
    assert capsys.readouterr().out == ""


# A76: an error from open_store propagates; extract_scope is never called.
def test_a76_open_store_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder({})

    def refuse(*, guard: bool, scope: str | None = None, project: str | None = None) -> Any:
        raise RuntimeError("refused host")

    monkeypatch.setattr(cli, "open_store", refuse)
    monkeypatch.setattr(cli, "extract_scope", rec.extract_scope)

    with pytest.raises(RuntimeError, match="refused host"):
        cli.extract(_ns())

    assert rec.extract_calls == []


# I21: the default run resumes (force=False) with no selection and no limit.
def test_i21_default_run_resumes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"extracted": 0, "skipped": 3}
    rec = Recorder(report)
    _install(monkeypatch, rec)

    assert cli.extract(_ns()) == 0

    _, _, opts = rec.extract_calls[0]
    assert opts == {
        "only": (),
        "limit": 0,
        "force": False,
        "stamp_only": False,
        "relink_only": False,
    }
    assert _printed(capsys) == report


# I21: a Namespace with only a scope takes every default.
def test_i21_missing_attributes_take_defaults(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = Recorder({"skipped": 4})
    _install(monkeypatch, rec)

    assert cli.extract(argparse.Namespace(scope="scope-b")) == 0

    assert rec.open_calls == [{"guard": True, "scope": "scope-b", "project": None}]
    _, _, opts = rec.extract_calls[0]
    assert opts == {
        "only": (),
        "limit": 0,
        "force": False,
        "stamp_only": False,
        "relink_only": False,
    }
    assert _printed(capsys) == {"skipped": 4}


# I21: --force, --only and --limit reach extract_scope unchanged.
def test_i21_force_only_limit_passed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = Recorder({"extracted": 2, "skipped": 0})
    _install(monkeypatch, rec)

    assert cli.extract(_ns(force=True, only=["a1", "a2"], limit=5)) == 0

    _, _, opts = rec.extract_calls[0]
    assert opts["force"] is True
    assert tuple(opts["only"]) == ("a1", "a2")
    assert opts["limit"] == 5
    assert opts["stamp_only"] is False
    assert opts["relink_only"] is False
    assert _printed(capsys) == {"extracted": 2, "skipped": 0}


# I15: stamp_only re-stamps document types only.
def test_i15_stamp_only_passed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"stamped": 6}
    rec = Recorder(report, resolved="scope-s")
    _install(monkeypatch, rec)

    assert cli.extract(_ns(scope="scope-s", stamp_only=True)) == 0

    assert len(rec.extract_calls) == 1
    store, scope, opts = rec.extract_calls[0]
    assert store is rec.store
    assert scope == "scope-s"
    assert opts["stamp_only"] is True
    assert opts["relink_only"] is False
    assert opts["force"] is False
    assert _printed(capsys) == report
    assert rec.store.closed == 1


# T99: relink_only asks for the relink pass only, over the whole graph (no --only/--limit
# narrowing, no re-extraction); the whole-graph pass itself is built by baseline-03-02/03-07.
def test_t99_relink_only_passed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = {"links": 11, "cross_domain": 3}
    rec = Recorder(report)
    _install(monkeypatch, rec)

    assert cli.extract(_ns(relink_only=True)) == 0

    assert len(rec.extract_calls) == 1
    _, scope, opts = rec.extract_calls[0]
    assert scope == "scope-resolved"
    assert opts["relink_only"] is True
    assert opts["stamp_only"] is False
    assert opts["force"] is False
    assert tuple(opts["only"]) == ()
    assert opts["limit"] == 0
    assert _printed(capsys) == report
    assert rec.store.closed == 1
