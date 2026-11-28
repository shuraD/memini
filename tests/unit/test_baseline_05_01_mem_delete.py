"""baseline-05-01 acceptance: ``memini.cli.mem_delete`` forgets units of one scope.

The handler opens the guarded store through ``memini.infra.runtime.open_store``, forgets
through ``memini.infra.graph.store.forget`` (by id, by k=v filters or by a scope purge),
prints the counts as JSON on stdout, closes the store and returns 0.

open_store (baseline-02-02) and forget (baseline-05-02) belong to other tasks and are not
built yet: they are replaced at their module attribute with fakes that follow the frozen
signatures and record every call. The real database run is baseline-05-E2E.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import Any

import pytest

from memini import cli
from memini.infra import runtime
from memini.infra.graph import store as store_mod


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
        counts: dict[str, int] | None = None,
        error: Exception | None = None,
        resolved_scope: str = "resolved-scope",
    ) -> None:
        self.log: list[str] = []
        self.store = FakeStore(self.log)
        self.counts = counts if counts is not None else {"nodes": 1, "relationships": 0}
        self.error = error
        self.resolved_scope = resolved_scope
        self.open_calls: list[dict[str, Any]] = []
        self.forget_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[FakeStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        self.log.append("open")
        return self.store, self.resolved_scope

    def forget(
        self,
        store: Any,
        scope: str,
        *,
        node_id: str | None = None,
        where: Mapping[str, Any] | None = None,
        purge_scope: bool = False,
        hard: bool = False,
    ) -> dict[str, int]:
        self.forget_calls.append(
            (
                (store, scope),
                {
                    "node_id": node_id,
                    "where": None if where is None else dict(where),
                    "purge_scope": purge_scope,
                    "hard": hard,
                },
            )
        )
        self.log.append("forget")
        if self.error is not None:
            raise self.error
        return dict(self.counts)


def _args(**overrides: Any) -> argparse.Namespace:
    fields: dict[str, Any] = {
        "scope": None,
        "project": None,
        "id": None,
        "where": None,
        "purge_scope": False,
        "hard": False,
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(runtime, "open_store", recorder.open_store)
    monkeypatch.setattr(store_mod, "forget", recorder.forget)
    return recorder


def test_purge_scope_opens_guarded_store_and_purges_resolved_scope(
    rec: Recorder,
) -> None:
    rec.resolved_scope = "s1-resolved"
    code = cli.mem_delete(_args(scope="s1", project="proj-a", purge_scope=True, hard=False))
    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": "s1", "project": "proj-a"}]
    assert len(rec.forget_calls) == 1
    (store, scope), kwargs = rec.forget_calls[0]
    assert store is rec.store
    assert scope == "s1-resolved"
    assert kwargs == {"node_id": None, "where": None, "purge_scope": True, "hard": False}


def test_purge_scope_passes_hard_flag(rec: Recorder) -> None:
    code = cli.mem_delete(_args(scope="s1", purge_scope=True, hard=True))
    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": "s1", "project": None}]
    (_, scope), kwargs = rec.forget_calls[0]
    assert scope == rec.resolved_scope
    assert kwargs == {"node_id": None, "where": None, "purge_scope": True, "hard": True}


def test_where_filters_split_on_first_equals(rec: Recorder) -> None:
    code = cli.mem_delete(_args(scope="s2", where=["kind=note", "tag=a=b"]))
    assert code == 0
    assert len(rec.forget_calls) == 1
    (store, scope), kwargs = rec.forget_calls[0]
    assert store is rec.store
    assert scope == rec.resolved_scope
    assert kwargs["where"] == {"kind": "note", "tag": "a=b"}
    assert kwargs["node_id"] is None
    assert kwargs["purge_scope"] is False
    assert kwargs["hard"] is False


def test_where_later_duplicate_wins_and_values_stay_strings(rec: Recorder) -> None:
    code = cli.mem_delete(_args(where=["n=1", "n=2", "empty="]))
    assert code == 0
    _, kwargs = rec.forget_calls[0]
    assert kwargs["where"] == {"n": "2", "empty": ""}


def test_delete_by_id_hard(rec: Recorder) -> None:
    code = cli.mem_delete(_args(scope="s3", id="n-1", hard=True))
    assert code == 0
    assert len(rec.forget_calls) == 1
    (store, scope), kwargs = rec.forget_calls[0]
    assert store is rec.store
    assert scope == rec.resolved_scope
    assert kwargs == {"node_id": "n-1", "where": None, "purge_scope": False, "hard": True}


def test_where_item_without_equals_raises_before_open(rec: Recorder) -> None:
    with pytest.raises(ValueError):
        cli.mem_delete(_args(scope="s4", where=["novalue"]))
    assert rec.open_calls == []
    assert rec.forget_calls == []


def test_where_bad_item_after_good_one_still_raises_before_open(rec: Recorder) -> None:
    with pytest.raises(ValueError):
        cli.mem_delete(_args(where=["kind=note", "novalue"]))
    assert rec.open_calls == []
    assert rec.forget_calls == []


def test_prints_counts_as_json_and_returns_zero(
    rec: Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    rec.counts = {"nodes": 3, "relationships": 2}
    code = cli.mem_delete(_args(scope="s5", id="n-9"))
    assert code == 0
    out = capsys.readouterr().out
    assert json.loads(out) == {"nodes": 3, "relationships": 2}
    assert len(out.strip().splitlines()) == 1


def test_store_closed_once_after_forget(rec: Recorder) -> None:
    code = cli.mem_delete(_args(scope="s6", purge_scope=True))
    assert code == 0
    assert rec.store.closed == 1
    assert rec.log == ["open", "forget", "close"]


def test_store_closed_when_forget_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    boom = RuntimeError("forget failed")
    recorder = Recorder(error=boom)
    monkeypatch.setattr(runtime, "open_store", recorder.open_store)
    monkeypatch.setattr(store_mod, "forget", recorder.forget)
    with pytest.raises(RuntimeError) as caught:
        cli.mem_delete(_args(scope="s7", id="n-2"))
    assert caught.value is boom
    assert recorder.store.closed == 1
    assert recorder.log == ["open", "forget", "close"]
