"""Hidden acceptance tests for baseline-05-01: the ``mem delete`` CLI handler (T73, A76).

open_store and forget are still stubs owned by other tickets, so they are faked here
through their frozen signatures; the real database run is the flow's closing ticket.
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
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class Recorder:
    def __init__(self, counts: dict[str, int] | None = None, fail: bool = False) -> None:
        self.store = FakeStore()
        self.counts = counts if counts is not None else {"nodes": 1}
        self.fail = fail
        self.open_calls: list[dict[str, Any]] = []
        self.forget_calls: list[dict[str, Any]] = []

    def open_store(
        self, *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[FakeStore, str]:
        self.open_calls.append({"guard": guard, "scope": scope, "project": project})
        return self.store, f"resolved-{scope}"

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
            {
                "store": store,
                "scope": scope,
                "node_id": node_id,
                "where": None if where is None else dict(where),
                "purge_scope": purge_scope,
                "hard": hard,
                "closed_before": self.store.closed,
            }
        )
        if self.fail:
            raise RuntimeError("forget failed")
        return dict(self.counts)


def install(monkeypatch: pytest.MonkeyPatch, rec: Recorder) -> None:
    monkeypatch.setattr(runtime, "open_store", rec.open_store)
    monkeypatch.setattr(store_mod, "forget", rec.forget)
    monkeypatch.setattr(cli, "open_store", rec.open_store, raising=False)
    monkeypatch.setattr(cli, "forget", rec.forget, raising=False)


def make_args(**over: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "scope": "s1",
        "project": None,
        "id": None,
        "where": None,
        "purge_scope": False,
        "hard": False,
    }
    base.update(over)
    return argparse.Namespace(**base)


def test_t73_purge_scope_opens_guarded_store_and_forgets_scope(monkeypatch, capsys):
    rec = Recorder()
    install(monkeypatch, rec)
    code = cli.mem_delete(make_args(purge_scope=True, project="p1"))
    assert code == 0
    assert rec.open_calls == [{"guard": True, "scope": "s1", "project": "p1"}]
    assert len(rec.forget_calls) == 1
    call = rec.forget_calls[0]
    assert call["store"] is rec.store
    assert call["scope"] == "resolved-s1"
    assert call["purge_scope"] is True
    assert call["node_id"] is None
    assert call["where"] is None
    assert call["hard"] is False


def test_t73_where_filters_split_on_first_equals(monkeypatch, capsys):
    rec = Recorder()
    install(monkeypatch, rec)
    code = cli.mem_delete(make_args(where=["kind=note", "tag=a=b"]))
    assert code == 0
    call = rec.forget_calls[0]
    assert call["where"] == {"kind": "note", "tag": "a=b"}
    assert call["node_id"] is None
    assert call["purge_scope"] is False


def test_t73_delete_by_id_hard(monkeypatch, capsys):
    rec = Recorder()
    install(monkeypatch, rec)
    code = cli.mem_delete(make_args(id="n-1", hard=True))
    assert code == 0
    call = rec.forget_calls[0]
    assert call["node_id"] == "n-1"
    assert call["hard"] is True
    assert call["where"] is None
    assert call["purge_scope"] is False


def test_t73_bad_where_item_raises_before_opening_store(monkeypatch, capsys):
    rec = Recorder()
    install(monkeypatch, rec)
    with pytest.raises(ValueError):
        cli.mem_delete(make_args(where=["novalue"]))
    assert rec.open_calls == []
    assert rec.forget_calls == []


def test_a76_prints_counts_as_json_and_returns_zero(monkeypatch, capsys):
    counts = {"nodes": 3, "relationships": 2}
    rec = Recorder(counts=counts)
    install(monkeypatch, rec)
    code = cli.mem_delete(make_args(purge_scope=True))
    out = capsys.readouterr().out
    assert code == 0
    assert json.loads(out) == counts


def test_a76_store_closed_once_after_forget(monkeypatch, capsys):
    rec = Recorder()
    install(monkeypatch, rec)
    cli.mem_delete(make_args(id="n-2"))
    assert rec.forget_calls[0]["closed_before"] == 0
    assert rec.store.closed == 1


def test_a76_store_closed_when_forget_fails(monkeypatch, capsys):
    rec = Recorder(fail=True)
    install(monkeypatch, rec)
    with pytest.raises(RuntimeError, match="forget failed"):
        cli.mem_delete(make_args(purge_scope=True))
    assert rec.store.closed == 1
