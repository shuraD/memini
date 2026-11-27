"""Hidden acceptance tests of baseline-01-02: maybe_consolidate (H6), card lines I25 and A53.

The settings reader (baseline-01-08) and consolidate (H1) are still stubs: both are faked
through their frozen signatures. maybe_consolidate itself calls neither the database nor a
library, so the store is a plain sentinel object passed through to consolidate.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from memini.core.archrag import memory
from memini.infra import runtime

WAIT_S = 10.0


class _Store:
    """A sentinel store: maybe_consolidate only passes it on."""


class _Recorder:
    """A fake consolidate recording each call; it can block until released or raise."""

    def __init__(self, *, block: bool = False, fail: bool = False) -> None:
        self.calls: list[tuple[Any, str, bool, threading.Thread]] = []
        self.started = threading.Event()
        self.finished = threading.Event()
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.block = block
        self.fail = fail
        if not block:
            self.release.set()

    def __call__(self, store: Any, scope: str, *, full: bool = False) -> dict[str, Any]:
        with self.lock:
            self.calls.append((store, scope, full, threading.current_thread()))
        self.started.set()
        try:
            self.release.wait(WAIT_S)
            if self.fail:
                raise RuntimeError("consolidation failed (test)")
            return {}
        finally:
            self.finished.set()

    def reset_events(self) -> None:
        self.started.clear()
        self.finished.clear()


def _settings(monkeypatch: pytest.MonkeyPatch, values: dict[str, Any]) -> None:
    """Fake runtime.setting: return ``values[key]`` when given, else the caller's default."""

    def fake(section: str, key: str, env: str | None, default: Any, cast: Any = str) -> Any:
        return values.get(key, default)

    monkeypatch.setattr(runtime, "setting", fake)
    monkeypatch.setattr(memory, "setting", fake, raising=False)


def _scope(request: pytest.FixtureRequest, suffix: str = "") -> str:
    return f"scope-{request.node.name}{suffix}"


def _wait_finished(rec: _Recorder) -> None:
    assert rec.finished.wait(WAIT_S), "background consolidate did not finish"


def _join_last(rec: _Recorder) -> None:
    """Wait until the thread that ran the last fake consolidate has fully ended."""
    if rec.calls:
        rec.calls[-1][3].join(WAIT_S)
        assert not rec.calls[-1][3].is_alive()


# I25: the third write of every_writes=3 triggers exactly one consolidate(store, scope).
def test_i25_triggers_when_write_count_reached(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": True, "every_writes": 3})
    rec = _Recorder()
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    assert memory.maybe_consolidate(store, scope) is False
    assert memory.maybe_consolidate(store, scope) is False
    assert rec.calls == []
    assert memory.maybe_consolidate(store, scope) is True
    _wait_finished(rec)
    assert len(rec.calls) == 1
    called_store, called_scope, full, _ = rec.calls[0]
    assert called_store is store
    assert called_scope == scope
    assert full is False


# I25: the count restarts after each trigger.
def test_i25_count_restarts_after_trigger(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": True, "every_writes": 2})
    rec = _Recorder()
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    results = []
    for _ in range(2):
        rec.reset_events()
        results.append(memory.maybe_consolidate(store, scope))
        results.append(memory.maybe_consolidate(store, scope))
        _wait_finished(rec)
        _join_last(rec)
    assert results == [False, True, False, True]
    assert len(rec.calls) == 2
    assert all(call[1] == scope for call in rec.calls)


# I25: auto=false switches auto-consolidation off.
def test_i25_auto_off_never_consolidates(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": False, "every_writes": 1})
    rec = _Recorder()
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    for _ in range(3):
        assert memory.maybe_consolidate(store, scope) is False
    _join_last(rec)
    assert rec.calls == []
    assert not rec.started.is_set()


# I25: with no "auto" value configured, auto-consolidation defaults on.
def test_i25_auto_defaults_on(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"every_writes": 1})
    rec = _Recorder()
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    assert memory.maybe_consolidate(store, scope) is True
    _wait_finished(rec)
    assert len(rec.calls) == 1


# I25: each scope has its own write count.
def test_i25_counts_are_per_scope(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": True, "every_writes": 2})
    rec = _Recorder()
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope_a = _scope(request, "-a")
    scope_b = _scope(request, "-b")

    assert memory.maybe_consolidate(store, scope_a) is False
    assert memory.maybe_consolidate(store, scope_b) is False
    assert rec.calls == []
    assert memory.maybe_consolidate(store, scope_a) is True
    _wait_finished(rec)
    _join_last(rec)
    assert [call[1] for call in rec.calls] == [scope_a]


# A53: the write-path call returns while consolidation still runs, on a daemon thread.
def test_a53_runs_in_background_daemon_thread(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _Recorder(block=True)
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    try:
        assert memory.maybe_consolidate(store, scope) is True
        assert rec.started.wait(WAIT_S), "consolidate was not started"
        assert not rec.finished.is_set()
        thread = rec.calls[0][3]
        assert thread is not threading.current_thread()
        assert thread.daemon is True
    finally:
        rec.release.set()
    _wait_finished(rec)
    assert rec.calls[0][0] is store
    assert rec.calls[0][1] == scope


# A53: one scope never runs two consolidations at once.
def test_a53_no_overlap_while_running(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _Recorder(block=True)
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    try:
        assert memory.maybe_consolidate(store, scope) is True
        assert rec.started.wait(WAIT_S), "consolidate was not started"
        assert memory.maybe_consolidate(store, scope) is False
        assert len(rec.calls) == 1
    finally:
        rec.release.set()
    _wait_finished(rec)
    rec.calls[0][3].join(WAIT_S)
    assert not rec.calls[0][3].is_alive()

    rec.reset_events()
    assert memory.maybe_consolidate(store, scope) is True
    _wait_finished(rec)
    assert len(rec.calls) == 2


# A53: a failing background consolidation never fails the write, and does not stay "running".
def test_a53_failure_does_not_reach_caller(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _Recorder(fail=True)
    monkeypatch.setattr(memory, "consolidate", rec)
    store = _Store()
    scope = _scope(request)

    assert memory.maybe_consolidate(store, scope) is True
    _wait_finished(rec)
    rec.calls[0][3].join(WAIT_S)
    assert not rec.calls[0][3].is_alive()

    rec.reset_events()
    assert memory.maybe_consolidate(store, scope) is True
    _wait_finished(rec)
    assert len(rec.calls) == 2
