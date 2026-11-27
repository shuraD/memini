"""Acceptance tests for baseline-01-02: maybe_consolidate (card lines I25, A53).

maybe_consolidate counts the writes of a scope and, when the configured write
count is reached and auto-consolidation is on, starts consolidate(store, scope)
on a background daemon thread and returns True at once; otherwise False.

consolidate (another task) and memini.infra.runtime.setting are faked here, as
the specification allows. maybe_consolidate only passes the store through, so a
sentinel object stands in for it; the test checks it is the very same object.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pytest

from memini.core.archrag import memory
from memini.infra import runtime

WAIT = 5.0


class _Store:
    """Sentinel passed through to consolidate unchanged."""


def _install_settings(monkeypatch: pytest.MonkeyPatch, values: dict[str, Any]) -> list[tuple]:
    calls: list[tuple] = []

    def fake_setting(section, key, env, default, cast=str):
        calls.append((section, key))
        if section == "consolidate" and key in values:
            return values[key]
        return default

    monkeypatch.setattr(runtime, "setting", fake_setting)
    monkeypatch.setattr(memory, "setting", fake_setting, raising=False)
    return calls


class _Recorder:
    """Fake consolidate recording each call; optionally blocks or raises."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, str, dict]] = []
        self.threads: list[threading.Thread] = []
        self.lock = threading.Lock()
        self.called = threading.Semaphore(0)
        self.release: threading.Event | None = None
        self.finished = threading.Semaphore(0)
        self.raise_on: set[int] = set()

    def __call__(self, store, scope, **kwargs):
        with self.lock:
            self.calls.append((store, scope, kwargs))
            self.threads.append(threading.current_thread())
            index = len(self.calls)
        self.called.release()
        try:
            if self.release is not None:
                self.release.wait(WAIT)
            if index in self.raise_on:
                raise RuntimeError("test consolidate failure")
            return {}
        finally:
            self.finished.release()

    def wait_calls(self, n: int) -> None:
        for _ in range(n):
            assert self.called.acquire(timeout=WAIT), "consolidate was not called in time"

    def wait_finished(self, n: int) -> None:
        for _ in range(n):
            assert self.finished.acquire(timeout=WAIT), "consolidate did not finish in time"


def _install_consolidate(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr(memory, "consolidate", rec)
    return rec


def _settle(rec: _Recorder, finished: int) -> None:
    rec.wait_finished(finished)
    # give any wrongly started extra thread a moment to show up
    time.sleep(0.05)


def test_i25_third_write_triggers_once_with_same_store_and_scope(monkeypatch):
    calls = _install_settings(monkeypatch, {"auto": True, "every_writes": 3})
    rec = _install_consolidate(monkeypatch)
    store = _Store()
    scope = "bl0102-i25-three"

    assert memory.maybe_consolidate(store, scope) is False
    assert memory.maybe_consolidate(store, scope) is False
    time.sleep(0.05)
    assert rec.calls == []

    assert memory.maybe_consolidate(store, scope) is True
    rec.wait_calls(1)
    _settle(rec, 1)
    assert len(rec.calls) == 1
    got_store, got_scope, kwargs = rec.calls[0]
    assert got_store is store
    assert got_scope == scope
    assert kwargs.get("full", False) is False
    assert ("consolidate", "auto") in calls
    assert ("consolidate", "every_writes") in calls


def test_i25_count_restarts_after_each_trigger(monkeypatch):
    _install_settings(monkeypatch, {"auto": True, "every_writes": 2})
    rec = _install_consolidate(monkeypatch)
    store = _Store()
    scope = "bl0102-i25-restart"

    first = memory.maybe_consolidate(store, scope)
    second = memory.maybe_consolidate(store, scope)
    rec.wait_calls(1)
    rec.threads[0].join(WAIT)
    third = memory.maybe_consolidate(store, scope)
    fourth = memory.maybe_consolidate(store, scope)
    _settle(rec, 1)

    assert [first, second, third, fourth] == [False, True, False, True]
    assert len(rec.calls) == 2
    assert all(c[0] is store and c[1] == scope for c in rec.calls)


def test_i25_auto_false_switches_off(monkeypatch):
    _install_settings(monkeypatch, {"auto": False, "every_writes": 1})
    rec = _install_consolidate(monkeypatch)
    store = _Store()
    scope = "bl0102-i25-off"

    results = [memory.maybe_consolidate(store, scope) for _ in range(3)]
    time.sleep(0.1)

    assert results == [False, False, False]
    assert rec.calls == []


def test_i25_auto_false_counts_nothing(monkeypatch):
    _install_settings(monkeypatch, {"auto": False, "every_writes": 2})
    rec = _install_consolidate(monkeypatch)
    store = _Store()
    scope = "bl0102-i25-off-count"

    assert memory.maybe_consolidate(store, scope) is False
    _install_settings(monkeypatch, {"auto": True, "every_writes": 2})
    # the write made while auto was off was not counted
    assert memory.maybe_consolidate(store, scope) is False
    time.sleep(0.05)
    assert rec.calls == []
    assert memory.maybe_consolidate(store, scope) is True
    rec.wait_calls(1)
    _settle(rec, 1)
    assert len(rec.calls) == 1


def test_i25_auto_defaults_on(monkeypatch):
    _install_settings(monkeypatch, {"every_writes": 1})
    rec = _install_consolidate(monkeypatch)
    store = _Store()
    scope = "bl0102-i25-default-on"

    assert memory.maybe_consolidate(store, scope) is True
    rec.wait_calls(1)
    _settle(rec, 1)
    assert len(rec.calls) == 1
    assert rec.calls[0][0] is store
    assert rec.calls[0][1] == scope


def test_i25_scopes_never_share_a_count(monkeypatch):
    _install_settings(monkeypatch, {"auto": True, "every_writes": 2})
    rec = _install_consolidate(monkeypatch)
    store = _Store()
    scope_a = "bl0102-i25-scope-a"
    scope_b = "bl0102-i25-scope-b"

    assert memory.maybe_consolidate(store, scope_a) is False
    assert memory.maybe_consolidate(store, scope_b) is False
    time.sleep(0.05)
    assert rec.calls == []

    assert memory.maybe_consolidate(store, scope_a) is True
    rec.wait_calls(1)
    _settle(rec, 1)
    assert [c[1] for c in rec.calls] == [scope_a]


def test_a53_returns_true_while_consolidate_runs_on_daemon_thread(monkeypatch):
    _install_settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _install_consolidate(monkeypatch)
    rec.release = threading.Event()
    store = _Store()
    scope = "bl0102-a53-background"

    try:
        assert memory.maybe_consolidate(store, scope) is True
        rec.wait_calls(1)
        # consolidate is still blocked: the call above returned without waiting
        assert rec.finished.acquire(timeout=0) is False
        worker = rec.threads[0]
        assert worker is not threading.current_thread()
        assert worker.daemon is True
        assert worker.is_alive()
    finally:
        rec.release.set()
    rec.wait_finished(1)


def test_a53_no_overlap_while_running_then_next_call_triggers(monkeypatch):
    _install_settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _install_consolidate(monkeypatch)
    rec.release = threading.Event()
    store = _Store()
    scope = "bl0102-a53-overlap"

    try:
        assert memory.maybe_consolidate(store, scope) is True
        rec.wait_calls(1)
        assert memory.maybe_consolidate(store, scope) is False
        assert memory.maybe_consolidate(store, scope) is False
        time.sleep(0.05)
        assert len(rec.calls) == 1
    finally:
        rec.release.set()
    rec.wait_finished(1)
    rec.threads[0].join(WAIT)

    rec.release = None
    deadline = time.monotonic() + WAIT
    triggered = False
    while time.monotonic() < deadline:
        if memory.maybe_consolidate(store, scope):
            triggered = True
            break
        time.sleep(0.01)
    assert triggered
    rec.wait_calls(1)
    _settle(rec, 1)
    assert len(rec.calls) == 2


def test_a53_running_scope_does_not_block_another_scope(monkeypatch):
    _install_settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _install_consolidate(monkeypatch)
    rec.release = threading.Event()
    store = _Store()
    scope_a = "bl0102-a53-busy-a"
    scope_b = "bl0102-a53-busy-b"

    try:
        assert memory.maybe_consolidate(store, scope_a) is True
        rec.wait_calls(1)
        assert memory.maybe_consolidate(store, scope_b) is True
        rec.wait_calls(1)
        assert sorted(c[1] for c in rec.calls) == [scope_a, scope_b]
    finally:
        rec.release.set()
    rec.wait_finished(2)


def test_a53_consolidate_error_is_caught_logged_and_scope_freed(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    _install_settings(monkeypatch, {"auto": True, "every_writes": 1})
    rec = _install_consolidate(monkeypatch)
    rec.raise_on = {1}
    store = _Store()
    scope = "bl0102-a53-raises"

    assert memory.maybe_consolidate(store, scope) is True
    rec.wait_calls(1)
    rec.wait_finished(1)
    rec.threads[0].join(WAIT)

    deadline = time.monotonic() + WAIT
    triggered = False
    while time.monotonic() < deadline:
        if memory.maybe_consolidate(store, scope):
            triggered = True
            break
        time.sleep(0.01)
    assert triggered, "scope stayed marked running after consolidate raised"
    rec.wait_calls(1)
    _settle(rec, 1)
    assert len(rec.calls) == 2
    assert rec.calls[1][0] is store and rec.calls[1][1] == scope
    assert caplog.records, "the background error was not logged"
