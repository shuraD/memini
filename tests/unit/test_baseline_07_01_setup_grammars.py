"""Hidden acceptance tests for baseline-07-01: the setup_grammars CLI handler.

prefetch_grammars (baseline-07-02) is still a stub; it is faked through its frozen signature.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

import pytest

from memini import cli
from memini.core.ingest import structure


class _FakePrefetch:
    def __init__(self, status: dict[str, Any] | None = None, error: Exception | None = None):
        self.status = status if status is not None else {}
        self.error = error
        self.calls: list[tuple[tuple[str, ...], bool]] = []

    def __call__(self, languages: Sequence[str] = (), *, check: bool = False) -> dict[str, Any]:
        self.calls.append((tuple(languages), check))
        if self.error is not None:
            raise self.error
        return self.status


def _install(monkeypatch: pytest.MonkeyPatch, fake: _FakePrefetch) -> None:
    monkeypatch.setattr(structure, "prefetch_grammars", fake)
    monkeypatch.setattr(cli, "prefetch_grammars", fake, raising=False)


def _lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def test_t100_fetches_requested_languages_once(monkeypatch, capsys):
    # T100: the setup step downloads the named grammars once.
    fake = _FakePrefetch(status={"python": "ok", "javascript": "ok"})
    _install(monkeypatch, fake)
    code = cli.setup_grammars(argparse.Namespace(languages=["python", "javascript"], check=False))
    assert code == 0
    assert fake.calls == [(("python", "javascript"), False)]


def test_t100_check_only_passes_check(monkeypatch, capsys):
    # T100: check mode asks prefetch_grammars to check, not download.
    fake = _FakePrefetch(status={"python": "present"})
    _install(monkeypatch, fake)
    code = cli.setup_grammars(argparse.Namespace(languages=["python"], check=True))
    assert code == 0
    assert fake.calls == [(("python",), True)]


def test_t100_check_exits_one_when_missing(monkeypatch, capsys):
    # T100: --check only verifies and exits 1 when any grammar is missing.
    status = {"python": "present", "go": "missing"}
    fake = _FakePrefetch(status=status)
    _install(monkeypatch, fake)
    code = cli.setup_grammars(argparse.Namespace(languages=["python", "go"], check=True))
    assert code == 1
    assert fake.calls == [(("python", "go"), True)]
    lines = _lines(capsys.readouterr().out)
    assert lines == [json.dumps(status, sort_keys=True)]


def test_t100_no_languages_and_missing_check(monkeypatch, capsys):
    # T100: None languages and a missing check attribute default to () and False.
    fake = _FakePrefetch(status={})
    _install(monkeypatch, fake)
    assert cli.setup_grammars(argparse.Namespace(languages=None)) == 0
    assert fake.calls == [((), False)]


def test_t100_missing_languages_attribute(monkeypatch, capsys):
    # T100: a Namespace without languages means no languages named.
    fake = _FakePrefetch(status={})
    _install(monkeypatch, fake)
    assert cli.setup_grammars(argparse.Namespace(check=True)) == 0
    assert fake.calls == [((), True)]


def test_t100_fetch_failure_returns_one(monkeypatch, capsys):
    # T100: a network failure of the setup step becomes exit code 1 with an error line.
    fake = _FakePrefetch(error=OSError("offline"))
    _install(monkeypatch, fake)
    code = cli.setup_grammars(argparse.Namespace(languages=["python"], check=False))
    assert code == 1
    lines = _lines(capsys.readouterr().out)
    assert len(lines) == 1
    assert lines[0].startswith("error")
    assert "offline" in lines[0]


def test_a76_prints_status_json_and_returns_int(monkeypatch, capsys):
    # A76: the admin CLI handler prints the status as one sorted-key JSON line.
    status = {"python": {"path": "grammar-python"}, "go": "ok"}
    fake = _FakePrefetch(status=status)
    _install(monkeypatch, fake)
    code = cli.setup_grammars(argparse.Namespace(languages=["python", "go"], check=False))
    assert isinstance(code, int)
    assert code == 0
    lines = _lines(capsys.readouterr().out)
    assert lines == [json.dumps(status, sort_keys=True)]
    assert json.loads(lines[0]) == status


def test_a76_done_handler_is_built(monkeypatch, capsys):
    # A76 done: setup_grammars no longer raises NotImplementedError.
    fake = _FakePrefetch(status={"rust": "ok"})
    _install(monkeypatch, fake)
    assert cli.setup_grammars(argparse.Namespace(languages=["rust"], check=False)) == 0
    assert _lines(capsys.readouterr().out) == ['{"rust": "ok"}']
