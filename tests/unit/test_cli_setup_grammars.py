"""Acceptance tests for memini.cli.setup_grammars (baseline-07-01, cards T100 and A76).

prefetch_grammars (baseline-07-02) is still a stub, so it is faked here; it is
replaced both as the module attribute and as a name imported into memini.cli.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
from typing import Any

import pytest

from memini import cli
from memini.core.ingest import structure


class FakePrefetch:
    def __init__(self, result: Any = None, exc: BaseException | None = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.result = result if result is not None else {}
        self.exc = exc

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((args, kwargs))
        if self.exc is not None:
            raise self.exc
        return self.result

    def only_call(self) -> tuple[tuple[str, ...], bool]:
        assert len(self.calls) == 1
        args, kwargs = self.calls[0]
        languages = args[0] if args else kwargs.get("languages", ())
        assert len(args) <= 1
        check = kwargs.get("check", False)
        return tuple(languages), check


def install(monkeypatch: pytest.MonkeyPatch, fake: FakePrefetch) -> None:
    monkeypatch.setattr(structure, "prefetch_grammars", fake)
    monkeypatch.setattr(cli, "prefetch_grammars", fake, raising=False)


def stdout_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    out = capsys.readouterr().out
    return [line for line in out.splitlines() if line.strip()]


def test_languages_passed_in_order_and_returns_zero(monkeypatch, capsys):
    status = {"python": "fetched", "javascript": "cached"}
    fake = FakePrefetch(result=status)
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=["python", "javascript"], check=False))

    assert rc == 0
    languages, check = fake.only_call()
    assert languages == ("python", "javascript")
    assert check is False
    lines = stdout_lines(capsys)
    assert lines == [json.dumps(status, sort_keys=True)]


def test_success_prints_one_sorted_json_line(monkeypatch, capsys):
    status = {"zeta": "cached", "alpha": "fetched", "mid": "cached"}
    fake = FakePrefetch(result=status)
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=["zeta"], check=False))

    assert isinstance(rc, int)
    assert rc == 0
    lines = stdout_lines(capsys)
    assert len(lines) == 1
    assert lines[0] == json.dumps(status, sort_keys=True)
    assert json.loads(lines[0]) == status


def test_check_mode_nothing_missing_returns_zero(monkeypatch, capsys):
    status = {"python": "ok", "rust": "ok"}
    fake = FakePrefetch(result=status)
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=None, check=True))

    assert rc == 0
    _, check = fake.only_call()
    assert check is True
    assert stdout_lines(capsys) == [json.dumps(status, sort_keys=True)]


def test_check_mode_any_missing_returns_one_and_prints_status(monkeypatch, capsys):
    status = {"python": "ok", "rust": "missing"}
    fake = FakePrefetch(result=status)
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=["python", "rust"], check=True))

    assert rc == 1
    languages, check = fake.only_call()
    assert languages == ("python", "rust")
    assert check is True
    assert stdout_lines(capsys) == [json.dumps(status, sort_keys=True)]


def test_missing_value_without_check_still_returns_zero(monkeypatch, capsys):
    status = {"python": "missing"}
    fake = FakePrefetch(result=status)
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=["python"], check=False))

    assert rc == 0
    assert stdout_lines(capsys) == [json.dumps(status, sort_keys=True)]


def test_languages_none_and_no_check_attribute(monkeypatch, capsys):
    fake = FakePrefetch(result={"python": "cached"})
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=None))

    assert rc == 0
    languages, check = fake.only_call()
    assert languages == ()
    assert check is False


def test_no_attributes_at_all(monkeypatch, capsys):
    fake = FakePrefetch(result={})
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace())

    assert rc == 0
    languages, check = fake.only_call()
    assert languages == ()
    assert check is False
    assert stdout_lines(capsys) == [json.dumps({}, sort_keys=True)]


def test_oserror_returns_one_with_error_line(monkeypatch, capsys):
    fake = FakePrefetch(exc=OSError("offline"))
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=["python"], check=False))

    assert rc == 1
    assert len(fake.calls) == 1
    lines = stdout_lines(capsys)
    assert len(lines) == 1
    assert lines[0].startswith("error")
    assert "offline" in lines[0]


def test_urlerror_is_handled_as_oserror(monkeypatch, capsys):
    fake = FakePrefetch(exc=urllib.error.URLError("no route to grammar host"))
    install(monkeypatch, fake)

    rc = cli.setup_grammars(argparse.Namespace(languages=["python"], check=False))

    assert rc == 1
    lines = stdout_lines(capsys)
    assert len(lines) == 1
    assert lines[0].startswith("error")
    assert "no route to grammar host" in lines[0]


def test_other_exceptions_are_not_caught(monkeypatch, capsys):
    fake = FakePrefetch(exc=ValueError("bad language"))
    install(monkeypatch, fake)

    with pytest.raises(ValueError, match="bad language"):
        cli.setup_grammars(argparse.Namespace(languages=["python"], check=False))
