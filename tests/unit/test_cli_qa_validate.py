"""Acceptance tests for memini.cli.qa_validate (baseline-11-01).

validate_report belongs to another task (baseline-11-02) and is not built yet,
so a recording fake stands in for it, patched both on memini.extensions.qa and
on memini.cli (in case the handler imports the name).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from memini import cli
from memini.extensions import qa


class _FakeValidator:
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        self.calls: list[tuple[object, object]] = []

    def __call__(self, report: Path, *, expected: Path | None = None) -> list[str]:
        self.calls.append((report, expected))
        return list(self.problems)


def _install(monkeypatch: pytest.MonkeyPatch, problems: list[str]) -> _FakeValidator:
    fake = _FakeValidator(problems)
    monkeypatch.setattr(qa, "validate_report", fake)
    monkeypatch.setattr(cli, "validate_report", fake, raising=False)
    return fake


def _report(tmp_path: Path) -> Path:
    report = tmp_path / "report.md"
    report.write_text("# transparency report\n", encoding="utf-8")
    return report


def _expected(tmp_path: Path) -> Path:
    expected = tmp_path / "expected.json"
    expected.write_text("{}\n", encoding="utf-8")
    return expected


def test_t89_two_problems_printed_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    fake = _install(monkeypatch, ["D1 FAIL: duplicate candidates", "D7 FAIL: empty KPIs"])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=None))

    assert code == 1
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert "D1 FAIL: duplicate candidates" in lines
    assert "D7 FAIL: empty KPIs" in lines
    assert len(fake.calls) == 1


def test_t89_no_problem_exit_0_called_with_path_and_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _report(tmp_path)
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=None))

    assert code == 0
    assert fake.calls == [(Path(report), None)]
    assert isinstance(fake.calls[0][0], Path)


def test_t89_accepts_path_objects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = _report(tmp_path)
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=report, expected=None))

    assert code == 0
    assert fake.calls == [(report, None)]


def test_q130_expected_file_passed_and_problem_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    expected = _expected(tmp_path)
    fake = _install(monkeypatch, ["Q3 INCORRECT: missing fact"])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=str(expected)))

    assert code == 1
    assert len(fake.calls) == 1
    got_report, got_expected = fake.calls[0]
    assert got_report == Path(report)
    assert got_expected == Path(expected)
    assert isinstance(got_report, Path)
    assert isinstance(got_expected, Path)
    assert "Q3 INCORRECT: missing fact" in capsys.readouterr().out.splitlines()


def test_q130_all_facts_met_exit_0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = _report(tmp_path)
    expected = _expected(tmp_path)
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=str(expected)))

    assert code == 0
    assert fake.calls == [(Path(report), Path(expected))]


def test_a76_missing_report_exit_2_names_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-such-report.md"
    fake = _install(monkeypatch, ["should not be returned"])

    code = cli.qa_validate(argparse.Namespace(report=str(missing), expected=None))

    assert code == 2
    assert fake.calls == []
    captured = capsys.readouterr()
    assert str(missing) in captured.out + captured.err


def test_a76_missing_expected_exit_2_names_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    missing = tmp_path / "no-such-expected.json"
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=str(missing)))

    assert code == 2
    assert fake.calls == []
    captured = capsys.readouterr()
    assert str(missing) in captured.out + captured.err


def test_a76_done_returns_int_nonzero_on_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _report(tmp_path)
    _install(monkeypatch, ["D13 FAIL: identical retry"])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=None))

    assert isinstance(code, int)
    assert not isinstance(code, bool)
    assert code != 0
