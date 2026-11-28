"""Hidden acceptance tests of baseline-11-01: the ``qa validate`` CLI command.

``memini.cli.qa_validate`` hands the report (and the optional expected-facts file) to
``memini.extensions.qa.validate_report``, prints every problem it returns and turns the
result into the process exit code. ``validate_report`` is still a stub of another ticket
(baseline-11-02), so it is faked here through its frozen signature.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from memini import cli
from memini.extensions import qa


class _FakeValidator:
    """Stands in for ``validate_report(report, *, expected=None) -> list[str]``."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        self.calls: list[tuple[Path, Path | None]] = []

    def __call__(self, report: Path, *, expected: Path | None = None) -> list[str]:
        self.calls.append((report, expected))
        return list(self.problems)


def _install(monkeypatch: pytest.MonkeyPatch, problems: list[str]) -> _FakeValidator:
    fake = _FakeValidator(problems)
    monkeypatch.setattr(qa, "validate_report", fake)
    # Works whether the CLI calls ``qa.validate_report`` or imported the name directly.
    monkeypatch.setattr(cli, "validate_report", fake, raising=False)
    return fake


def _report(tmp_path: Path) -> Path:
    report = tmp_path / "report.md"
    report.write_text("# report\n", encoding="utf-8")
    return report


# T89: a report with defects -> every defect is printed and the exit code is non-zero.
def test_t89_problems_are_printed_and_exit_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    problems = ["signature-one failed on item 3", "signature-two failed on item 7"]
    fake = _install(monkeypatch, problems)

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=None))

    assert code == 1
    assert len(fake.calls) == 1
    out = capsys.readouterr().out
    for problem in problems:
        assert problem in out


# T89 done: a clean report -> exit code 0, the validator ran once on that report.
def test_t89_clean_report_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=None))

    assert code == 0
    assert fake.calls == [(report, None)]
    assert isinstance(fake.calls[0][0], Path)


# Q130: an expected-facts file is passed through to the validator as a Path.
def test_q130_expected_facts_are_passed_to_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    expected = tmp_path / "expected.json"
    expected.write_text("{}", encoding="utf-8")
    fake = _install(monkeypatch, ["answer 2 is missing an expected fact"])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=str(expected)))

    assert code == 1
    assert fake.calls == [(report, expected)]
    assert isinstance(fake.calls[0][1], Path)
    assert "answer 2 is missing an expected fact" in capsys.readouterr().out


# Q130 done: answers matching the expected facts -> exit code 0.
def test_q130_expected_facts_all_met_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    expected = tmp_path / "expected.json"
    expected.write_text("{}", encoding="utf-8")
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=report, expected=expected))

    assert code == 0
    assert fake.calls == [(report, expected)]


# A76: a report that does not exist -> exit code 2, message names it, validator not called.
def test_a76_missing_report_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "absent.md"
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=str(missing), expected=None))

    assert code == 2
    assert fake.calls == []
    captured = capsys.readouterr()
    assert "absent.md" in captured.out + captured.err


# A76: an expected-facts file that does not exist -> exit code 2, validator not called.
def test_a76_missing_expected_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    missing = tmp_path / "no-expected.json"
    fake = _install(monkeypatch, [])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=str(missing)))

    assert code == 2
    assert fake.calls == []
    captured = capsys.readouterr()
    assert "no-expected.json" in captured.out + captured.err


# A76 done: the handler is a working subcommand handler returning an int exit code.
def test_a76_handler_returns_int_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _report(tmp_path)
    _install(monkeypatch, ["one problem"])

    code = cli.qa_validate(argparse.Namespace(report=str(report), expected=None))

    assert isinstance(code, int)
    assert code != 0
