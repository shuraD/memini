"""Acceptance tests for baseline-06-02: guard_commit (T101).

check_registry is another task's stub (baseline-06-03), so it is replaced with
monkeypatch on the module; guard_commit must look it up at call time.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from memini.extensions import registry

PROBLEMS = [
    "deleted file src/memini/core/alpha.py (capability CAP-ALPHA)",
    "switch flipped: beta_enabled",
]


class _Recorder:
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs) -> list[str]:
        self.calls.append((args, kwargs))
        return list(self.problems)


def _install(monkeypatch: pytest.MonkeyPatch, problems: list[str]) -> _Recorder:
    rec = _Recorder(problems)
    monkeypatch.setattr(registry, "check_registry", rec)
    return rec


def _msg(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(text, encoding="utf-8")
    return path


def _output(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> str:
    captured = capsys.readouterr()
    return captured.out + captured.err + caplog.text


@pytest.mark.parametrize(
    "text",
    [
        "Remove alpha\n\nNo approval here.\n",
        "Remove alpha\n\nOWNER-APPROVED-REMOVAL:\n",
        "Remove alpha\n\nOWNER-APPROVED-REMOVAL:    \n",
        "Remove alpha\n\n# OWNER-APPROVED-REMOVAL: ticket-42\n",
        "Remove alpha\n\n  #OWNER-APPROVED-REMOVAL: ticket-42\n",
        "Remove alpha, see OWNER-APPROVED-REMOVAL: ticket-42 inline\n",
    ],
)
def test_commit_msg_blocks_without_approval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    text: str,
) -> None:
    _install(monkeypatch, PROBLEMS)
    caplog.set_level(logging.DEBUG)
    result = registry.guard_commit("commit-msg", _msg(tmp_path, text))
    assert result == 1
    out = _output(capsys, caplog)
    for problem in PROBLEMS:
        assert problem in out


def test_commit_msg_blocks_when_message_file_none(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install(monkeypatch, PROBLEMS)
    caplog.set_level(logging.DEBUG)
    assert registry.guard_commit("commit-msg", None) == 1
    out = _output(capsys, caplog)
    for problem in PROBLEMS:
        assert problem in out


def test_commit_msg_default_message_file_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, PROBLEMS)
    assert registry.guard_commit("commit-msg") == 1


@pytest.mark.parametrize(
    "text",
    [
        "Remove alpha\n\nOWNER-APPROVED-REMOVAL: ticket-42\n",
        "Remove alpha\n\n   OWNER-APPROVED-REMOVAL: ticket-42   \n",
        "Remove alpha\n\n\tOWNER-APPROVED-REMOVAL:x\n",
        "OWNER-APPROVED-REMOVAL: owner/2026-11-28\nRemove alpha\n# a git comment\n",
        "Remove älpha — ünïcode\n\nOWNER-APPROVED-REMOVAL: réf-1\n",
    ],
)
def test_commit_msg_allows_with_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str
) -> None:
    _install(monkeypatch, PROBLEMS)
    assert registry.guard_commit("commit-msg", _msg(tmp_path, text)) == 0


@pytest.mark.parametrize(
    "text",
    ["Plain message\n", "", "# only a comment\n", "OWNER-APPROVED-REMOVAL: ticket-1\n"],
)
def test_commit_msg_allows_when_no_problems(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str
) -> None:
    _install(monkeypatch, [])
    assert registry.guard_commit("commit-msg", _msg(tmp_path, text)) == 0


def test_commit_msg_no_problems_none_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, [])
    assert registry.guard_commit("commit-msg", None) == 0


def test_commit_msg_no_problems_does_not_need_message_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install(monkeypatch, [])
    missing = tmp_path / "does-not-exist"
    assert registry.guard_commit("commit-msg", missing) == 0


def test_pre_commit_no_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, [])
    assert registry.guard_commit("pre-commit") == 0


def test_pre_commit_with_problems_returns_zero_and_prints(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install(monkeypatch, PROBLEMS)
    caplog.set_level(logging.DEBUG)
    assert registry.guard_commit("pre-commit") == 0
    out = _output(capsys, caplog)
    for problem in PROBLEMS:
        assert problem in out


@pytest.mark.parametrize("problems", [PROBLEMS, []])
@pytest.mark.parametrize("hook", ["pre-commit", "commit-msg"])
def test_check_registry_called_once_without_argument(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hook: str, problems: list[str]
) -> None:
    rec = _install(monkeypatch, problems)
    message = _msg(tmp_path, "Plain\n\nOWNER-APPROVED-REMOVAL: ref-9\n")
    registry.guard_commit(hook, message)
    assert rec.calls == [((), {})]


@pytest.mark.parametrize("hook", ["pre-push", "", "commit_msg", "PRE-COMMIT"])
def test_unknown_hook_raises_value_error(monkeypatch: pytest.MonkeyPatch, hook: str) -> None:
    _install(monkeypatch, PROBLEMS)
    with pytest.raises(ValueError):
        registry.guard_commit(hook)
