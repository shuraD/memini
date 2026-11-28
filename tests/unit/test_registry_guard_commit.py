"""baseline-06-02: guard_commit blocks a commit that removes protected capabilities (T101).

check_registry (baseline-06-03) is still a stub, so it is faked through its frozen
signature ``check_registry(path: Path | None = None) -> list[str]``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from memini.extensions import registry

PROBLEMS = ["removed capability F-alpha-001", "removed capability F-beta-002"]


class _FakeCheck:
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object) -> list[str]:
        self.calls.append((args, kwargs))
        return list(self.problems)


def _fake(monkeypatch: pytest.MonkeyPatch, problems: list[str]) -> _FakeCheck:
    fake = _FakeCheck(problems)
    monkeypatch.setattr(registry, "check_registry", fake)
    return fake


def _message(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(text, encoding="utf-8")
    return path


def _output(capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture) -> str:
    captured = capsys.readouterr()
    return captured.out + captured.err + caplog.text


# T101: a commit-msg without an approval line is blocked and the problems are shown
@pytest.mark.parametrize(
    "text",
    [
        "drop old feature\n\nno approval here\n",
        "drop old feature\n\nOWNER-APPROVED-REMOVAL:\n",
        "drop old feature\n\nOWNER-APPROVED-REMOVAL:   \n",
        "drop old feature\n\n# OWNER-APPROVED-REMOVAL: ref-42\n",
        "drop old feature OWNER-APPROVED-REMOVAL is mentioned only\n",
    ],
)
def test_t101_commit_msg_blocks_removal_without_approval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    text: str,
) -> None:
    caplog.set_level("DEBUG")
    _fake(monkeypatch, PROBLEMS)
    assert registry.guard_commit("commit-msg", _message(tmp_path, text)) == 1
    out = _output(capsys, caplog)
    for problem in PROBLEMS:
        assert problem in out


# T101: no message at all means no approval
def test_t101_commit_msg_without_message_file_blocks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("DEBUG")
    _fake(monkeypatch, PROBLEMS)
    assert registry.guard_commit("commit-msg", None) == 1
    out = _output(capsys, caplog)
    for problem in PROBLEMS:
        assert problem in out


# T101: an owner approval line lets the removal through
@pytest.mark.parametrize(
    "text",
    [
        "drop old feature\n\nOWNER-APPROVED-REMOVAL: ref-42\n",
        "drop old feature\n\n  OWNER-APPROVED-REMOVAL: owner 2026-11-20\n# comment\n",
        "OWNER-APPROVED-REMOVAL:ref-7",
    ],
)
def test_t101_commit_msg_allows_removal_with_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str
) -> None:
    _fake(monkeypatch, PROBLEMS)
    assert registry.guard_commit("commit-msg", _message(tmp_path, text)) == 0


# T101: nothing removed, nothing blocked
def test_t101_commit_msg_allows_when_registry_is_clean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake(monkeypatch, [])
    assert registry.guard_commit("commit-msg", _message(tmp_path, "plain change\n")) == 0
    assert registry.guard_commit("commit-msg", None) == 0


# T101: pre-commit has no message yet, so it reports and never blocks
def test_t101_pre_commit_reports_and_never_blocks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("DEBUG")
    _fake(monkeypatch, PROBLEMS)
    assert registry.guard_commit("pre-commit") == 0
    out = _output(capsys, caplog)
    for problem in PROBLEMS:
        assert problem in out


def test_t101_pre_commit_clean_registry_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, [])
    assert registry.guard_commit("pre-commit") == 0


# T101: the registry is checked once per hook run, with the default file
@pytest.mark.parametrize("hook", ["pre-commit", "commit-msg"])
def test_t101_checks_the_default_registry_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hook: str
) -> None:
    fake = _fake(monkeypatch, [])
    registry.guard_commit(hook, _message(tmp_path, "plain change\n"))
    assert fake.calls == [((), {})]


# T101: an unknown hook name is refused
def test_t101_unknown_hook_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, [])
    with pytest.raises(ValueError):
        registry.guard_commit("post-commit")


# T101 done: the stub is gone and the approval decides the exit code
def test_t101_done_guard_commit_is_implemented(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake(monkeypatch, PROBLEMS)
    blocked = registry.guard_commit("commit-msg", _message(tmp_path, "remove it\n"))
    approved = registry.guard_commit(
        "commit-msg", _message(tmp_path, "remove it\n\nOWNER-APPROVED-REMOVAL: ref-1\n")
    )
    assert (blocked, approved) == (1, 0)
