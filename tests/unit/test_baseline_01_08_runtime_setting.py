"""Hidden acceptance tests for baseline-01-08: runtime.setting (card line T49).

T49: Every tunable setting resolves as env var, then config file, then built-in default.
The config file is ``runtime.toml`` in ``memini.infra.paths.config_dir()``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from memini.infra.runtime import setting

ENV = "MEMINI_TEST_T49_SETTING"


def _config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str | None) -> None:
    if text is not None:
        (tmp_path / "runtime.toml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("MEMINI_CONFIG_DIR", str(tmp_path))


def test_t49_env_beats_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, '[store]\nbatch = "from-file"\n')
    monkeypatch.setenv(ENV, "from-env")
    assert setting("store", "batch", ENV, "from-default") == "from-env"


def test_t49_file_beats_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, '[store]\nbatch = "from-file"\n')
    monkeypatch.delenv(ENV, raising=False)
    assert setting("store", "batch", ENV, "from-default") == "from-file"


def test_t49_env_none_ignores_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, '[store]\nbatch = "from-file"\n')
    monkeypatch.setenv("batch", "from-env")
    monkeypatch.setenv("BATCH", "from-env")
    assert setting("store", "batch", None, "from-default") == "from-file"


def test_t49_default_when_file_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, None)
    monkeypatch.delenv(ENV, raising=False)
    sentinel = object()
    assert setting("store", "batch", ENV, sentinel) is sentinel


def test_t49_default_when_section_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, '[other]\nbatch = "from-file"\n')
    monkeypatch.delenv(ENV, raising=False)
    assert setting("store", "batch", ENV, "from-default") == "from-default"


def test_t49_default_when_key_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, '[store]\nother = "from-file"\n')
    monkeypatch.delenv(ENV, raising=False)
    assert setting("store", "batch", ENV, "from-default") == "from-default"


def test_t49_default_is_not_cast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, None)
    monkeypatch.delenv(ENV, raising=False)
    assert setting("store", "batch", ENV, 2.5, int) == 2.5


def test_t49_env_value_is_cast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, "[store]\nbatch = 7\n")
    monkeypatch.setenv(ENV, "42")
    got = setting("store", "batch", ENV, 1, int)
    assert got == 42
    assert isinstance(got, int)


def test_t49_file_value_is_cast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, '[store]\nbatch = "7"\n')
    monkeypatch.delenv(ENV, raising=False)
    got = setting("store", "batch", ENV, 1, int)
    assert got == 7
    assert isinstance(got, int)


def test_t49_default_cast_returns_string(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _config(tmp_path, monkeypatch, None)
    monkeypatch.setenv(ENV, "0042")
    assert setting("store", "batch", ENV, "x") == "0042"


def test_t49_done_full_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T49 done: one setting walks env -> file -> default as each layer is removed."""
    _config(tmp_path, monkeypatch, "[llm]\ntimeout = 30\n")
    monkeypatch.setenv(ENV, "90")
    assert setting("llm", "timeout", ENV, 10, int) == 90
    monkeypatch.delenv(ENV)
    assert setting("llm", "timeout", ENV, 10, int) == 30
    assert setting("llm", "retries", ENV, 10, int) == 10
