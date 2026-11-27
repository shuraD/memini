"""Acceptance tests for memini.infra.runtime.setting (baseline-01-08, card line T49).

A setting resolves from the environment variable, then runtime.toml in
memini.infra.paths.config_dir(), then the built-in default (returned uncast).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from memini.infra import paths
from memini.infra.runtime import setting

ENV = "MEMINI_TEST_T49_SETTING"


def _write_config(directory: Path, text: str) -> None:
    (directory / "runtime.toml").write_text(text, encoding="utf-8")


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MEMINI_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(ENV, raising=False)
    assert paths.config_dir() == tmp_path
    return tmp_path


def test_env_beats_file_and_default(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_config(cfg, '[db]\nhost = "from-file"\n')
    monkeypatch.setenv(ENV, "from-env")
    assert setting("db", "host", ENV, "from-default") == "from-env"


def test_env_value_passed_through_cast(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_config(cfg, '[db]\nhost = "from-file"\n')
    monkeypatch.setenv(ENV, "from-env")
    assert setting("db", "host", ENV, "d", cast=str.upper) == "FROM-ENV"


def test_file_beats_default_when_env_unset(cfg: Path) -> None:
    _write_config(cfg, '[db]\nhost = "from-file"\n')
    assert setting("db", "host", ENV, "from-default") == "from-file"


def test_file_beats_default_when_env_none(cfg: Path) -> None:
    _write_config(cfg, '[db]\nhost = "from-file"\n')
    assert setting("db", "host", None, "from-default") == "from-file"


def test_file_value_passed_through_cast(cfg: Path) -> None:
    _write_config(cfg, '[db]\nhost = "from-file"\n')
    assert setting("db", "host", ENV, "d", cast=str.upper) == "FROM-FILE"


def test_empty_env_value_falls_through_to_file(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_config(cfg, '[db]\nhost = "from-file"\n')
    monkeypatch.setenv(ENV, "")
    assert setting("db", "host", ENV, "from-default") == "from-file"


def test_empty_env_value_and_no_file_gives_default(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, "")
    assert setting("db", "host", ENV, "from-default") == "from-default"


def test_missing_file_gives_default(cfg: Path) -> None:
    assert not (cfg / "runtime.toml").exists()
    assert setting("db", "host", ENV, "from-default") == "from-default"


def test_missing_section_gives_default(cfg: Path) -> None:
    _write_config(cfg, '[other]\nhost = "from-file"\n')
    assert setting("db", "host", ENV, "from-default") == "from-default"


def test_missing_key_gives_default(cfg: Path) -> None:
    _write_config(cfg, '[db]\nport = "7687"\n')
    assert setting("db", "host", ENV, "from-default") == "from-default"


def test_default_is_never_cast(cfg: Path) -> None:
    calls: list[object] = []

    def cast(value: str) -> object:
        calls.append(value)
        return "cast-was-called"

    sentinel = object()
    assert setting("db", "host", ENV, sentinel, cast=cast) is sentinel
    assert calls == []
    # A default of a type cast would refuse comes back unchanged.
    assert setting("db", "host", ENV, "not-a-number", cast=int) == "not-a-number"
    assert setting("db", "host", None, None, cast=int) is None
    default_list = [1, 2]
    assert setting("db", "host", ENV, default_list, cast=int) is default_list


def test_env_none_ignores_environment_named_like_key(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_config(cfg, '[t49sec]\nMEMINI_T49_KEY = "from-file"\n')
    monkeypatch.setenv("MEMINI_T49_KEY", "from-env")
    monkeypatch.setenv("T49SEC_MEMINI_T49_KEY", "from-env")
    assert setting("t49sec", "MEMINI_T49_KEY", None, "d") == "from-file"


def test_env_none_and_no_file_ignores_environment(
    cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMINI_T49_KEY", "from-env")
    assert setting("t49sec", "MEMINI_T49_KEY", None, "d") == "d"


def test_cast_int_env_value(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "42")
    result = setting("db", "port", ENV, 0, cast=int)
    assert result == 42
    assert type(result) is int


def test_cast_int_file_value(cfg: Path) -> None:
    _write_config(cfg, '[db]\nport = "7"\n')
    result = setting("db", "port", ENV, 0, cast=int)
    assert result == 7
    assert type(result) is int


def test_no_cast_returns_env_string_as_is(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, " 42 ")
    result = setting("db", "port", ENV, 0)
    assert result == " 42 "
    assert type(result) is str


def test_file_read_from_config_dir_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    _write_config(first, '[db]\nhost = "first"\n')
    _write_config(second, '[db]\nhost = "second"\n')
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("MEMINI_CONFIG_DIR", str(first))
    assert setting("db", "host", ENV, "d") == "first"
    monkeypatch.setenv("MEMINI_CONFIG_DIR", str(second))
    assert setting("db", "host", ENV, "d") == "second"


def test_other_file_names_are_not_read(cfg: Path) -> None:
    (cfg / "config.toml").write_text('[db]\nhost = "wrong"\n', encoding="utf-8")
    (cfg / "runtime.yaml").write_text("db:\n  host: wrong\n", encoding="utf-8")
    assert setting("db", "host", ENV, "from-default") == "from-default"


def test_sections_are_kept_apart(cfg: Path) -> None:
    _write_config(cfg, '[a]\nkey = "in-a"\n\n[b]\nkey = "in-b"\n')
    assert setting("a", "key", ENV, "d") == "in-a"
    assert setting("b", "key", ENV, "d") == "in-b"
