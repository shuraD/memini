"""Hidden acceptance tests for baseline-03-25: the three provider generate methods.

Card lines T26, T33, T34, T51, T5, T6, T7, T8. ``Provider.post`` (baseline-01-07) is still a
stub, so it is faked through its frozen signature; ``memini.infra.runtime.setting`` is the real
one, isolated by pointing ``MEMINI_CONFIG_DIR`` at a temporary directory.
"""

from __future__ import annotations

import copy
import http.client
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from memini.infra.llm.providers import (
    Gemini,
    Ollama,
    OpenAICompatible,
    Provider,
    Reply,
    Request,
)

SETTING_ENVS = (
    "MEMINI_OPENAI_MODEL",
    "MEMINI_GEMINI_MODEL",
    "GEMINI_API_KEY",
    "MEMINI_OLLAMA_MODEL",
    "MEMINI_OLLAMA_KEEP_ALIVE",
    "MEMINI_OLLAMA_NUM_CTX",
    "MEMINI_OLLAMA_NUM_PREDICT",
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "tags": {"type": "array"}},
    "required": ["name"],
}


class Recorder:
    """A fake of ``Provider.post`` with the frozen signature; records every call."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict[str, Any], float | None]] = []

    def __call__(
        self, path: str, payload: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        self.calls.append((path, copy.deepcopy(payload), timeout))
        return self.reply


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MEMINI_CONFIG_DIR", str(tmp_path))
    for name in SETTING_ENVS:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _provider(
    cls: type[Provider], monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any]
) -> tuple[Any, Recorder]:
    instance = cls.__new__(cls)
    recorder = Recorder(reply)
    monkeypatch.setattr(instance, "post", recorder, raising=False)
    return instance, recorder


OPENAI_REPLY: dict[str, Any] = {
    "model": "served-openai",
    "choices": [{"message": {"role": "assistant", "content": "hello openai"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}

GEMINI_REPLY: dict[str, Any] = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "hello gemini"}]}}],
    "usageMetadata": {"promptTokenCount": 4},
}

OLLAMA_REPLY: dict[str, Any] = {
    "model": "served-ollama",
    "response": "hello ollama",
    "prompt_eval_count": 7,
    "eval_count": 5,
    "done": True,
}


# ---------------------------------------------------------------- T26


def test_t26_all_are_provider_subclasses() -> None:
    assert issubclass(OpenAICompatible, Provider)
    assert issubclass(Gemini, Provider)
    assert issubclass(Ollama, Provider)


def test_t26_openai_payload_and_reply(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _provider(OpenAICompatible, monkeypatch, OPENAI_REPLY)
    reply = provider.generate(Request(prompt="hi", model="gpt-x", temperature=0.3, timeout=12.5))
    assert len(rec.calls) == 1
    path, payload, timeout = rec.calls[0]
    assert path.endswith("chat/completions")
    assert payload == {
        "model": "gpt-x",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.3,
    }
    assert timeout == 12.5
    assert isinstance(reply, Reply)
    assert reply.text == "hello openai"
    assert reply.model == "served-openai"
    assert reply.usage == {"prompt_tokens": 3, "completion_tokens": 2}


def test_t26_openai_model_from_setting_and_reply_fallbacks(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMINI_OPENAI_MODEL", "env-openai-model")
    provider, rec = _provider(
        OpenAICompatible,
        monkeypatch,
        {"choices": [{"message": {"content": "plain"}}]},
    )
    reply = provider.generate(Request(prompt="p"))
    assert rec.calls[0][1]["model"] == "env-openai-model"
    assert rec.calls[0][2] is None
    assert reply == Reply(text="plain", model="env-openai-model", usage={})


def test_t26_gemini_payload_and_reply(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider, rec = _provider(Gemini, monkeypatch, {**GEMINI_REPLY, "model": "served-gemini"})
    reply = provider.generate(Request(prompt="hi", model="gem-x", temperature=0.4, timeout=9.0))
    assert len(rec.calls) == 1
    path, payload, timeout = rec.calls[0]
    assert path.endswith("models/gem-x:generateContent?key=test-key")
    assert payload == {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {"temperature": 0.4},
    }
    assert timeout == 9.0
    assert isinstance(reply, Reply)
    assert reply.text == "hello gemini"
    assert reply.model == "served-gemini"
    assert reply.usage == {"promptTokenCount": 4}


def test_t26_gemini_model_and_key_from_runtime_file(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated / "runtime.toml").write_text(
        '[llm]\ngemini_model = "file-gemini"\ngemini_api_key = "test-key-file"\n',
        encoding="utf-8",
    )
    provider, rec = _provider(
        Gemini, monkeypatch, {"candidates": [{"content": {"parts": [{"text": "x"}]}}]}
    )
    reply = provider.generate(Request(prompt="p"))
    assert rec.calls[0][0].endswith("models/file-gemini:generateContent?key=test-key-file")
    assert reply == Reply(text="x", model="file-gemini", usage={})


def test_t26_ollama_payload_and_reply(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMINI_OLLAMA_MODEL", "local-default")
    provider, rec = _provider(Ollama, monkeypatch, OLLAMA_REPLY)
    reply = provider.generate(Request(prompt="hi", model="other-m", temperature=0.2, timeout=30.0))
    assert len(rec.calls) == 1
    path, payload, timeout = rec.calls[0]
    assert path.endswith("api/generate")
    assert payload == {
        "model": "other-m",
        "prompt": "hi",
        "stream": False,
        "keep_alive": "5m",
        "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 4096},
    }
    assert timeout == 30.0
    assert isinstance(reply, Reply)
    assert reply.text == "hello ollama"
    assert reply.model == "served-ollama"
    assert reply.usage == {"prompt_eval_count": 7, "eval_count": 5}


def test_t26_ollama_reply_fallbacks(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _provider(Ollama, monkeypatch, {"eval_count": 2, "done": True})
    reply = provider.generate(Request(prompt="p", model="m-1"))
    assert reply == Reply(text="", model="m-1", usage={"eval_count": 2})
    assert rec.calls[0][2] is None


def test_t26_done_timeout_reaches_post_unchanged(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cases: list[tuple[type[Provider], dict[str, Any]]] = [
        (OpenAICompatible, OPENAI_REPLY),
        (Gemini, GEMINI_REPLY),
        (Ollama, OLLAMA_REPLY),
    ]
    for cls, raw in cases:
        provider, rec = _provider(cls, monkeypatch, raw)
        reply = provider.generate(Request(prompt="p", model="m", timeout=3.25))
        assert isinstance(reply, Reply)
        assert reply.text
        assert len(rec.calls) == 1
        assert rec.calls[0][2] == 3.25


# ---------------------------------------------------------------- T33 / T7


def test_t33_openai_json_mode_without_schema(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, rec = _provider(OpenAICompatible, monkeypatch, OPENAI_REPLY)
    provider.generate(Request(prompt="p", model="m", schema=SCHEMA))
    payload = rec.calls[0][1]
    assert payload["response_format"] == {"type": "json_object"}
    assert "properties" not in repr(payload)
    assert "schema" not in payload
    provider2, rec2 = _provider(OpenAICompatible, monkeypatch, OPENAI_REPLY)
    provider2.generate(Request(prompt="p", model="m"))
    assert "response_format" not in rec2.calls[0][1]


def test_t33_gemini_json_mode_without_schema(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider, rec = _provider(Gemini, monkeypatch, GEMINI_REPLY)
    provider.generate(Request(prompt="p", model="m", schema=SCHEMA, temperature=0.1))
    payload = rec.calls[0][1]
    assert payload["generationConfig"] == {
        "temperature": 0.1,
        "responseMimeType": "application/json",
    }
    assert "properties" not in repr(payload)
    provider2, rec2 = _provider(Gemini, monkeypatch, GEMINI_REPLY)
    provider2.generate(Request(prompt="p", model="m", temperature=0.1))
    assert rec2.calls[0][1]["generationConfig"] == {"temperature": 0.1}


def test_t33_t7_ollama_sends_schema_as_format_unmutated(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = copy.deepcopy(SCHEMA)
    provider, rec = _provider(Ollama, monkeypatch, OLLAMA_REPLY)
    provider.generate(Request(prompt="p", model="m", schema=schema))
    assert rec.calls[0][1]["format"] == SCHEMA
    assert schema == SCHEMA
    provider2, rec2 = _provider(Ollama, monkeypatch, OLLAMA_REPLY)
    provider2.generate(Request(prompt="p", model="m"))
    assert "format" not in rec2.calls[0][1]


# ---------------------------------------------------------------- T34


def test_t34_gemini_drops_thought_parts(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    raw = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "secret plan", "thought": True},
                        {"text": "Hello, "},
                        {"text": "more musing", "thought": True},
                        {"text": "world", "thought": False},
                        {"text": "!"},
                    ]
                }
            }
        ]
    }
    provider, _ = _provider(Gemini, monkeypatch, raw)
    reply = provider.generate(Request(prompt="p", model="m"))
    assert reply.text == "Hello, world!"
    assert "secret" not in reply.text
    assert "musing" not in reply.text


# ---------------------------------------------------------------- T51


def test_t51_gemini_without_key_raises_before_post(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, rec = _provider(Gemini, monkeypatch, GEMINI_REPLY)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        provider.generate(Request(prompt="p", model="m"))
    assert rec.calls == []


def test_t51_gemini_empty_key_raises_before_post(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated / "runtime.toml").write_text('[llm]\ngemini_api_key = ""\n', encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    provider, rec = _provider(Gemini, monkeypatch, GEMINI_REPLY)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        provider.generate(Request(prompt="p", model="m"))
    assert rec.calls == []


def test_t51_other_backends_need_no_key(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openai, rec_o = _provider(OpenAICompatible, monkeypatch, OPENAI_REPLY)
    ollama, rec_l = _provider(Ollama, monkeypatch, OLLAMA_REPLY)
    assert openai.generate(Request(prompt="p", model="m")).text == "hello openai"
    assert ollama.generate(Request(prompt="p", model="m")).text == "hello ollama"
    assert len(rec_o.calls) == 1
    assert len(rec_l.calls) == 1


# ---------------------------------------------------------------- T5


def test_t5_default_model_keeps_loaded(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMINI_OLLAMA_MODEL", "local-default")
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    reply = provider.generate(Request(prompt="p"))
    payload = rec.calls[0][1]
    assert payload["model"] == "local-default"
    assert payload["keep_alive"] == -1
    assert type(payload["keep_alive"]) is int
    assert reply.model == "local-default"


def test_t5_explicit_default_model_keeps_loaded(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated / "runtime.toml").write_text(
        '[llm]\nollama_model = "file-local"\nkeep_alive = "9m"\n', encoding="utf-8"
    )
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    provider.generate(Request(prompt="p", model="file-local"))
    assert rec.calls[0][1]["keep_alive"] == -1


def test_t5_builtin_default_model_is_nonempty_and_kept(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    provider.generate(Request(prompt="p"))
    payload = rec.calls[0][1]
    assert isinstance(payload["model"], str)
    assert payload["model"]
    assert payload["keep_alive"] == -1


def test_t5_other_model_uses_keep_alive_default(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMINI_OLLAMA_MODEL", "local-default")
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    provider.generate(Request(prompt="p", model="another-model"))
    assert rec.calls[0][1]["keep_alive"] == "5m"


def test_t5_keep_alive_from_env(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMINI_OLLAMA_MODEL", "local-default")
    monkeypatch.setenv("MEMINI_OLLAMA_KEEP_ALIVE", "30s")
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    provider.generate(Request(prompt="p", model="another-model"))
    assert rec.calls[0][1]["keep_alive"] == "30s"


def test_t5_keep_alive_from_runtime_file(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (isolated / "runtime.toml").write_text(
        '[llm]\nollama_model = "file-local"\nkeep_alive = "9m"\n', encoding="utf-8"
    )
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    provider.generate(Request(prompt="p", model="another-model"))
    assert rec.calls[0][1]["keep_alive"] == "9m"


# ---------------------------------------------------------------- T6


def test_t6_fixed_decode_limits_every_request(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for request in (
        Request(prompt="a", model="m1", temperature=0.0),
        Request(prompt="b", model="m2", temperature=0.7, schema=SCHEMA),
        Request(prompt="c"),
    ):
        provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
        provider.generate(request)
        options = rec.calls[0][1]["options"]
        assert options == {
            "temperature": request.temperature,
            "num_ctx": 8192,
            "num_predict": 4096,
        }
        assert type(options["num_ctx"]) is int
        assert type(options["num_predict"]) is int


def test_t6_decode_limits_from_settings_cast_int(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMINI_OLLAMA_NUM_CTX", "16384")
    (isolated / "runtime.toml").write_text('[llm]\nnum_predict = "1024"\n', encoding="utf-8")
    provider, rec = _provider(Ollama, monkeypatch, {"response": "ok"})
    provider.generate(Request(prompt="p", model="m"))
    options = rec.calls[0][1]["options"]
    assert options["num_ctx"] == 16384
    assert options["num_predict"] == 1024
    assert type(options["num_ctx"]) is int
    assert type(options["num_predict"]) is int


# ---------------------------------------------------------------- T8


def test_t8_ollama_opens_no_connection_of_its_own(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    opened: list[str] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        opened.append("connection")
        raise AssertionError("generate opened its own connection")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse)
    monkeypatch.setattr(http.client.HTTPConnection, "request", refuse)
    monkeypatch.setattr(http.client.HTTPConnection, "connect", refuse)
    provider, rec = _provider(Ollama, monkeypatch, OLLAMA_REPLY)
    reply = provider.generate(Request(prompt="p", model="m"))
    assert opened == []
    assert len(rec.calls) == 1
    assert reply.text == "hello ollama"


def test_t8_ollama_error_text_verbatim(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server_text = "model 'ghost:7b' not found, try pulling it first (code=404)"
    provider, rec = _provider(Ollama, monkeypatch, {"error": server_text})
    with pytest.raises(RuntimeError) as info:
        provider.generate(Request(prompt="p", model="ghost:7b"))
    assert server_text in str(info.value)
    assert len(rec.calls) == 1


def test_t8_ollama_empty_error_is_not_an_error(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _ = _provider(Ollama, monkeypatch, {"error": "", "response": "fine"})
    assert provider.generate(Request(prompt="p", model="m")).text == "fine"
