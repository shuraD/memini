"""baseline-03-25 (re-cut) hidden acceptance: the three provider generate methods.

OpenAICompatible, Gemini and Ollama turn a Request into their protocol payload, post it once
through ``self.post`` and parse the decoded reply into a Reply. Card lines T26, T33, T34, T51,
T5, T6, T7, T8; AC1-AC11 and done of the re-cut.

``Provider.post`` (baseline-01-07) is still a stub, so a recording fake stands in for it through
its frozen signature (AC8). ``runtime.setting`` (baseline-01-08) is built, so the real one runs,
wrapped only to record its calls; its config dir is a fresh tmp dir. The extract end-to-end
test stays out of this ticket (AC9).
"""

from __future__ import annotations

import copy
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from memini.infra import runtime
from memini.infra.llm import providers
from memini.infra.llm.providers import Gemini, Ollama, OpenAICompatible, Provider, Reply, Request

ENV_NAMES = (
    "MEMINI_OPENAI_MODEL",
    "MEMINI_GEMINI_MODEL",
    "MEMINI_OLLAMA_MODEL",
    "MEMINI_OLLAMA_KEEP_ALIVE",
    "MEMINI_OLLAMA_NUM_CTX",
    "MEMINI_OLLAMA_NUM_PREDICT",
    "GEMINI_API_KEY",
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"qqtitle": {"type": "string"}, "qqsize": {"type": "integer"}},
    "required": ["qqtitle"],
}


class Recorder:
    """A fake ``post``: records each call and returns a copy of the canned decoded reply."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def __call__(self, path: str, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        self.calls.append((path, copy.deepcopy(payload), kwargs))
        return copy.deepcopy(self.reply)


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty config dir, no provider env vars."""
    monkeypatch.setenv("MEMINI_CONFIG_DIR", str(tmp_path))
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture
def calls(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Record every runtime.setting call while delegating to the real function."""
    real = runtime.setting
    seen: list[tuple[Any, ...]] = []

    def recording(section: str, key: str, env: str | None, default: Any, cast: Any = str) -> Any:
        seen.append((section, key, env, default))
        return real(section, key, env, default, cast)

    monkeypatch.setattr(runtime, "setting", recording)
    monkeypatch.setattr(providers, "setting", recording, raising=False)
    return seen


def make(cls: type[Provider], reply: dict[str, Any]) -> tuple[Any, Recorder]:
    inst = cls.__new__(cls)
    rec = Recorder(reply)
    inst.post = rec
    return inst, rec


def openai_reply(text: str = "openai says", **extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}], **extra}


def gemini_reply(parts: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {"candidates": [{"content": {"role": "model", "parts": parts}}], **extra}


def ollama_reply(text: str = "ollama says", **extra: Any) -> dict[str, Any]:
    return {"response": text, "done": True, **extra}


# ------------------------------------------------------------- T26 / AC6: three protocols


def test_t26_three_kinds_are_provider_subclasses() -> None:
    for cls in (OpenAICompatible, Gemini, Ollama):
        assert issubclass(cls, Provider)


def test_t26_openai_posts_once_and_parses(calls: list[Any]) -> None:
    inst, rec = make(OpenAICompatible, openai_reply("the reply", usage={"total_tokens": 9}))
    reply = inst.generate(Request(prompt="hi", model="m-oa", temperature=0.25, timeout=7.5))
    assert len(rec.calls) == 1
    path, payload, kwargs = rec.calls[0]
    assert path.endswith("chat/completions")
    assert kwargs == {"timeout": 7.5}
    assert payload == {
        "model": "m-oa",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.25,
    }
    assert isinstance(reply, Reply)
    assert (reply.text, reply.model, reply.usage) == ("the reply", "m-oa", {"total_tokens": 9})


def test_t26_openai_served_model_wins_usage_defaults_empty(calls: list[Any]) -> None:
    inst, _ = make(OpenAICompatible, openai_reply("x", model="m-served"))
    reply = inst.generate(Request(prompt="p", model="m-asked"))
    assert reply.model == "m-served"
    assert reply.usage == {}


def test_t26_openai_default_model_from_env(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMINI_OPENAI_MODEL", "oa-env-model")
    inst, rec = make(OpenAICompatible, openai_reply())
    reply = inst.generate(Request(prompt="p"))
    assert rec.calls[0][1]["model"] == "oa-env-model"
    assert reply.model == "oa-env-model"
    assert ("llm", "openai_model", "MEMINI_OPENAI_MODEL") in {c[:3] for c in calls}


def test_t26_gemini_posts_once_and_parses(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    inst, rec = make(Gemini, gemini_reply([{"text": "gem"}], usageMetadata={"n": 4}))
    reply = inst.generate(Request(prompt="ask", model="m-gm", temperature=0.5, timeout=3.0))
    assert len(rec.calls) == 1
    path, payload, kwargs = rec.calls[0]
    assert path.endswith("models/m-gm:generateContent?key=test-key")
    assert kwargs == {"timeout": 3.0}
    assert payload == {
        "contents": [{"role": "user", "parts": [{"text": "ask"}]}],
        "generationConfig": {"temperature": 0.5},
    }
    assert (reply.text, reply.model, reply.usage) == ("gem", "m-gm", {"n": 4})
    assert all(c[0] == "llm" for c in calls)


def test_t26_gemini_default_model_from_runtime_file(
    calls: list[Any], cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (cfg / "runtime.toml").write_text('[llm]\ngemini_model = "gm-file-model"\n')
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    inst, rec = make(Gemini, gemini_reply([{"text": "t"}]))
    reply = inst.generate(Request(prompt="p"))
    assert rec.calls[0][0].endswith("models/gm-file-model:generateContent?key=test-key")
    assert reply.model == "gm-file-model"
    assert reply.usage == {}
    assert ("llm", "gemini_model", "MEMINI_GEMINI_MODEL") in {c[:3] for c in calls}


def test_t26_ollama_posts_once_and_parses(calls: list[Any]) -> None:
    inst, rec = make(Ollama, ollama_reply("local", prompt_eval_count=12, eval_count=6))
    reply = inst.generate(Request(prompt="q", model="m-not-default", temperature=0.7, timeout=20))
    assert len(rec.calls) == 1
    path, payload, kwargs = rec.calls[0]
    assert path.endswith("api/generate")
    assert kwargs == {"timeout": 20}
    assert payload == {
        "model": "m-not-default",
        "prompt": "q",
        "stream": False,
        "keep_alive": "5m",
        "options": {"temperature": 0.7, "num_ctx": 8192, "num_predict": 4096},
    }
    assert reply.text == "local"
    assert reply.model == "m-not-default"
    assert reply.usage == {"prompt_eval_count": 12, "eval_count": 6}
    assert all(c[0] == "llm" for c in calls)


def test_t26_ollama_usage_only_present_counts_and_served_model(calls: list[Any]) -> None:
    inst, _ = make(Ollama, ollama_reply("t", eval_count=3, model="m-served", done_reason="stop"))
    reply = inst.generate(Request(prompt="p", model="m-asked"))
    assert reply.usage == {"eval_count": 3}
    assert reply.model == "m-served"


def test_t26_timeout_none_reaches_post(calls: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    for cls, canned in (
        (OpenAICompatible, openai_reply()),
        (Gemini, gemini_reply([{"text": "t"}])),
        (Ollama, ollama_reply()),
    ):
        inst, rec = make(cls, canned)
        inst.generate(Request(prompt="p", model="m"))
        assert len(rec.calls) == 1
        assert rec.calls[0][2] == {"timeout": None}


# ------------------------------------------------------------- T33 / T7: JSON mode, schema


def test_t33_openai_json_mode_without_schema(calls: list[Any]) -> None:
    inst, rec = make(OpenAICompatible, openai_reply('{"qqtitle": "a"}'))
    inst.generate(Request(prompt="p", model="m", schema=SCHEMA))
    payload = rec.calls[0][1]
    assert payload["response_format"] == {"type": "json_object"}
    assert "qqtitle" not in repr(payload)
    assert "qqsize" not in repr(payload)


def test_t33_gemini_json_mime_without_schema(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    inst, rec = make(Gemini, gemini_reply([{"text": "{}"}]))
    inst.generate(Request(prompt="p", model="m", schema=SCHEMA))
    path, payload, _ = rec.calls[0]
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseSchema" not in payload["generationConfig"]
    assert "qqtitle" not in repr(payload)
    assert "qqtitle" not in path


def test_t33_t7_ollama_receives_schema_unchanged(calls: list[Any]) -> None:
    schema = copy.deepcopy(SCHEMA)
    inst, rec = make(Ollama, ollama_reply("{}"))
    inst.generate(Request(prompt="p", model="m", schema=schema))
    assert rec.calls[0][1]["format"] == SCHEMA
    assert schema == SCHEMA


def test_t33_no_schema_no_json_keys(calls: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    inst, rec = make(OpenAICompatible, openai_reply())
    inst.generate(Request(prompt="p", model="m"))
    assert "response_format" not in rec.calls[0][1]
    inst, rec = make(Gemini, gemini_reply([{"text": "t"}]))
    inst.generate(Request(prompt="p", model="m"))
    assert "responseMimeType" not in rec.calls[0][1]["generationConfig"]
    inst, rec = make(Ollama, ollama_reply())
    inst.generate(Request(prompt="p", model="m"))
    assert "format" not in rec.calls[0][1]


# ------------------------------------------------------------- T34: Gemini thought parts


def test_t34_gemini_thought_parts_dropped(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    parts = [
        {"text": "REASONING-A", "thought": True},
        {"text": "Good "},
        {"text": "day", "thought": False},
        {"text": "REASONING-B", "thought": True},
        {"text": "."},
    ]
    inst, _ = make(Gemini, gemini_reply(parts))
    reply = inst.generate(Request(prompt="p", model="m"))
    assert reply.text == "Good day."


# ------------------------------------------------------------- T51: key only for Gemini


@pytest.mark.parametrize("value", [None, ""])
def test_t51_gemini_without_key_raises_before_post(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("GEMINI_API_KEY", value)
    inst, rec = make(Gemini, gemini_reply([{"text": "t"}]))
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        inst.generate(Request(prompt="p", model="m"))
    assert rec.calls == []


def test_t51_other_backends_need_no_gemini_key(calls: list[Any]) -> None:
    inst, rec = make(OpenAICompatible, openai_reply("ok-1"))
    assert inst.generate(Request(prompt="p", model="m")).text == "ok-1"
    assert len(rec.calls) == 1
    inst, rec = make(Ollama, ollama_reply("ok-2"))
    assert inst.generate(Request(prompt="p", model="m")).text == "ok-2"
    assert len(rec.calls) == 1


# ------------------------------------------------------------- T5: keep_alive


def test_t5_default_local_model_stays_loaded(calls: list[Any]) -> None:
    inst, rec = make(Ollama, ollama_reply())
    inst.generate(Request(prompt="p"))
    first = rec.calls[0][1]
    default_model = first["model"]
    assert isinstance(default_model, str) and default_model
    assert first["keep_alive"] == -1 and type(first["keep_alive"]) is int
    inst.generate(Request(prompt="p", model=default_model))
    assert rec.calls[1][1]["keep_alive"] == -1
    inst.generate(Request(prompt="p", model=default_model + "-other"))
    assert rec.calls[2][1]["keep_alive"] == "5m"
    keys = {c[:3] for c in calls}
    assert ("llm", "ollama_model", "MEMINI_OLLAMA_MODEL") in keys
    assert ("llm", "keep_alive", "MEMINI_OLLAMA_KEEP_ALIVE") in keys


def test_t5_default_model_and_idle_window_from_settings(
    calls: list[Any], cfg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (cfg / "runtime.toml").write_text('[llm]\nkeep_alive = "90s"\n')
    monkeypatch.setenv("MEMINI_OLLAMA_MODEL", "local-env-model")
    inst, rec = make(Ollama, ollama_reply())
    inst.generate(Request(prompt="p"))
    inst.generate(Request(prompt="p", model="local-env-model"))
    inst.generate(Request(prompt="p", model="some-other-model"))
    assert rec.calls[0][1]["model"] == "local-env-model"
    assert [c[1]["keep_alive"] for c in rec.calls] == [-1, -1, "90s"]


# ------------------------------------------------------------- T6: fixed decode limits


def test_t6_fixed_decode_limits_every_request(calls: list[Any]) -> None:
    inst, rec = make(Ollama, ollama_reply())
    inst.generate(Request(prompt="one", model="m1", temperature=0.1))
    inst.generate(Request(prompt="two, much longer prompt text", model="m2", temperature=0.9))
    opts = [c[1]["options"] for c in rec.calls]
    assert opts == [
        {"temperature": 0.1, "num_ctx": 8192, "num_predict": 4096},
        {"temperature": 0.9, "num_ctx": 8192, "num_predict": 4096},
    ]
    for o in opts:
        assert type(o["num_ctx"]) is int and type(o["num_predict"]) is int
    keys = {c[:3] for c in calls}
    assert ("llm", "num_ctx", "MEMINI_OLLAMA_NUM_CTX") in keys
    assert ("llm", "num_predict", "MEMINI_OLLAMA_NUM_PREDICT") in keys


def test_t6_decode_limits_cast_to_int_from_env(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMINI_OLLAMA_NUM_CTX", "2048")
    monkeypatch.setenv("MEMINI_OLLAMA_NUM_PREDICT", "512")
    inst, rec = make(Ollama, ollama_reply())
    inst.generate(Request(prompt="p", model="m"))
    opts = rec.calls[0][1]["options"]
    assert opts["num_ctx"] == 2048 and type(opts["num_ctx"]) is int
    assert opts["num_predict"] == 512 and type(opts["num_predict"]) is int


# ------------------------------------------------------------- T8: own post, error text


def test_t8_ollama_only_through_post_despite_proxy(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.invalid:3128")
    opened: list[Any] = []

    def refuse(*args: Any, **kwargs: Any) -> Any:
        opened.append(args)
        raise AssertionError("generate opened its own connection")

    inst, rec = make(Ollama, ollama_reply("via post"))
    with monkeypatch.context() as m:
        m.setattr(urllib.request, "urlopen", refuse)
        m.setattr(urllib.request, "build_opener", refuse)
        m.setattr(urllib.request.OpenerDirector, "open", refuse)
        reply = inst.generate(Request(prompt="p", model="m"))
    assert opened == []
    assert len(rec.calls) == 1
    assert reply.text == "via post"


def test_t8_ollama_error_keeps_server_text(calls: list[Any]) -> None:
    text = "model 'qq-absent:3b' not found, try pulling it first"
    inst, rec = make(Ollama, {"error": text})
    with pytest.raises(RuntimeError) as info:
        inst.generate(Request(prompt="p", model="qq-absent:3b"))
    assert text in str(info.value)
    assert len(rec.calls) == 1


# ------------------------------------------------------------- AC1-AC11, done


def test_ac_recut_scope_and_callee_contract(
    calls: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC1, AC2: these methods are the callees reached from memini.cli:extract (via
    ProviderChain.generate), ordered after that path's slice; the reachability gate checks the
    path itself. AC3, AC8: only post (a stub of another ticket) is faked, via its frozen
    signature. AC4, AC11: Request and Reply keep their frozen shapes.
    AC5, AC6, AC7: every card line T26, T33, T34, T51, T5, T6, T7, T8 has a test above.
    AC9: no end-to-end test here. AC10, done: all three generate methods work.
    """
    assert Request(prompt="p").model is None and Request(prompt="p").tag == ""
    assert Reply(text="t").usage == {} and Reply(text="t").model == ""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    texts = []
    for cls, canned in (
        (OpenAICompatible, openai_reply("a")),
        (Gemini, gemini_reply([{"text": "b"}])),
        (Ollama, ollama_reply("c")),
    ):
        inst, _ = make(cls, canned)
        texts.append(inst.generate(Request(prompt="p", model="m")).text)
    assert texts == ["a", "b", "c"]
