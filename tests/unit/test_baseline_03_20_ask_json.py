"""Acceptance tests for baseline-03-20: ask_json / aask_json (card lines T45, T46, T47).

parse_json belongs to another ticket (baseline-03-21, still a stub), so it is faked here
through its frozen signature, as the module attribute json_reply.parse_json.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from typing import Any

import pytest

from memini.infra.llm import json_reply
from memini.infra.llm.json_reply import JsonResult, aask_json, ask_json

SCHEMA: dict[str, Any] = {"type": "object", "properties": {"name": {"type": "string"}}}
PROMPT = "Return the entities of this text as JSON."


class FakeParse:
    """Maps a reply text to a JsonResult and records every call."""

    def __init__(self, table: dict[str, JsonResult]) -> None:
        self.table = table
        self.calls: list[tuple[str, Any, Any]] = []

    def __call__(self, text: str, schema: Any = None, *, key: str | None = None) -> JsonResult:
        self.calls.append((text, schema, key))
        return self.table[text]


class Asker:
    """A model call that returns the given replies in order and records the prompts."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies[len(self.prompts) - 1]

    def method(self, prompt: str) -> str:
        return self(prompt)

    async def amethod(self, prompt: str) -> str:
        return self(prompt)


def _install(monkeypatch: pytest.MonkeyPatch, table: dict[str, JsonResult]) -> FakeParse:
    fake = FakeParse(table)
    monkeypatch.setattr(json_reply, "parse_json", fake)
    return fake


def _run(mode: str, asker: Asker, **kw: Any) -> JsonResult:
    if mode == "sync":
        return ask_json(asker, PROMPT, SCHEMA, **kw)

    async def ask(prompt: str) -> str:
        return asker(prompt)

    return asyncio.run(aask_json(ask, PROMPT, SCHEMA, **kw))


MODES = ["sync", "async"]


# --- T45 -------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_both_attempts_fail_gives_one_reask_then_clear_failure(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _install(
        monkeypatch,
        {"bad1": JsonResult(None, ["e1"]), "bad2": JsonResult(None, ["e2"])},
    )
    asker = Asker("bad1", "bad2")
    result = _run(mode, asker)
    assert len(asker.prompts) == 2
    assert asker.prompts[0] == PROMPT
    second = asker.prompts[1]
    assert second != PROMPT
    assert PROMPT in second
    assert "e1" in second
    assert result.value is None
    assert result.errors
    assert "e1" in result.errors and "e2" in result.errors
    assert result.errors.index("e1") < result.errors.index("e2")
    assert result.errors[:2] == ["e1", "e2"]


@pytest.mark.parametrize("mode", MODES)
def test_corrective_prompt_holds_every_first_error(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    errs = ["no JSON object found", "missing field name", "trailing text"]
    _install(monkeypatch, {"bad1": JsonResult(None, errs), "bad2": JsonResult(None, ["x"])})
    asker = Asker("bad1", "bad2")
    result = _run(mode, asker)
    assert len(asker.prompts) == 2
    for err in errs:
        assert err in asker.prompts[1]
    assert PROMPT in asker.prompts[1]
    assert result.value is None
    assert result.errors[:4] == [*errs, "x"]


@pytest.mark.parametrize("mode", MODES)
def test_reask_value_is_returned(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    value = {"name": "Ada"}
    _install(
        monkeypatch,
        {"bad": JsonResult(None, ["e1"]), "good": JsonResult(value, ["late"])},
    )
    asker = Asker("bad", "good")
    result = _run(mode, asker)
    assert len(asker.prompts) == 2
    assert result.value == value
    assert result.errors == ["e1", "late"]


def test_ask_exception_propagates_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, {})
    boom = RuntimeError("model down")
    calls: list[str] = []

    def ask(prompt: str) -> str:
        calls.append(prompt)
        raise boom

    with pytest.raises(RuntimeError) as info:
        ask_json(ask, PROMPT, SCHEMA)
    assert info.value is boom
    assert calls == [PROMPT]
    assert fake.calls == []


def test_ask_exception_propagates_async(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, {})
    boom = ValueError("model down")
    calls: list[str] = []

    async def ask(prompt: str) -> str:
        calls.append(prompt)
        raise boom

    with pytest.raises(ValueError) as info:
        asyncio.run(aask_json(ask, PROMPT, SCHEMA))
    assert info.value is boom
    assert calls == [PROMPT]
    assert fake.calls == []


@pytest.mark.parametrize("mode", MODES)
def test_exception_on_reask_propagates(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _install(monkeypatch, {"bad": JsonResult(None, ["e1"])})
    boom = KeyError("second call fails")
    prompts: list[str] = []

    def sync_ask(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return "bad"
        raise boom

    async def async_ask(prompt: str) -> str:
        return sync_ask(prompt)

    with pytest.raises(KeyError) as info:
        if mode == "sync":
            ask_json(sync_ask, PROMPT, SCHEMA)
        else:
            asyncio.run(aask_json(async_ask, PROMPT, SCHEMA))
    assert info.value is boom
    assert len(prompts) == 2


# --- T46 -------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_first_value_returned_unchanged_without_reask(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    value = [{"name": "Ada"}]
    _install(monkeypatch, {"ok": JsonResult(value, ["partial"])})
    asker = Asker("ok")
    result = _run(mode, asker)
    assert asker.prompts == [PROMPT]
    assert result.value == value
    assert result.errors == ["partial"]


@pytest.mark.parametrize("mode", MODES)
def test_falsy_parsed_value_is_kept_without_reask(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _install(monkeypatch, {"empty": JsonResult([], [])})
    asker = Asker("empty")
    result = _run(mode, asker)
    assert asker.prompts == [PROMPT]
    assert result.value == []
    assert result.errors == []


@pytest.mark.parametrize("mode", MODES)
def test_salvaged_partial_value_kept_without_reask(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    salvaged = [{"name": "Ada"}, {"name": "Bob"}]
    _install(monkeypatch, {"truncated": JsonResult(salvaged, ["salvaged 2 items"])})
    asker = Asker("truncated")
    result = _run(mode, asker)
    assert len(asker.prompts) == 1
    assert result.value == salvaged
    assert result.errors == ["salvaged 2 items"]


@pytest.mark.parametrize("mode", MODES)
def test_both_fail_returns_none_not_invented(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _install(monkeypatch, {"a": JsonResult(None, ["e1"]), "b": JsonResult(None, ["e2"])})
    result = _run(mode, Asker("a", "b"))
    assert isinstance(result, JsonResult)
    assert result.value is None
    assert result.value != []
    assert result.value != {}


@pytest.mark.parametrize("mode", MODES)
def test_both_fail_with_no_errors_still_reports_failure(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    _install(monkeypatch, {"a": JsonResult(None, []), "b": JsonResult(None, [])})
    asker = Asker("a", "b")
    result = _run(mode, asker)
    assert len(asker.prompts) == 2
    assert asker.prompts[1] != PROMPT
    assert PROMPT in asker.prompts[1]
    assert result.value is None
    assert len(result.errors) >= 1
    assert all(isinstance(e, str) for e in result.errors)


def test_json_result_fields_are_exactly_value_and_errors() -> None:
    names = [f.name for f in dataclasses.fields(JsonResult)]
    assert names == ["value", "errors"]
    assert JsonResult(None).errors == []


# --- T47 -------------------------------------------------------------------------------


def test_sync_lambda(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, {"r": JsonResult({"a": 1}, [])})
    seen: list[str] = []
    result = ask_json(lambda p: seen.append(p) or "r", PROMPT, SCHEMA, key="items")
    assert result.value == {"a": 1}
    assert seen == [PROMPT]
    assert fake.calls == [("r", SCHEMA, "items")]


def test_sync_bound_method(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, {"bad": JsonResult(None, ["e1"]), "ok": JsonResult(5, [])})
    asker = Asker("bad", "ok")
    result = ask_json(asker.method, PROMPT, SCHEMA, key="k")
    assert result.value == 5
    assert result.errors == ["e1"]
    assert len(asker.prompts) == 2
    assert [c[1] for c in fake.calls] == [SCHEMA, SCHEMA]
    assert [c[2] for c in fake.calls] == ["k", "k"]


def test_sync_functools_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install(monkeypatch, {"r-x": JsonResult(["v"], [])})
    seen: list[tuple[str, str]] = []

    def model(suffix: str, prompt: str) -> str:
        seen.append((suffix, prompt))
        return "r-" + suffix

    result = ask_json(functools.partial(model, "x"), PROMPT, SCHEMA)
    assert result.value == ["v"]
    assert seen == [("x", PROMPT)]
    assert fake.calls == [("r-x", SCHEMA, None)]


def test_async_bound_method(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, {"bad": JsonResult(None, ["e1"]), "ok": JsonResult({"n": 2}, [])})
    asker = Asker("bad", "ok")
    result = asyncio.run(aask_json(asker.amethod, PROMPT, SCHEMA, key="k"))
    assert result.value == {"n": 2}
    assert result.errors == ["e1"]
    assert len(asker.prompts) == 2
    assert asker.prompts[1] != PROMPT and PROMPT in asker.prompts[1]


def test_async_and_sync_give_same_results(monkeypatch: pytest.MonkeyPatch) -> None:
    table = {"bad": JsonResult(None, ["e1"]), "bad2": JsonResult(None, ["e2"])}
    _install(monkeypatch, table)
    sync_asker, async_asker = Asker("bad", "bad2"), Asker("bad", "bad2")
    sync_result = ask_json(sync_asker, PROMPT, SCHEMA, key="k")
    async_result = asyncio.run(aask_json(async_asker.amethod, PROMPT, SCHEMA, key="k"))
    assert sync_result == async_result
    assert sync_asker.prompts == async_asker.prompts


# --- T48 (shared helper part): key passed through on every attempt ----------------------


@pytest.mark.parametrize("mode", MODES)
def test_schema_and_key_passed_to_every_parse(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    fake = _install(monkeypatch, {"a": JsonResult(None, ["e1"]), "b": JsonResult(None, ["e2"])})
    _run(mode, Asker("a", "b"), key="verdicts")
    assert [c[0] for c in fake.calls] == ["a", "b"]
    assert all(c[1] is SCHEMA for c in fake.calls)
    assert [c[2] for c in fake.calls] == ["verdicts", "verdicts"]


@pytest.mark.parametrize("mode", MODES)
def test_key_defaults_to_none(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    fake = _install(monkeypatch, {"a": JsonResult(1, [])})
    _run(mode, Asker("a"))
    assert fake.calls == [("a", SCHEMA, None)]


# --- Q4 (shared helper part): bad replies return, never raise --------------------------


@pytest.mark.parametrize("mode", MODES)
def test_bad_replies_return_result_for_fallback(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _install(
        monkeypatch,
        {"???": JsonResult(None, ["not JSON"]), "still ???": JsonResult(None, ["not JSON"])},
    )
    asker = Asker("???", "still ???")
    result = _run(mode, asker)
    assert result.value is None
    assert result.errors[:2] == ["not JSON", "not JSON"]
    assert len(asker.prompts) == 2
