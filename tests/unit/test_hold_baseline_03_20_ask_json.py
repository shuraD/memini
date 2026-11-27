"""Hidden acceptance tests for baseline-03-20: ask_json and aask_json.

Card lines T45, T46, T47 (and the shared-helper part of I55, Q4, T48, moved to their
callers' tickets). parse_json belongs to baseline-03-21 and is still a stub, so it is
faked here through its frozen signature.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from collections.abc import Mapping
from typing import Any

import pytest

from memini.infra.llm import json_reply
from memini.infra.llm.json_reply import JsonResult, aask_json, ask_json

SCHEMA: Mapping[str, Any] = {"type": "object"}
PROMPT = "Return the items as JSON."


class FakeParse:
    """Stands in for parse_json: maps a reply text to a JsonResult and records calls."""

    def __init__(self, table: dict[str, JsonResult]) -> None:
        self.table = table
        self.calls: list[tuple[str, Any, Any]] = []

    def __call__(
        self, text: str, schema: Mapping[str, Any] | None = None, *, key: str | None = None
    ) -> JsonResult:
        self.calls.append((text, schema, key))
        return self.table[text]


class Asker:
    """A model call that returns the given replies in order and records its prompts."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def call(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies[len(self.prompts) - 1]

    async def acall(self, prompt: str) -> str:
        await asyncio.sleep(0)
        return self.call(prompt)


def _fake(monkeypatch: pytest.MonkeyPatch, table: dict[str, JsonResult]) -> FakeParse:
    fake = FakeParse(table)
    monkeypatch.setattr(json_reply, "parse_json", fake)
    return fake


BOTH_FAIL = {
    "bad-1": JsonResult(value=None, errors=["e1"]),
    "bad-2": JsonResult(value=None, errors=["e2"]),
}
REPAIRED = {
    "bad-1": JsonResult(value=None, errors=["e1"]),
    "good": JsonResult(value={"items": [1, 2]}, errors=[]),
}


def _run(mode: str, asker: Asker, **kwargs: Any) -> JsonResult:
    if mode == "sync":
        return ask_json(asker.call, PROMPT, SCHEMA, **kwargs)
    return asyncio.run(aask_json(asker.acall, PROMPT, SCHEMA, **kwargs))


MODES = ["sync", "async"]


# --- T45: one corrective re-ask, then a clear failure ---------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_t45_still_invalid_reask_once_then_fail(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, BOTH_FAIL)
    asker = Asker(["bad-1", "bad-2", "never-asked"])
    result = _run(mode, asker)
    assert len(asker.prompts) == 2
    assert asker.prompts[0] == PROMPT
    corrective = asker.prompts[1]
    assert corrective != PROMPT
    assert PROMPT in corrective
    assert "e1" in corrective
    assert result.value is None
    assert result.errors
    assert "e1" in result.errors and "e2" in result.errors
    assert result.errors.index("e1") < result.errors.index("e2")


@pytest.mark.parametrize("mode", MODES)
def test_t45_corrective_reply_that_parses_is_used(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, REPAIRED)
    asker = Asker(["bad-1", "good", "never-asked"])
    result = _run(mode, asker)
    assert len(asker.prompts) == 2
    assert result.value == {"items": [1, 2]}


def test_t45_sync_ask_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, BOTH_FAIL)
    calls: list[str] = []

    def boom(prompt: str) -> str:
        calls.append(prompt)
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError, match="model down"):
        ask_json(boom, PROMPT, SCHEMA)
    assert calls == [PROMPT]
    assert fake.calls == []


def test_t45_async_ask_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, BOTH_FAIL)
    calls: list[str] = []

    async def boom(prompt: str) -> str:
        calls.append(prompt)
        raise RuntimeError("model down")

    with pytest.raises(RuntimeError, match="model down"):
        asyncio.run(aask_json(boom, PROMPT, SCHEMA))
    assert calls == [PROMPT]
    assert fake.calls == []


# --- T46: the result reports how it was obtained, never an invented value -------------


@pytest.mark.parametrize("mode", MODES)
def test_t46_first_usable_reply_returned_unchanged(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake(monkeypatch, {"partial": JsonResult(value=[{"a": 1}], errors=["partial"])})
    asker = Asker(["partial", "never-asked"])
    result = _run(mode, asker)
    assert len(asker.prompts) == 1
    assert result.value == [{"a": 1}]
    assert result.errors == ["partial"]


@pytest.mark.parametrize("mode", MODES)
def test_t46_reasked_value_reports_first_errors(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, REPAIRED)
    result = _run(mode, Asker(["bad-1", "good"]))
    assert result.value == {"items": [1, 2]}
    assert result.errors[:1] == ["e1"]


@pytest.mark.parametrize("mode", MODES)
def test_t46_failure_holds_no_invented_value(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, BOTH_FAIL)
    result = _run(mode, Asker(["bad-1", "bad-2"]))
    assert isinstance(result, JsonResult)
    assert result.value is None
    # T46: JsonResult keeps exactly the fields value and errors.
    assert [f.name for f in dataclasses.fields(result)] == ["value", "errors"]


# --- T47: any caller's model call, sync or async ---------------------------------------


def test_t47_sync_lambda_partial_and_method(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, {"ok": JsonResult(value={"x": 1}, errors=[])})
    seen: list[str] = []

    def model(prefix: str, prompt: str) -> str:
        seen.append(prefix + prompt)
        return "ok"

    asker = Asker(["ok"])
    for ask in (lambda p: "ok", functools.partial(model, "p:"), asker.call):
        result = ask_json(ask, PROMPT, SCHEMA, key="items")
        assert result.value == {"x": 1}
        assert result.errors == []
    assert seen == ["p:" + PROMPT]
    assert asker.prompts == [PROMPT]
    assert fake.calls == [("ok", SCHEMA, "items")] * 3


def test_t47_async_function_and_bound_method(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake(monkeypatch, REPAIRED)

    replies = iter(["bad-1", "good"])

    async def model(prompt: str) -> str:
        await asyncio.sleep(0)
        return next(replies)

    first = asyncio.run(aask_json(model, PROMPT, SCHEMA, key="k"))
    second = asyncio.run(aask_json(Asker(["bad-1", "good"]).acall, PROMPT, SCHEMA, key="k"))
    assert first.value == second.value == {"items": [1, 2]}
    assert first.errors == second.errors
    assert [c[2] for c in fake.calls] == ["k"] * 4


def test_t47_sync_and_async_give_same_results(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, BOTH_FAIL)
    sync_result = _run("sync", Asker(["bad-1", "bad-2"]))
    async_result = _run("async", Asker(["bad-1", "bad-2"]))
    assert sync_result == async_result


# --- I55, Q4, T48: moved to their callers' tickets; shared helper part only -----------


@pytest.mark.parametrize("mode", MODES)
def test_i55_salvaged_partial_value_kept_without_reask(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # I55: an unusable reply is re-asked; a salvaged partial value is kept as is.
    _fake(monkeypatch, {"cut": JsonResult(value=[1, 2], errors=["truncated"])})
    asker = Asker(["cut", "never-asked"])
    result = _run(mode, asker)
    assert len(asker.prompts) == 1
    assert result.value == [1, 2]


@pytest.mark.parametrize("mode", MODES)
def test_q4_bad_replies_return_result_not_exception(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Q4: a classifier survives bad replies because the helper returns, not raises.
    _fake(monkeypatch, BOTH_FAIL)
    result = _run(mode, Asker(["bad-1", "bad-2"]))
    assert result.value is None
    assert result.errors


@pytest.mark.parametrize("mode", MODES)
def test_t48_key_and_schema_passed_on_every_attempt(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T48: a guard caller's key goes through the same shared helper on every attempt.
    fake = _fake(monkeypatch, BOTH_FAIL)
    _run(mode, Asker(["bad-1", "bad-2"]), key="verdicts")
    assert fake.calls == [("bad-1", SCHEMA, "verdicts"), ("bad-2", SCHEMA, "verdicts")]
