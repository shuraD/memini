"""Acceptance tests for baseline-17-05: classify_by_keywords (card lines Q5, Q57)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

import memini.infra.llm.client as llm_client
from memini.core.query import engine
from memini.core.query.engine import classify_by_keywords
from memini.infra.llm import json_reply

VOCAB: dict[str, list[str]] = {
    "mode:global": ["overview", "architecture", "big picture"],
    "mode:local": ["function", "where is"],
    "style:summary": ["summary", "summarize"],
    "style:list": ["list", "enumerate"],
    "k:50": ["all", "every"],
    "k:10": ["top", "few"],
    "prompt:count": ["how many"],
    "prompt:explain": ["why", "explain"],
    "Service": ["Billing", "Auth Gateway"],
    "Team": ["Platform"],
}


def _forbid_llm(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def _make(name: str) -> Any:
        def _boom(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"LLM call {name} during keyword classification")

        return _boom

    def _make_async(name: str) -> Any:
        async def _boom(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"LLM call {name} during keyword classification")

        return _boom

    monkeypatch.setattr(llm_client, "generate", _make("generate"))
    monkeypatch.setattr(json_reply, "ask_json", _make("ask_json"))
    monkeypatch.setattr(json_reply, "aask_json", _make_async("aask_json"))
    for name in ("generate", "ask_json"):
        monkeypatch.setattr(engine, name, _make(name), raising=False)
    monkeypatch.setattr(engine, "aask_json", _make_async("aask_json"), raising=False)
    return calls


def test_q5_mode_style_k_from_keywords_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _forbid_llm(monkeypatch)
    vocab = {
        "mode:global": ["overview", "architecture"],
        "mode:local": ["function"],
        "style:summary": ["summary"],
        "style:list": ["list"],
        "k:50": ["all"],
        "k:10": ["top"],
    }
    result = classify_by_keywords("Give me a summary overview of all modules", vocab)
    assert calls == []
    assert result["classifier"] == "keywords"
    assert result["mode"] == "global"
    assert result["style"] == "summary"
    assert result["k"] == 50
    assert isinstance(result["k"], int)
    assert result["kinds"] == []
    assert result["keywords"] == ["all", "overview", "summary"]
    assert set(result) == {"classifier", "mode", "style", "k", "kinds", "keywords"}


def test_q5_non_digit_value_stays_string() -> None:
    result = classify_by_keywords("show the top items", {"k:many": ["top"], "k:5": ["few"]})
    assert result["k"] == "many"


def test_q5_case_insensitive() -> None:
    result = classify_by_keywords("Summary please", {"style:summary": ["summary"]})
    assert result["style"] == "summary"
    result = classify_by_keywords("give a summary please", {"style:summary": ["SUMMARY"]})
    assert result["style"] == "summary"
    assert result["keywords"] == ["SUMMARY"]


def test_q5_whole_words_only() -> None:
    result = classify_by_keywords("summarise the code", {"style:sum": ["sum"]})
    assert result["style"] is None
    assert result["keywords"] == []
    result = classify_by_keywords("what is the sum, total?", {"style:sum": ["sum"]})
    assert result["style"] == "sum"


def test_q5_multi_word_phrase_needs_consecutive_tokens() -> None:
    vocab = {"prompt:count": ["how many"]}
    assert classify_by_keywords("How many services exist?", vocab)["prompt"] == "count"
    assert classify_by_keywords("how,   MANY services exist?", vocab)["prompt"] == "count"
    assert classify_by_keywords("how do so many services exist?", vocab)["prompt"] is None
    assert classify_by_keywords("many how", vocab)["prompt"] is None


def test_q5_keyword_without_token_never_matches() -> None:
    vocab = {"mode:a": ["", "   ", "!!"], "mode:b": ["x"]}
    result = classify_by_keywords("!! what   is this", vocab)
    assert result["mode"] is None
    assert result["keywords"] == []


def test_q5_more_distinct_matched_keywords_wins() -> None:
    vocab = {
        "mode:local": ["function"],
        "mode:global": ["overview", "architecture"],
    }
    result = classify_by_keywords("function overview of the architecture", vocab)
    assert result["mode"] == "global"


def test_q5_distinct_keywords_counted_once() -> None:
    vocab = {
        "mode:local": ["function", "class"],
        "mode:global": ["overview"],
    }
    # "overview" appears three times but is one distinct keyword; local has two.
    result = classify_by_keywords("overview overview overview function class", vocab)
    assert result["mode"] == "local"


def test_q5_tie_goes_to_earlier_category() -> None:
    q = "function overview"
    first = classify_by_keywords(q, {"mode:local": ["function"], "mode:global": ["overview"]})
    assert first["mode"] == "local"
    second = classify_by_keywords(q, {"mode:global": ["overview"], "mode:local": ["function"]})
    assert second["mode"] == "global"


def test_q5_no_match_gives_none_and_absent_field_is_absent() -> None:
    vocab = {"mode:global": ["overview"], "style:list": ["list"]}
    result = classify_by_keywords("what does it do", vocab)
    assert result["mode"] is None
    assert result["style"] is None
    assert "k" not in result
    assert "prompt" not in result
    assert result["kinds"] == []
    assert result["keywords"] == []
    assert result["classifier"] == "keywords"


def test_q5_empty_question() -> None:
    result = classify_by_keywords("", VOCAB)
    assert result["classifier"] == "keywords"
    for field in ("mode", "style", "k", "prompt"):
        assert result[field] is None
    assert result["kinds"] == []
    assert result["keywords"] == []
    assert set(result) == {"classifier", "mode", "style", "k", "prompt", "kinds", "keywords"}


def test_q5_empty_vocabulary() -> None:
    result = classify_by_keywords("give me an overview of everything", {})
    assert result == {"classifier": "keywords", "kinds": [], "keywords": []}


def test_q5_key_parts_stripped_and_split_on_first_colon() -> None:
    vocab = {" mode : global ": ["  overview  "], "style:a:b": ["list"]}
    result = classify_by_keywords("an overview list", vocab)
    assert result["mode"] == "global"
    assert result["style"] == "a:b"
    assert result["keywords"] == ["list", "overview"]


def test_q5_entity_kinds_and_keywords_sorted_vocabulary_unchanged() -> None:
    vocab = copy.deepcopy(VOCAB)
    before = copy.deepcopy(vocab)
    result = classify_by_keywords("Why does the auth gateway call billing? Explain.", vocab)
    assert result["kinds"] == ["Service"]
    assert result["keywords"] == ["Auth Gateway", "Billing", "explain", "why"]
    assert result["prompt"] == "explain"
    assert vocab == before
    result["keywords"].append("mutated")
    result["kinds"].append("mutated")
    assert vocab == before


def test_q5_several_kinds_sorted() -> None:
    vocab = {"Team": ["Platform"], "Service": ["Billing"], "Repo": ["nothing here"]}
    result = classify_by_keywords("does platform own billing", vocab)
    assert result["kinds"] == ["Service", "Team"]
    assert result["keywords"] == ["Billing", "Platform"]
    assert set(result) == {"classifier", "kinds", "keywords"}


def test_q5_done_full_class_from_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _forbid_llm(monkeypatch)
    vocab = copy.deepcopy(VOCAB)
    result = classify_by_keywords(
        "Give a summary of the big picture of every module Platform owns, how many?", vocab
    )
    assert calls == []
    assert result == {
        "classifier": "keywords",
        "mode": "global",
        "style": "summary",
        "k": 50,
        "prompt": "count",
        "kinds": ["Team"],
        "keywords": ["Platform", "big picture", "every", "how many", "summary"],
    }
    assert vocab == VOCAB


def test_q57_prompt_type_picked_by_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _forbid_llm(monkeypatch)
    vocab = {
        "prompt:count": ["how many", "number of"],
        "prompt:explain": ["why", "explain"],
        "prompt:compare": ["compare", "difference"],
    }
    assert classify_by_keywords("What is the difference between A and B", vocab)["prompt"] == (
        "compare"
    )
    assert classify_by_keywords("How many tables are there", vocab)["prompt"] == "count"
    assert calls == []


def test_q57_no_prompt_match_gives_none() -> None:
    vocab = {"prompt:count": ["how many"], "prompt:explain": ["why"]}
    result = classify_by_keywords("list the services", vocab)
    assert "prompt" in result
    assert result["prompt"] is None


def test_q57_done_prompt_field_from_keywords_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _forbid_llm(monkeypatch)
    vocab = {
        "mode:local": ["function"],
        "prompt:explain": ["why"],
        "prompt:count": ["how many", "count"],
    }
    result = classify_by_keywords("Count how many callers this function has, and why", vocab)
    assert calls == []
    assert result["prompt"] == "count"
    assert result["mode"] == "local"
    assert result["keywords"] == ["count", "function", "how many", "why"]
