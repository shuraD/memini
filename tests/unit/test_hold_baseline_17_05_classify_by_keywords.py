"""Hidden acceptance tests of baseline-17-05: classify_by_keywords (card lines Q5, Q57)."""

from __future__ import annotations

import copy

import pytest

from memini.core.query.engine import classify_by_keywords
from memini.infra.llm import client, json_reply

VOCAB = {
    "mode:global": ["overview", "all themes", "summary"],
    "mode:local": ["who", "what is"],
    "style:table": ["table", "tabular"],
    "style:chat": ["tell me"],
    "k:50": ["all", "every"],
    "k:5": ["top"],
}


def _no_llm(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def record(name: str):
        def fake(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"LLM called: {name}")

        return fake

    monkeypatch.setattr(client, "generate", record("generate"))
    monkeypatch.setattr(json_reply, "ask_json", record("ask_json"))
    monkeypatch.setattr(json_reply, "aask_json", record("aask_json"))
    return calls


# Q5: the keyword classifier gives mode, style and k without the LLM.
def test_q5_classifies_mode_style_k_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _no_llm(monkeypatch)
    result = classify_by_keywords("Give an overview of all themes as a table", VOCAB)
    monkeypatch.undo()
    assert calls == []
    assert result["classifier"] == "keywords"
    assert result["mode"] == "global"
    assert result["style"] == "table"
    assert result["k"] == 50
    assert isinstance(result["k"], int)


# Q5: exact key set of the result.
def test_q5_result_keys() -> None:
    vocab = {"mode:local": ["who"], "prompt:list": ["list"], "Person": ["Alice"]}
    result = classify_by_keywords("who is Alice", vocab)
    assert set(result) == {"classifier", "mode", "prompt", "kinds", "keywords"}
    assert result["mode"] == "local"
    assert result["prompt"] is None
    assert result["kinds"] == ["Person"]
    assert result["keywords"] == ["Alice", "who"]


# Q5: matching is case-insensitive.
def test_q5_case_insensitive() -> None:
    result = classify_by_keywords("SUMMARY please", {"mode:global": ["Summary"]})
    assert result["mode"] == "global"
    assert result["keywords"] == ["Summary"]


# Q5: matching is on whole words, not substrings.
def test_q5_whole_words_only() -> None:
    result = classify_by_keywords("please summarise the topic", {"mode:global": ["sum", "top"]})
    assert result["mode"] is None
    assert result["keywords"] == []


# Q5: a multi-word keyword matches only as consecutive words.
def test_q5_phrase_needs_consecutive_words() -> None:
    vocab = {"style:count": ["how many"]}
    assert classify_by_keywords("How many files are there?", vocab)["style"] == "count"
    assert classify_by_keywords("how are many files stored", vocab)["style"] is None


# Q5: punctuation around words does not prevent a match.
def test_q5_punctuation_ignored() -> None:
    result = classify_by_keywords("Who, exactly, wrote this?", {"mode:local": ["who"]})
    assert result["mode"] == "local"


# Q5: the category with more distinct matched keywords wins.
def test_q5_most_matches_wins() -> None:
    vocab = {
        "mode:local": ["who"],
        "mode:global": ["overview", "themes"],
    }
    result = classify_by_keywords("who gives an overview of the themes", vocab)
    assert result["mode"] == "global"


# Q5: a repeated keyword counts once (distinct matched keywords).
def test_q5_repeats_count_once() -> None:
    vocab = {"mode:local": ["who"], "mode:global": ["overview", "themes"]}
    result = classify_by_keywords("who who who wants an overview", vocab)
    assert result["mode"] == "local"


# Q5: a tie goes to the category first in vocabulary order.
def test_q5_tie_goes_to_first_category() -> None:
    first = {"style:table": ["table"], "style:list": ["list"]}
    second = {"style:list": ["list"], "style:table": ["table"]}
    question = "list it in a table"
    assert classify_by_keywords(question, first)["style"] == "table"
    assert classify_by_keywords(question, second)["style"] == "list"


# Q5: no match, empty question and empty vocabulary give empty results, no error.
def test_q5_no_match_gives_none() -> None:
    result = classify_by_keywords("nothing relevant here", VOCAB)
    assert result["mode"] is None
    assert result["style"] is None
    assert result["k"] is None
    assert result["kinds"] == []
    assert result["keywords"] == []


def test_q5_empty_question_and_vocabulary() -> None:
    assert classify_by_keywords("", {}) == {"classifier": "keywords", "kinds": [], "keywords": []}
    empty = classify_by_keywords("", VOCAB)
    assert empty["mode"] is None and empty["k"] is None
    assert classify_by_keywords("who is it", {}) == {
        "classifier": "keywords",
        "kinds": [],
        "keywords": [],
    }


# Q5: a field absent from the vocabulary is absent from the result.
def test_q5_absent_field_absent() -> None:
    result = classify_by_keywords("who", {"mode:local": ["who"]})
    assert "style" not in result
    assert "k" not in result
    assert "prompt" not in result


# Q5: keys and values are stripped; non-digit values stay strings.
def test_q5_keys_stripped_digit_values_int() -> None:
    vocab = {" k : 7 ": ["few"], " mode : local ": [" who "]}
    result = classify_by_keywords("a few things: who?", vocab)
    assert result["k"] == 7
    assert result["mode"] == "local"
    assert result["keywords"] == ["few", "who"]


# Q5: entity kinds named in the question, sorted.
def test_q5_kinds_sorted() -> None:
    vocab = {
        "Service": ["billing api"],
        "Person": ["alice", "bob"],
        "Team": ["platform"],
        "mode:local": ["who"],
    }
    result = classify_by_keywords("Who on the platform team calls the Billing API? Bob?", vocab)
    assert result["kinds"] == ["Person", "Service", "Team"]
    assert result["keywords"] == ["billing api", "bob", "platform", "who"]


# Q5: the vocabulary passed in is not mutated.
def test_q5_vocabulary_unchanged() -> None:
    vocab = {"mode:local": ["who"], "Person": ["Alice"], "k:5": ["top"]}
    before = copy.deepcopy(vocab)
    classify_by_keywords("who is Alice, top", vocab)
    assert vocab == before


# Q5: a keyword with no word token never matches.
def test_q5_empty_keyword_never_matches() -> None:
    result = classify_by_keywords("anything at all", {"mode:x": ["", "  ", "?!"]})
    assert result["mode"] is None
    assert result["keywords"] == []


# Q57: the answer prompt type is picked by keywords.
def test_q57_prompt_type_by_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = {
        "prompt:comparison": ["compare", "versus", "difference between"],
        "prompt:list": ["list", "enumerate"],
        "prompt:explanation": ["why", "how does"],
    }
    calls = _no_llm(monkeypatch)
    compare = classify_by_keywords("What is the difference between A and B?", vocab)
    listing = classify_by_keywords("Enumerate the services", vocab)
    explain = classify_by_keywords("How does the cache work?", vocab)
    none = classify_by_keywords("Tell me about the cache", vocab)
    monkeypatch.undo()
    assert calls == []
    assert compare["prompt"] == "comparison"
    assert listing["prompt"] == "list"
    assert explain["prompt"] == "explanation"
    assert none["prompt"] is None


# Q57: prompt type and the other fields are picked independently.
def test_q57_prompt_alongside_other_fields() -> None:
    vocab = dict(VOCAB)
    vocab["prompt:comparison"] = ["compare"]
    result = classify_by_keywords("Compare all services in a table", vocab)
    assert result["prompt"] == "comparison"
    assert result["style"] == "table"
    assert result["k"] == 50
    assert result["mode"] is None
