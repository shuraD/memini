"""Hidden acceptance tests for baseline-03-21: parse_json and salvage_items.

Card lines: T40 (deterministic read), T41 (syntax slips outside strings),
T44 (double-encoded JSON), T42 (truncated replies salvaged, never closed by guessing).
The stdlib json module is used for real; only validate (baseline-03-22, still a stub)
is faked through its frozen signature.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from memini.infra.llm import json_reply
from memini.infra.llm.json_reply import JsonResult, parse_json, salvage_items

# --- T40: JSON replies are read deterministically before any re-ask ---------


def test_t40_plain_json_object_has_no_errors() -> None:
    result = parse_json('{"a": 1, "b": [true, null]}')
    assert isinstance(result, JsonResult)
    assert result.value == {"a": 1, "b": [True, None]}
    assert result.errors == []


def test_t40_json_fence_is_stripped() -> None:
    result = parse_json('```json\n{"items": [1, 2]}\n```')
    assert result.value == {"items": [1, 2]}
    assert result.errors == []


def test_t40_bare_fence_is_stripped() -> None:
    result = parse_json('  ```\n[{"x": "y"}]\n```  \n')
    assert result.value == [{"x": "y"}]
    assert result.errors == []


def test_t40_prose_around_json_is_ignored() -> None:
    text = 'Here is the answer: {"name": "a {b} c", "n": 2} Hope this helps.'
    result = parse_json(text)
    assert result.value == {"name": "a {b} c", "n": 2}
    assert result.errors == []


def test_t40_prose_around_array_is_ignored() -> None:
    result = parse_json("Sure.\n[1, 2, 3]\nDone.")
    assert result.value == [1, 2, 3]
    assert result.errors == []


def test_t40_same_text_gives_same_result() -> None:
    text = '```json\n{"a": [1, 2,], "b": True}\n```'
    first = parse_json(text)
    second = parse_json(text)
    assert first == second
    assert first.value == {"a": [1, 2], "b": True}


def test_t40_no_json_gives_none_with_errors_and_no_raise() -> None:
    result = parse_json("I cannot answer that.")
    assert result.value is None
    assert result.errors
    assert all(isinstance(e, str) for e in result.errors)


def test_t40_empty_text_gives_none_with_errors() -> None:
    result = parse_json("")
    assert result.value is None
    assert result.errors


def test_t40_schema_none_does_not_call_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    def fake_validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
        calls.append((value, schema))
        return value, []

    monkeypatch.setattr(json_reply, "validate", fake_validate)
    result = parse_json('{"a": 1}')
    assert result.value == {"a": 1}
    assert calls == []


def test_t40_schema_given_calls_validate_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    schema = {"type": "object"}

    def fake_validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
        calls.append((value, dict(schema)))
        return {"kept": True}, ["problem one"]

    monkeypatch.setattr(json_reply, "validate", fake_validate)
    result = parse_json('{"a": 1}', schema)
    assert calls == [({"a": 1}, {"type": "object"})]
    assert result.value == {"kept": True}
    assert result.errors == ["problem one"]


# --- T41: common JSON syntax slips are fixed outside string values only -----


def test_t41_trailing_commas_and_python_literals_fixed() -> None:
    result = parse_json('{"a": [1, 2,], "b": True, "c": None, "d": False,}')
    assert result.value == {"a": [1, 2], "b": True, "c": None, "d": False}


def test_t41_trailing_comma_in_nested_array_of_objects() -> None:
    result = parse_json('[{"a": 1,}, {"b": 2},]')
    assert result.value == [{"a": 1}, {"b": 2}]


def test_t41_strings_are_never_altered() -> None:
    text = '{"s": "x,}", "t": "True or None, False", "u": "[1,]", "v": True,}'
    result = parse_json(text)
    assert result.value == {
        "s": "x,}",
        "t": "True or None, False",
        "u": "[1,]",
        "v": True,
    }


def test_t41_escaped_quote_inside_string_kept() -> None:
    text = '{"q": "say \\"None,\\" then }", "n": None,}'
    result = parse_json(text)
    assert result.value == {"q": 'say "None," then }', "n": None}


def test_t41_valid_json_with_literal_words_in_strings_untouched() -> None:
    text = json.dumps({"k": "True, None,]"})
    result = parse_json(text)
    assert result.value == {"k": "True, None,]"}
    assert result.errors == []


# --- T44: JSON that arrives double-encoded as a string is decoded again -----


def test_t44_double_encoded_object_decoded() -> None:
    text = json.dumps(json.dumps({"a": 1, "b": [2]}))
    result = parse_json(text)
    assert result.value == {"a": 1, "b": [2]}


def test_t44_double_encoded_array_decoded() -> None:
    text = json.dumps(json.dumps([{"x": 1}]))
    result = parse_json(text)
    assert result.value == [{"x": 1}]


def test_t44_plain_json_string_stays_string() -> None:
    result = parse_json(json.dumps("just words"))
    assert result.value == "just words"
    assert result.errors == []


# --- T42: truncated replies: complete elements salvaged, never closed by guessing


def test_t42_salvage_top_level_list_drops_partial_object() -> None:
    assert salvage_items('[{"a": 1}, {"a": 2}, {"a": 3') == [{"a": 1}, {"a": 2}]


def test_t42_salvage_keeps_object_whose_brace_arrived() -> None:
    assert salvage_items('[{"a": 1}, {"a": 2}') == [{"a": 1}, {"a": 2}]


def test_t42_salvage_under_key() -> None:
    text = '{"other": [9], "items": [{"a": 1}, {"a": "x'
    assert salvage_items(text, "items") == [{"a": 1}]


def test_t42_salvage_brackets_in_strings_not_structure() -> None:
    text = '[{"s": "]}, {"}, {"s": "ok"}, {"s": "cut ]'
    assert salvage_items(text) == [{"s": "]}, {"}, {"s": "ok"}]


def test_t42_salvage_drops_unterminated_trailing_scalar() -> None:
    assert salvage_items("[1, 2, 3") == [1, 2]


def test_t42_salvage_complete_list_returns_all() -> None:
    assert salvage_items('[{"a": 1}, 2, "three"]') == [{"a": 1}, 2, "three"]


def test_t42_salvage_no_list_gives_empty() -> None:
    assert salvage_items('{"a": 1') == []
    assert salvage_items("no json here") == []


def test_t42_salvage_missing_key_gives_empty() -> None:
    assert salvage_items('{"items": [1, 2,', "missing") == []


def test_t42_parse_truncated_list_is_salvaged_with_error() -> None:
    result = parse_json('[{"a": 1}, {"a": 2}, {"a": 3')
    assert result.value == [{"a": 1}, {"a": 2}]
    assert result.errors


def test_t42_parse_truncated_under_key_keeps_shape() -> None:
    result = parse_json('```json\n{"items": [{"a": 1}, {"b": [1, 2', key="items")
    assert result.value == {"items": [{"a": 1}]}
    assert result.errors


def test_t42_never_closed_by_guessing() -> None:
    result = parse_json('{"items": [{"a": 1}, {"a": 2, "b": "par', key="items")
    assert result.value == {"items": [{"a": 1}]}
    assert {"a": 2, "b": "par"} not in result.value["items"]
    assert {"a": 2} not in result.value["items"]


def test_t42_truncated_value_goes_through_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    def fake_validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
        calls.append(value)
        return value, ["schema problem"]

    monkeypatch.setattr(json_reply, "validate", fake_validate)
    result = parse_json('[{"a": 1}, {"a": 2', {"type": "array"})
    assert calls == [[{"a": 1}]]
    assert result.value == [{"a": 1}]
    assert len(result.errors) >= 2
    assert result.errors[-1] == "schema problem"
