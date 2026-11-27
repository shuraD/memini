"""Acceptance tests for baseline-03-21: parse_json and salvage_items (T40, T41, T44, T42).

JSON decoding goes through the real stdlib json module. validate belongs to another
ticket (baseline-03-22, still a stub), so it is faked here through its frozen signature,
as the module attribute json_reply.validate.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from memini.infra.llm import json_reply
from memini.infra.llm.json_reply import JsonResult, parse_json, salvage_items


def _no_model_call(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("parse_json must not make a model call")


def _is_truncation_flagged(errors: list[str]) -> bool:
    return any("truncat" in e.lower() for e in errors)


# --- T40: fences, prose, determinism ---------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1, "b": [1, 2]}', {"a": 1, "b": [1, 2]}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ("```\n[1, 2]\n```", [1, 2]),
        ('  \n```json\n{"a": 1}\n```\n  ', {"a": 1}),
        ('```json\n{"a": 1}', {"a": 1}),
        ('Here is the result: {"a": 1} Hope that helps.', {"a": 1}),
        ("Result:\n[1, 2, 3]\nThanks!", [1, 2, 3]),
        ('Answer: {"a": "}"} done.', {"a": "}"}),
        ('Sure. {"a": {"b": [1, "]"]}} That is all.', {"a": {"b": [1, "]"]}}),
    ],
)
def test_t40_clean_fenced_and_prose_replies(
    monkeypatch: pytest.MonkeyPatch, text: str, expected: Any
) -> None:
    monkeypatch.setattr(json_reply, "ask_json", _no_model_call)
    monkeypatch.setattr(json_reply, "aask_json", _no_model_call)
    result = parse_json(text)
    assert isinstance(result, JsonResult)
    assert result.value == expected
    assert result.errors == []


def test_t40_same_text_twice_gives_equal_results() -> None:
    for text in (
        '```json\n{"a": [1, 2,], "b": True}\n```',
        "no json here",
        '[{"a": 1}, {"a": 2}, {"a": 3',
    ):
        assert parse_json(text) == parse_json(text)


@pytest.mark.parametrize("text", ["no json here at all", "", "   ", "```\n```", '{"a" 1}'])
def test_t40_no_json_gives_none_with_errors(text: str) -> None:
    result = parse_json(text)
    assert result.value is None
    assert isinstance(result.errors, list)
    assert len(result.errors) > 0
    assert all(isinstance(e, str) for e in result.errors)


@pytest.mark.parametrize(
    "text", ["{", "[", '"', "}{", "][", "```", "\x00", '{"a": [}', "[[[[", ']"}', "```json"]
)
def test_t40_never_raises_on_bad_input(text: str) -> None:
    result = parse_json(text)
    assert isinstance(result, JsonResult)
    assert isinstance(result.errors, list)


# --- T41: syntax slips outside strings -------------------------------------------


def test_t41_trailing_commas_and_python_literals_fixed() -> None:
    result = parse_json('{"a": [1, 2,], "b": True, "c": None,}')
    assert result.value == {"a": [1, 2], "b": True, "c": None}
    assert result.errors == []


def test_t41_false_fixed() -> None:
    result = parse_json('{"x": False, "y": [True, False, None,],}')
    assert result.value == {"x": False, "y": [True, False, None]}
    assert result.errors == []


def test_t41_strings_with_slip_lookalikes_unchanged() -> None:
    text = '{"s": "x,}", "t": "True", "u": "None", "v": "a, ]", "w": "False", "n": None,}'
    result = parse_json(text)
    assert result.value == {
        "s": "x,}",
        "t": "True",
        "u": "None",
        "v": "a, ]",
        "w": "False",
        "n": None,
    }
    assert result.errors == []


def test_t41_array_strings_unchanged() -> None:
    result = parse_json('["a,]", "None", "True,}", True,]')
    assert result.value == ["a,]", "None", "True,}", True]


def test_t41_escaped_quotes_inside_strings_respected() -> None:
    result = parse_json('{"s": "say \\"True\\",}", "b": None}')
    assert result.value == {"s": 'say "True",}', "b": None}
    assert result.errors == []


def test_t41_slips_fixed_inside_fence_and_prose() -> None:
    result = parse_json('Here:\n```json\n{"a": [1,], "b": None,}\n```\nDone.')
    assert result.value == {"a": [1], "b": None}
    assert result.errors == []


# --- T44: double encoding -------------------------------------------------------


def test_t44_double_encoded_object_decoded() -> None:
    result = parse_json('"{\\"a\\": 1}"')
    assert result.value == {"a": 1}
    assert result.errors == []


def test_t44_double_encoded_array_decoded() -> None:
    result = parse_json(json.dumps(json.dumps([1, {"b": 2}])))
    assert result.value == [1, {"b": 2}]
    assert result.errors == []


def test_t44_double_encoded_object_with_nested_string_decoded() -> None:
    text = json.dumps(json.dumps({"a": [1, 2], "s": "{not decoded}"}))
    result = parse_json(text)
    assert result.value == {"a": [1, 2], "s": "{not decoded}"}
    assert result.errors == []


def test_t44_encoded_with_surrounding_whitespace_decoded() -> None:
    result = parse_json(json.dumps('  {"a": 1}  '))
    assert result.value == {"a": 1}


@pytest.mark.parametrize("inner", ["hello world", "5", "true", "{oops", "null"])
def test_t44_plain_string_stays_string(inner: str) -> None:
    result = parse_json(json.dumps(inner))
    assert result.value == inner
    assert result.errors == []


# --- T42: salvage_items ---------------------------------------------------------


def test_t42_salvage_cut_off_mid_object() -> None:
    assert salvage_items('[{"a": 1}, {"a": 2}, {"a": 3') == [{"a": 1}, {"a": 2}]


def test_t42_salvage_with_key() -> None:
    assert salvage_items('{"items": [{"a": 1}, {"a": "x', "items") == [{"a": 1}]


def test_t42_salvage_key_uses_named_field_not_first_array() -> None:
    text = '{"other": [9, 8], "items": [{"a": 1}, {"a": 2}, {"a'
    assert salvage_items(text, "items") == [{"a": 1}, {"a": 2}]


def test_t42_salvage_brackets_inside_strings_not_structure() -> None:
    assert salvage_items('[{"a": "]"}, {"b": "},{\\"c\\": 1') == [{"a": "]"}]
    assert salvage_items('["x]", "y,", "z') == ["x]", "y,"]


def test_t42_salvage_trailing_scalar_without_terminator_dropped() -> None:
    assert salvage_items("[1, 2, 3") == [1, 2]
    assert salvage_items('[1, 2, "ab') == [1, 2]
    assert salvage_items("[1, 2, 3,") == [1, 2, 3]


def test_t42_salvage_nested_arrays() -> None:
    assert salvage_items("[[1, 2], [3, [4]], [5") == [[1, 2], [3, [4]]]


def test_t42_salvage_complete_list_returns_all() -> None:
    assert salvage_items('[1, {"a": [2]}, "x"]') == [1, {"a": [2]}, "x"]


def test_t42_salvage_after_fence() -> None:
    assert salvage_items('```json\n[{"a": 1}, {"a"') == [{"a": 1}]


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("no json here", None),
        ("", None),
        ('{"a": 1', None),
        ('{"other": [1, 2', "items"),
        ("[", None),
        ('[{"a": 1', None),
    ],
)
def test_t42_salvage_no_complete_element_gives_empty(text: str, key: str | None) -> None:
    assert salvage_items(text, key) == []


@pytest.mark.parametrize("text", ["]]]", "[[[[", '"', "[,,,", "[}]", "\x00[", '{"items": ['])
def test_t42_salvage_never_raises(text: str) -> None:
    assert isinstance(salvage_items(text), list)
    assert isinstance(salvage_items(text, "items"), list)


# --- T42: parse_json salvages truncated replies --------------------------------


def test_t42_parse_json_salvages_list() -> None:
    result = parse_json('[{"a": 1}, {"a": 2}, {"a": 3')
    assert result.value == [{"a": 1}, {"a": 2}]
    assert len(result.errors) > 0
    assert _is_truncation_flagged(result.errors)


def test_t42_parse_json_salvages_with_key() -> None:
    result = parse_json('{"items": [{"a": 1}, {"a": "x', key="items")
    assert result.value == {"items": [{"a": 1}]}
    assert len(result.errors) > 0
    assert _is_truncation_flagged(result.errors)


def test_t42_parse_json_salvage_ending_inside_string() -> None:
    result = parse_json('["a", "b", "c')
    assert result.value == ["a", "b"]
    assert _is_truncation_flagged(result.errors)


def test_t42_parse_json_salvage_in_unclosed_fence() -> None:
    result = parse_json('```json\n[{"a": 1}, {"a": 2}, {"a": [3, ')
    assert result.value == [{"a": 1}, {"a": 2}]
    assert _is_truncation_flagged(result.errors)


def test_t42_parse_json_clean_parse_with_key_is_not_salvaged() -> None:
    result = parse_json('{"items": [1, 2], "n": 3}', key="items")
    assert result.value == {"items": [1, 2], "n": 3}
    assert result.errors == []


# --- schema: validate is called through the module ------------------------------


class FakeValidate:
    def __init__(self, kept: Any, problems: list[str]) -> None:
        self.kept = kept
        self.problems = problems
        self.calls: list[tuple[Any, Any]] = []

    def __call__(self, value: Any, schema: Any) -> tuple[Any, list[str]]:
        self.calls.append((value, schema))
        return self.kept, list(self.problems)


SCHEMA: dict[str, Any] = {"type": "object"}


def test_schema_validate_called_once_on_clean_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeValidate("kept-value", ["problem one", "problem two"])
    monkeypatch.setattr(json_reply, "validate", fake)
    result = parse_json('```json\n{"a": 1}\n```', SCHEMA)
    assert fake.calls == [({"a": 1}, SCHEMA)]
    assert result == JsonResult("kept-value", ["problem one", "problem two"])


def test_schema_validate_no_problems_gives_no_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeValidate({"a": 2}, [])
    monkeypatch.setattr(json_reply, "validate", fake)
    result = parse_json('{"a": 1}', SCHEMA)
    assert len(fake.calls) == 1
    assert result.value == {"a": 2}
    assert result.errors == []


def test_schema_parse_errors_come_before_validate_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeValidate(["kept"], ["validate problem"])
    monkeypatch.setattr(json_reply, "validate", fake)
    result = parse_json('[{"a": 1}, {"a": 2}, {"a": 3', SCHEMA)
    assert fake.calls == [([{"a": 1}, {"a": 2}], SCHEMA)]
    assert result.value == ["kept"]
    assert result.errors[-1] == "validate problem"
    assert len(result.errors) >= 2
    assert _is_truncation_flagged(result.errors[:-1])


def test_schema_validate_called_once_on_unparseable(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeValidate(None, ["validate problem"])
    monkeypatch.setattr(json_reply, "validate", fake)
    result = parse_json("no json here", SCHEMA)
    assert fake.calls == [(None, SCHEMA)]
    assert result.value is None
    assert result.errors[-1] == "validate problem"
    assert len(result.errors) >= 2


def test_schema_none_does_not_call_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeValidate("never", ["never"])
    monkeypatch.setattr(json_reply, "validate", fake)
    for text in ('{"a": 1}', "no json", '[{"a": 1}, {"a'):
        parse_json(text)
        parse_json(text, None)
    assert fake.calls == []
