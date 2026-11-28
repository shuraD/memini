"""Acceptance tests for baseline-03-22: validate (card line T43).

Decoded JSON is checked against the caller's JSON-Schema-subset schema, with only
lossless fixes; failing parts are dropped and each problem gives one message that
starts with its path ("$", ".name", "[i]").
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from memini.infra.llm.json_reply import validate


def _run(value: Any, schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """Call validate and check the result shape and that ``value`` is not mutated."""
    before = copy.deepcopy(value)
    kept, errors = validate(value, schema)
    assert value == before
    assert isinstance(errors, list)
    assert all(isinstance(e, str) for e in errors)
    return kept, errors


PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "first_name": {"type": "string"},
    },
    "required": ["name"],
}


# --- already matching -------------------------------------------------------


def test_matching_value_is_returned_equal_without_errors() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "score": {"type": "number"},
            "count": {"type": "integer"},
            "ok": {"type": "boolean"},
            "none": {"type": "null"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "level": {"type": "string", "enum": ["high", "low"]},
        },
        "required": ["name", "tags"],
    }
    value = {
        "name": "a",
        "score": 2.5,
        "count": 3,
        "ok": False,
        "none": None,
        "tags": ["x", "y"],
        "level": "low",
    }
    kept, errors = _run(value, schema)
    assert kept == value
    assert errors == []


def test_matching_value_in_array_is_not_mutated() -> None:
    value = [{"name": "a", "age": 1}, {"name": "b"}]
    kept, errors = _run(value, {"type": "array", "items": PERSON})
    assert kept == value
    assert errors == []


# --- lossless fixes ---------------------------------------------------------


@pytest.mark.parametrize("raw", ["7", "  7", 7.0])
def test_integer_lossless_fixes(raw: Any) -> None:
    kept, errors = _run(raw, {"type": "integer"})
    assert errors == []
    assert kept == 7
    assert type(kept) is int


def test_number_from_numeric_string() -> None:
    kept, errors = _run("2.5", {"type": "number"})
    assert errors == []
    assert kept == 2.5
    kept, errors = _run(" 4 ", {"type": "number"})
    assert errors == []
    assert kept == 4
    assert not isinstance(kept, (bool, str))


def test_number_keeps_int_as_is() -> None:
    kept, errors = _run(7, {"type": "number"})
    assert errors == []
    assert kept == 7
    assert type(kept) is int


def test_string_from_int_and_float() -> None:
    assert _run(5, {"type": "string"}) == ("5", [])
    assert _run(2.5, {"type": "string"}) == ("2.5", [])


@pytest.mark.parametrize(("raw", "want"), [("TRUE", True), (" false ", False), ("True", True)])
def test_boolean_from_string(raw: str, want: bool) -> None:
    kept, errors = _run(raw, {"type": "boolean"})
    assert errors == []
    assert kept is want


def test_enum_matched_case_insensitively_with_spaces() -> None:
    kept, errors = _run(" High ", {"type": "string", "enum": ["high", "low"]})
    assert errors == []
    assert kept == "high"


def test_enum_without_type_is_matched_case_insensitively() -> None:
    kept, errors = _run("LOW", {"enum": ["high", "low"]})
    assert errors == []
    assert kept == "low"


def test_key_spelling_is_normalized_to_declared_property() -> None:
    value = {"name": "a", "First-Name": "Ann"}
    kept, errors = _run(value, PERSON)
    assert errors == []
    assert kept == {"name": "a", "first_name": "Ann"}


def test_key_normalization_spaces_and_case() -> None:
    value = {" NAME ": "a", "first name": "Ann"}
    kept, errors = _run(value, PERSON)
    assert errors == []
    assert kept == {"name": "a", "first_name": "Ann"}


def test_all_acceptance_fixes_together() -> None:
    schema = {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "m": {"type": "integer"},
            "x": {"type": "number"},
            "s": {"type": "string"},
            "b": {"type": "boolean"},
            "e": {"type": "string", "enum": ["high", "low"]},
            "first_name": {"type": "string"},
        },
    }
    value = {"n": "7", "m": 7.0, "x": "2.5", "s": 5, "b": "TRUE", "e": " High ", "First-Name": "A"}
    kept, errors = _run(value, schema)
    assert errors == []
    assert kept == {"n": 7, "m": 7, "x": 2.5, "s": "5", "b": True, "e": "high", "first_name": "A"}
    assert type(kept["n"]) is int
    assert type(kept["m"]) is int


# --- lossy mismatches are not fixed -----------------------------------------


@pytest.mark.parametrize(
    ("raw", "schema"),
    [
        ("3.5", {"type": "integer"}),
        (3.5, {"type": "integer"}),
        ("abc", {"type": "number"}),
        ("nan", {"type": "number"}),
        (True, {"type": "integer"}),
        (True, {"type": "number"}),
        (True, {"type": "string"}),
        ("yes", {"type": "boolean"}),
        (1, {"type": "boolean"}),
        (["a"], {"type": "string"}),
        ({"a": "b"}, {"type": "string"}),
        ("medium", {"type": "string", "enum": ["high", "low"]}),
        ("x", {"type": "null"}),
        ("x", {"type": "object", "properties": {}}),
    ],
)
def test_lossy_mismatch_at_root_fails(raw: Any, schema: dict[str, Any]) -> None:
    kept, errors = _run(raw, schema)
    assert kept is None
    assert len(errors) >= 1
    assert errors[0].startswith("$")


def test_lossy_optional_property_is_dropped_with_path() -> None:
    kept, errors = _run({"name": "a", "age": 3.5}, PERSON)
    assert kept == {"name": "a"}
    assert len(errors) == 1
    assert errors[0].startswith("$.age")


# --- arrays: failing items are dropped --------------------------------------


def test_failing_array_item_is_dropped_and_path_names_index() -> None:
    kept, errors = _run([1, "x", "3", 4.0], {"type": "array", "items": {"type": "integer"}})
    assert kept == [1, 3, 4]
    assert len(errors) == 1
    assert errors[0].startswith("$[1]")


def test_several_failing_items_give_one_error_each() -> None:
    kept, errors = _run(["a", 2, "b", 3], {"type": "array", "items": {"type": "integer"}})
    assert kept == [2, 3]
    assert len(errors) == 2
    assert errors[0].startswith("$[0]")
    assert errors[1].startswith("$[2]")


def test_nested_error_path() -> None:
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "object", "properties": {"age": {"type": "integer"}}},
            }
        },
    }
    value = {"items": [{"age": 1}, {"age": "old"}]}
    kept, errors = _run(value, schema)
    assert kept == {"items": [{"age": 1}, {}]}
    assert len(errors) == 1
    assert errors[0].startswith("$.items[1].age")


# --- required properties ----------------------------------------------------


def test_missing_required_at_root_gives_none() -> None:
    kept, errors = _run({"age": 3}, PERSON)
    assert kept is None
    assert len(errors) >= 1
    assert errors[0].startswith("$")
    assert any("name" in e for e in errors)


def test_missing_required_inside_array_drops_the_object() -> None:
    value = [{"name": "a"}, {"age": 2}, {"name": "c", "age": 3}]
    kept, errors = _run(value, {"type": "array", "items": PERSON})
    assert kept == [{"name": "a"}, {"name": "c", "age": 3}]
    assert len(errors) >= 1
    assert all(e.startswith("$[1]") for e in errors)
    assert any("name" in e for e in errors)


def test_failing_required_property_fails_the_object() -> None:
    schema = {
        "type": "object",
        "properties": {"age": {"type": "integer"}},
        "required": ["age"],
    }
    kept, errors = _run({"age": "old"}, schema)
    assert kept is None
    assert len(errors) >= 1
    assert any("age" in e for e in errors)


# --- type lists, no type, undeclared keys -----------------------------------


@pytest.mark.parametrize(("raw", "want"), [(None, None), ("abc", "abc"), ("", ""), (5, "5")])
def test_type_list_string_or_null(raw: Any, want: Any) -> None:
    kept, errors = _run(raw, {"type": ["string", "null"]})
    assert errors == []
    assert kept == want


def test_type_list_prefers_exact_match_over_coercion() -> None:
    kept, errors = _run("7", {"type": ["integer", "string"]})
    assert errors == []
    assert kept == "7"
    kept, errors = _run(7, {"type": ["string", "integer"]})
    assert errors == []
    assert kept == 7
    assert type(kept) is int


def test_type_list_falls_back_to_first_coercible_type() -> None:
    kept, errors = _run("7", {"type": ["integer", "boolean"]})
    assert errors == []
    assert kept == 7


def test_type_list_with_no_match_fails() -> None:
    kept, errors = _run([1], {"type": ["string", "null"]})
    assert kept is None
    assert len(errors) >= 1


@pytest.mark.parametrize("raw", [None, 1, 2.5, "s", True, [1, "a"], {"k": [None]}])
def test_schema_without_type_accepts_anything(raw: Any) -> None:
    kept, errors = _run(raw, {})
    assert errors == []
    assert kept == raw


def test_unknown_keywords_are_ignored() -> None:
    kept, errors = _run(5, {"type": "integer", "minimum": 10, "pattern": "x"})
    assert errors == []
    assert kept == 5


def test_undeclared_keys_are_kept_unchanged() -> None:
    value = {"name": "a", "Extra-Key": {"deep": [1, "2"]}, "other": 3.5}
    kept, errors = _run(value, PERSON)
    assert errors == []
    assert kept == value


# --- minItems / maxItems ----------------------------------------------------


def test_array_within_bounds_passes() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}
    assert _run([1, 2], schema) == ([1, 2], [])
    assert _run([1], schema) == ([1], [])
    assert _run([1, 2, 3], schema) == ([1, 2, 3], [])


def test_too_few_items_fails() -> None:
    kept, errors = _run([1], {"type": "array", "minItems": 2})
    assert kept is None
    assert len(errors) >= 1
    assert errors[0].startswith("$")


def test_min_items_counted_after_dropping_failing_items() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2}
    kept, errors = _run([1, "x"], schema)
    assert kept is None
    assert any(e.startswith("$[1]") for e in errors)
    assert len(errors) >= 2


def test_too_many_items_fails_and_is_not_truncated() -> None:
    kept, errors = _run([1, 2, 3], {"type": "array", "items": {"type": "integer"}, "maxItems": 2})
    assert kept is None
    assert kept != [1, 2]
    assert len(errors) >= 1


def test_too_many_items_in_optional_property_drops_the_property() -> None:
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "tags": {"type": "array", "maxItems": 1}},
    }
    kept, errors = _run({"name": "a", "tags": ["x", "y"]}, schema)
    assert kept == {"name": "a"}
    assert len(errors) == 1
    assert errors[0].startswith("$.tags")


# --- single-key wrapper of an array -----------------------------------------


def test_single_key_wrapper_is_unwrapped() -> None:
    value = {"items": [1, 2]}
    kept, errors = _run(value, {"type": "array", "items": {"type": "integer"}})
    assert kept == [1, 2]
    assert errors == []


def test_unwrapped_array_is_validated() -> None:
    value = {"results": ["1", "x", 3]}
    kept, errors = _run(value, {"type": "array", "items": {"type": "integer"}})
    assert kept == [1, 3]
    assert len(errors) == 1


def test_wrapper_inside_property_is_unwrapped() -> None:
    schema = {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
    }
    value = {"tags": {"list": ["a", "b"]}}
    kept, errors = _run(value, schema)
    assert errors == []
    assert kept == {"tags": ["a", "b"]}


@pytest.mark.parametrize("raw", [{"a": [1], "b": [2]}, {"a": 1}, {}])
def test_non_wrapper_object_is_not_unwrapped_and_fails(raw: Any) -> None:
    kept, errors = _run(raw, {"type": "array", "items": {"type": "integer"}})
    assert kept is None
    assert len(errors) >= 1


def test_scalar_is_not_wrapped_into_array() -> None:
    kept, errors = _run(1, {"type": "array", "items": {"type": "integer"}})
    assert kept is None
    assert len(errors) >= 1
