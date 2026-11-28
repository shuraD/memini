"""Hidden acceptance tests for baseline-03-22: json_reply.validate (card line T43).

T43: Decoded JSON is checked against the caller's schema, with only lossless fixes.
"""

from __future__ import annotations

import copy

import pytest

from memini.infra.llm.json_reply import validate

PERSON = {
    "type": "object",
    "properties": {
        "first_name": {"type": "string"},
        "age": {"type": "integer"},
        "score": {"type": "number"},
        "active": {"type": "boolean"},
        "level": {"type": "string", "enum": ["high", "low"]},
    },
    "required": ["first_name"],
}


# T43: a matching value passes unchanged, the input is not mutated
def test_t43_matching_value_passes_unchanged() -> None:
    value = {
        "first_name": "Ada",
        "age": 36,
        "score": 2.5,
        "active": True,
        "level": "high",
    }
    before = copy.deepcopy(value)
    kept, errors = validate(value, PERSON)
    assert errors == []
    assert kept == before
    assert value == before


def test_t43_matching_nested_array_passes() -> None:
    schema = {"type": "array", "items": PERSON}
    value = [{"first_name": "Ada"}, {"first_name": "Bob", "age": 3}]
    kept, errors = validate(value, schema)
    assert errors == []
    assert kept == value


# T43: lossless fixes are applied and reported as no error
@pytest.mark.parametrize(
    ("sub", "raw", "fixed"),
    [
        ({"type": "integer"}, "7", 7),
        ({"type": "integer"}, "  7 ", 7),
        ({"type": "integer"}, 7.0, 7),
        ({"type": "number"}, "2.5", 2.5),
        ({"type": "number"}, "4", 4),
        ({"type": "number"}, 4, 4),
        ({"type": "string"}, 5, "5"),
        ({"type": "string"}, 2.5, "2.5"),
        ({"type": "boolean"}, "TRUE", True),
        ({"type": "boolean"}, " false ", False),
        ({"type": "string", "enum": ["high", "low"]}, " High ", "high"),
    ],
)
def test_t43_lossless_fixes(sub: dict, raw: object, fixed: object) -> None:
    kept, errors = validate(raw, sub)
    assert errors == []
    assert kept == fixed
    assert type(kept) is type(fixed)


def test_t43_lossless_fixes_inside_object_and_key_normalization() -> None:
    value = {"First-Name": "Ada", "AGE": "36", "Active": "true", "level": "LOW"}
    before = copy.deepcopy(value)
    kept, errors = validate(value, PERSON)
    assert errors == []
    assert kept == {"first_name": "Ada", "age": 36, "active": True, "level": "low"}
    assert value == before


def test_t43_key_normalization_spaces() -> None:
    kept, errors = validate({" first name ": "Ada"}, PERSON)
    assert errors == []
    assert kept == {"first_name": "Ada"}


# T43: lossy mismatches are never fixed, an error is reported
@pytest.mark.parametrize(
    ("sub", "raw"),
    [
        ({"type": "integer"}, "3.5"),
        ({"type": "integer"}, 3.5),
        ({"type": "integer"}, True),
        ({"type": "number"}, "abc"),
        ({"type": "number"}, False),
        ({"type": "string"}, True),
        ({"type": "string"}, ["a"]),
        ({"type": "boolean"}, "yes"),
        ({"type": "boolean"}, 1),
        ({"type": "null"}, "null"),
        ({"type": "object"}, ["a"]),
        ({"type": "array"}, "a"),
        ({"type": "string", "enum": ["high", "low"]}, "medium"),
    ],
)
def test_t43_lossy_mismatch_is_an_error(sub: dict, raw: object) -> None:
    kept, errors = validate(raw, sub)
    assert kept is None
    assert len(errors) >= 1
    assert all(isinstance(e, str) for e in errors)
    assert errors[0].startswith("$")


# T43: a failing array item is dropped, the others kept in order
def test_t43_failing_array_item_dropped() -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    kept, errors = validate([1, "x", "3", 4.0], schema)
    assert kept == [1, 3, 4]
    assert len(errors) == 1
    assert errors[0].startswith("$[1]")


# T43: required property missing makes the object fail
def test_t43_missing_required_fails_object_at_root() -> None:
    kept, errors = validate({"age": 3}, PERSON)
    assert kept is None
    assert len(errors) >= 1
    assert any("first_name" in e for e in errors)


def test_t43_missing_required_drops_object_in_array() -> None:
    schema = {"type": "array", "items": PERSON}
    kept, errors = validate([{"first_name": "Ada"}, {"age": 3}], schema)
    assert kept == [{"first_name": "Ada"}]
    assert len(errors) >= 1
    assert errors[0].startswith("$[1]")
    assert any("first_name" in e for e in errors)


def test_t43_failing_required_property_fails_object() -> None:
    kept, errors = validate({"first_name": ["x"]}, PERSON)
    assert kept is None
    assert any(e.startswith("$.first_name") for e in errors)


def test_t43_failing_optional_property_dropped() -> None:
    kept, errors = validate({"first_name": "Ada", "age": "old"}, PERSON)
    assert kept == {"first_name": "Ada"}
    assert len(errors) == 1
    assert errors[0].startswith("$.age")


def test_t43_nested_error_path() -> None:
    schema = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": PERSON}},
    }
    value = {"items": [{"first_name": "Ada"}, {"first_name": "Bob", "age": "x"}]}
    kept, errors = validate(value, schema)
    assert kept == {"items": [{"first_name": "Ada"}, {"first_name": "Bob"}]}
    assert len(errors) == 1
    assert errors[0].startswith("$.items[1].age")


# T43: type lists, schema without type, undeclared keys
def test_t43_type_list_nullable() -> None:
    sub = {"type": ["string", "null"]}
    assert validate(None, sub) == (None, [])
    assert validate("a", sub) == ("a", [])
    assert validate(5, sub) == ("5", [])


def test_t43_schema_without_type_accepts_anything() -> None:
    for raw in (1, "a", None, [1, "b"], {"k": [True]}):
        kept, errors = validate(raw, {})
        assert errors == []
        assert kept == raw


def test_t43_undeclared_keys_kept_unchanged() -> None:
    kept, errors = validate({"first_name": "Ada", "Extra-Key": [1]}, PERSON)
    assert errors == []
    assert kept == {"first_name": "Ada", "Extra-Key": [1]}


# T43: minItems and maxItems bound the array length, never truncating
def test_t43_min_items() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2}
    assert validate([1, 2], schema) == ([1, 2], [])
    assert validate([1, "2", 3], schema) == ([1, 2, 3], [])
    kept, errors = validate([1], schema)
    assert kept is None
    assert len(errors) >= 1
    assert errors[0].startswith("$")


def test_t43_min_items_counted_after_dropping_failing_items() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2}
    kept, errors = validate([1, "x"], schema)
    assert kept is None
    assert len(errors) >= 1


def test_t43_max_items_fails_and_never_truncates() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "maxItems": 2}
    assert validate([1, 2], schema) == ([1, 2], [])
    kept, errors = validate([1, 2, 3], schema)
    assert kept is None
    assert len(errors) >= 1
    assert errors[0].startswith("$")


def test_t43_items_bounds_inside_object() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 1},
        },
        "required": ["name"],
    }
    kept, errors = validate({"name": "a", "tags": ["x", "y"]}, schema)
    assert kept == {"name": "a"}
    assert len(errors) >= 1
    assert errors[0].startswith("$.tags")


# T43: a single-key wrapper of the expected array is unwrapped
def test_t43_single_key_wrapper_unwrapped() -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    value = {"items": [1, "2", 3.0]}
    before = copy.deepcopy(value)
    kept, errors = validate(value, schema)
    assert errors == []
    assert kept == [1, 2, 3]
    assert value == before


def test_t43_single_key_wrapper_unwrapped_inside_object() -> None:
    schema = {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
    }
    kept, errors = validate({"tags": {"list": ["a", "b"]}}, schema)
    assert errors == []
    assert kept == {"tags": ["a", "b"]}


@pytest.mark.parametrize(
    "raw",
    [
        {"a": [1], "b": [2]},
        {"a": 1},
        {},
    ],
)
def test_t43_non_wrapper_object_not_unwrapped(raw: object) -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    kept, errors = validate(raw, schema)
    assert kept is None
    assert len(errors) >= 1
    assert errors[0].startswith("$")


# T43 done: validate is implemented and returns (kept, errors)
def test_t43_done_validate_returns_tuple() -> None:
    result = validate({"first_name": "Ada"}, PERSON)
    assert isinstance(result, tuple)
    assert len(result) == 2
    kept, errors = result
    assert kept == {"first_name": "Ada"}
    assert isinstance(errors, list)
