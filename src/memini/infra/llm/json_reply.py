"""JSON replies of an LLM: ask for JSON, parse it, salvage partial lists, validate a schema.

validate checks a decoded value against a JSON-Schema subset with only lossless fixes.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class JsonResult:
    """A parsed JSON reply and the problems found while parsing and validating it."""

    value: Any
    errors: list[str] = field(default_factory=list)


_NO_VALUE = "no usable JSON value after the corrective re-ask"


def _corrective_prompt(prompt: str, errors: list[str]) -> str:
    """Build the re-ask text from ``prompt`` and the first ``errors``; return prompt plus errors.

    The result always differs from ``prompt``: the errors follow it after a blank line,
    one per line, so the model sees what was wrong with its first reply.
    """
    return "\n".join([prompt, "", *errors])


def _combine(first: JsonResult, second: JsonResult) -> JsonResult:
    """Merge the ``first`` failed attempt with the ``second`` attempt; return the final result.

    The value comes only from ``second`` (never invented); the errors list the first
    attempt's problems, then the second's, plus a closing message when no value was got.
    """
    errors = [*first.errors, *second.errors]
    if second.value is None:
        errors.append(_NO_VALUE)
    return JsonResult(value=second.value, errors=errors)


def ask_json(
    ask: Callable[[str], str],
    prompt: str,
    schema: Mapping[str, Any],
    *,
    key: str | None = None,
) -> JsonResult:
    """Ask ``ask`` with ``prompt`` for JSON matching ``schema`` (and ``key``); return a JsonResult.

    When the first reply gives no usable value, ``ask`` is called once more with a
    corrective prompt holding ``prompt`` and the first errors. Exceptions of ``ask``
    propagate unchanged.
    """
    first = parse_json(ask(prompt), schema, key=key)
    if first.value is not None:
        return first
    reply = ask(_corrective_prompt(prompt, first.errors))
    return _combine(first, parse_json(reply, schema, key=key))


async def aask_json(
    ask: Callable[[str], Awaitable[str]],
    prompt: str,
    schema: Mapping[str, Any],
    *,
    key: str | None = None,
) -> JsonResult:
    """Await ``ask`` with ``prompt`` for JSON matching ``schema`` and ``key``; return a JsonResult.

    Same flow as ``ask_json``: at most one corrective re-ask, exceptions of ``ask``
    propagate unchanged.
    """
    first = parse_json(await ask(prompt), schema, key=key)
    if first.value is not None:
        return first
    reply = await ask(_corrective_prompt(prompt, first.errors))
    return _combine(first, parse_json(reply, schema, key=key))


_OPEN_FENCE = r"\A```(?:json)?[ \t]*(?:\n|\Z)"
_CLOSE_FENCE = r"\n?```\Z"
_LITERALS = {"True": "true", "False": "false", "None": "null"}
_OPENERS = "{["
_CLOSERS = "}]"


def _strip_fence(text: str) -> str:
    """Remove surrounding whitespace and a Markdown code fence from ``text``; return the rest.

    The opening ``` or ```json line and the closing ``` are each removed when present.
    """
    stripped = re.sub(_OPEN_FENCE, "", text.strip(), count=1, flags=re.IGNORECASE)
    return re.sub(_CLOSE_FENCE, "", stripped, count=1).strip()


def _skip_string(text: str, start: int) -> int:
    """Skip the JSON string opening at ``start`` in ``text``; return the index after it.

    Returns ``len(text) + 1`` when the string never closes; backslash escapes are honoured.
    """
    pos = start + 1
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == '"':
            return pos + 1
        pos += 1
    return len(text) + 1


def _matching_close(text: str, start: int) -> int:
    """Find the bracket closing the one at ``start`` in ``text``; return its index or -1.

    Brackets inside string values are not counted as structure.
    """
    depth = 0
    pos = start
    while pos < len(text):
        char = text[pos]
        if char == '"':
            pos = _skip_string(text, pos)
            continue
        if char in _OPENERS:
            depth += 1
        elif char in _CLOSERS:
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return -1


def _is_unclosed(text: str) -> bool:
    """Tell whether ``text`` ends inside a string or with an open bracket; return that flag."""
    depth = 0
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char == '"':
            pos = _skip_string(text, pos)
            if pos > len(text):
                return True
            continue
        if char in _OPENERS:
            depth += 1
        elif char in _CLOSERS:
            depth -= 1
        pos += 1
    return depth > 0


def _fix_slips(text: str) -> str:
    """Fix trailing commas and Python literals outside strings in ``text``; return the fixed text.

    String values are copied byte-for-byte; nothing else is repaired.
    """
    out: list[str] = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char == '"':
            end = _skip_string(text, pos)
            out.append(text[pos:end])
            pos = end
            continue
        if char == ",":
            rest = text[pos + 1 :].lstrip()
            if rest[:1] in ("}", "]"):
                pos += 1
                continue
        if char.isalpha() or char == "_":
            end = pos
            while end < len(text) and (text[end].isalnum() or text[end] == "_"):
                end += 1
            word = text[pos:end]
            out.append(_LITERALS.get(word, word))
            pos = end
            continue
        out.append(char)
        pos += 1
    return "".join(out)


def _loads(text: str) -> tuple[bool, Any]:
    """Decode ``text`` with the stdlib json module; return (ok, value), never raising."""
    try:
        return True, json.loads(text)
    except (ValueError, RecursionError):
        return False, None


def _read(text: str) -> tuple[bool, Any]:
    """Read the JSON value in the fence-stripped ``text`` (steps 2-3); return (ok, value)."""
    ok, value = _loads(text)
    if ok:
        return ok, value
    candidate = text
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:
        start = min(starts)
        end = _matching_close(text, start)
        if end >= 0:
            candidate = text[start : end + 1]
            ok, value = _loads(candidate)
            if ok:
                return ok, value
    return _loads(_fix_slips(candidate))


def _decode_again(value: Any) -> Any:
    """Decode ``value`` again while it is a str holding a JSON object or array; return that."""
    while isinstance(value, str):
        inner = value.strip()
        if inner[:1] not in ("{", "["):
            break
        ok, decoded = _loads(inner)
        if not ok or not isinstance(decoded, (dict, list)):
            break
        value = decoded
    return value


def parse_json(
    text: str, schema: Mapping[str, Any] | None = None, *, key: str | None = None
) -> JsonResult:
    """Parse the JSON in ``text`` (salvaging ``key``, validated by ``schema``); return a JsonResult.

    Deterministic, no model call, never raises: strips fences and prose, fixes slips outside
    strings, decodes double encoding, and salvages complete list elements of a cut-off reply.
    """
    body = _strip_fence(text)
    ok, value = _read(body)
    errors: list[str] = []
    if ok:
        value = _decode_again(value)
    elif _is_unclosed(body):
        items = salvage_items(text, key)
        value = items if key is None else {key: items}
        errors.append(f"reply was truncated; kept {len(items)} complete list elements")
    else:
        value = None
        errors.append("reply holds no parseable JSON value")
    if schema is None:
        return JsonResult(value=value, errors=errors)
    kept, problems = validate(value, schema)
    return JsonResult(value=kept, errors=[*errors, *problems])


def _list_start(text: str, key: str | None) -> int:
    """Find the "[" of the list in ``text`` (field ``key`` or the first); return its index or -1."""
    if key is None:
        return text.find("[")
    found = re.search(re.escape(json.dumps(key)) + r"\s*:\s*\[", text)
    return found.end() - 1 if found else -1


def _scalar_end(text: str, start: int) -> int:
    """Find the "," or "]" ending the scalar at ``start`` in ``text``; return its index or -1."""
    pos = start
    while pos < len(text):
        char = text[pos]
        if char == '"':
            pos = _skip_string(text, pos)
            continue
        if char in ",]":
            return pos
        pos += 1
    return -1


def salvage_items(text: str, key: str | None = None) -> list[Any]:
    """Recover the complete elements of the (possibly cut-off) JSON list in ``text``; return them.

    The list is the array of field ``key`` when given, else the first "[" after fence stripping.
    Scanning stops at the first incomplete element; nothing is ever closed by guessing.
    """
    body = _strip_fence(text)
    start = _list_start(body, key)
    items: list[Any] = []
    if start < 0:
        return items
    pos = start + 1
    while True:
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if pos >= len(body) or body[pos] == "]":
            return items
        if body[pos] in _OPENERS:
            end = _matching_close(body, pos)
            if end < 0:
                return items
            ok, element = _loads(body[pos : end + 1])
            pos = end + 1
        else:
            end = _scalar_end(body, pos)
            if end < 0:
                return items
            ok, element = _loads(body[pos:end].strip())
            pos = end
        if not ok:
            return items
        items.append(element)
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if pos >= len(body) or body[pos] != ",":
            return items
        pos += 1


_INT_TEXT = r"[+-]?[0-9]+"
_BOOL_TEXT = {"true": True, "false": False}


def _exact(value: Any, kind: str) -> bool:
    """Tell whether ``value`` already is of the JSON-Schema type ``kind``; return that flag."""
    if isinstance(value, bool):
        return kind == "boolean"
    checks: dict[str, Callable[[Any], bool]] = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int),
        "number": lambda v: isinstance(v, (int, float)),
        "null": lambda v: v is None,
    }
    check = checks.get(kind)
    return check is not None and check(value)


def _text_number(text: str) -> tuple[bool, Any]:
    """Read ``text`` (stripped) as an int, else as a finite float; return (ok, number)."""
    text = text.strip()
    if re.fullmatch(_INT_TEXT, text):
        return True, int(text)
    try:
        number = float(text)
    except ValueError:
        return False, None
    return math.isfinite(number), number


def _to_integer(value: Any) -> tuple[bool, Any]:
    """Fix ``value`` (integral float or integer text) into an int; return (ok, int)."""
    if isinstance(value, float) and value.is_integer():
        return True, int(value)
    if isinstance(value, str) and re.fullmatch(_INT_TEXT, value.strip()):
        return True, int(value.strip())
    return False, None


def _to_number(value: Any) -> tuple[bool, Any]:
    """Fix ``value`` (text of a finite number) into a number; return (ok, number)."""
    return _text_number(value) if isinstance(value, str) else (False, None)


def _to_string(value: Any) -> tuple[bool, Any]:
    """Fix ``value`` (an int or float) into its text; return (ok, text)."""
    return (True, str(value)) if isinstance(value, (int, float)) else (False, None)


def _to_boolean(value: Any) -> tuple[bool, Any]:
    """Fix ``value`` (text "true"/"false", any case, stripped) into a bool; return (ok, bool)."""
    if not isinstance(value, str):
        return False, None
    word = value.strip().lower()
    return word in _BOOL_TEXT, _BOOL_TEXT.get(word)


def _to_array(value: Any) -> tuple[bool, Any]:
    """Unwrap ``value`` (an object of one key holding an array) to that array; return (ok, list)."""
    if isinstance(value, dict) and len(value) == 1:
        inner = next(iter(value.values()))
        return isinstance(inner, list), inner
    return False, None


_FIXES: dict[str, Callable[[Any], tuple[bool, Any]]] = {
    "integer": _to_integer,
    "number": _to_number,
    "string": _to_string,
    "boolean": _to_boolean,
    "array": _to_array,
}


def _coerce(value: Any, kind: str) -> tuple[bool, Any]:
    """Apply the lossless fix turning ``value`` into JSON-Schema type ``kind``; return (ok, fixed).

    Only the fixes of the specification are made; a bool is never coerced.
    """
    fix = _FIXES.get(kind)
    if fix is None or isinstance(value, bool):
        return False, None
    return fix(value)


def _pick_type(value: Any, kinds: list[Any]) -> tuple[bool, str, Any]:
    """Choose the first of ``kinds`` that ``value`` matches exactly, else the first it coerces to.

    Returns (ok, chosen kind, possibly fixed value).
    """
    for kind in kinds:
        if _exact(value, kind):
            return True, kind, value
    for kind in kinds:
        ok, fixed = _coerce(value, kind)
        if ok:
            return True, kind, fixed
    return False, "", None


def _key_norm(key: str) -> str:
    """Normalize the object ``key`` (lower-case, stripped, "-" and " " to "_"); return it."""
    return key.strip().lower().replace("-", "_").replace(" ", "_")


def _same(left: Any, right: Any) -> bool:
    """Tell whether ``left`` equals ``right`` without a bool equalling a number; return that."""
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _check_enum(value: Any, allowed: list[Any], path: str, errors: list[str]) -> tuple[bool, Any]:
    """Match ``value`` to a member of ``allowed`` (str ignoring case/spaces); return (ok, member).

    A miss appends one message for ``path`` to ``errors``.
    """
    for member in allowed:
        if _same(value, member):
            return True, member
    if isinstance(value, str):
        wanted = value.strip().lower()
        for member in allowed:
            if isinstance(member, str) and member.strip().lower() == wanted:
                return True, member
    errors.append(f"{path}: {value!r} is not one of {allowed!r}")
    return False, None


def _check_object(
    value: dict[Any, Any], schema: Mapping[str, Any], path: str, errors: list[str]
) -> tuple[bool, Any]:
    """Validate the dict ``value`` against the object ``schema`` at ``path``; return (ok, kept).

    Keys are renamed to declared properties by spelling; failing optional properties are
    dropped, undeclared keys are kept unchanged; problems are appended to ``errors``.
    """
    properties: Mapping[str, Any] = schema.get("properties") or {}
    required = [name for name in schema.get("required") or [] if isinstance(name, str)]
    by_norm: dict[str, str] = {}
    for name in properties:
        by_norm.setdefault(_key_norm(name), name)
    renamed: dict[Any, Any] = {}
    for key, item in value.items():
        target = key
        if isinstance(key, str) and key not in properties:
            target = by_norm.get(_key_norm(key), key)
            if target in value or target in renamed:
                target = key
        renamed[target] = item
    ok = True
    kept: dict[Any, Any] = {}
    for key, item in renamed.items():
        if key not in properties:
            kept[key] = copy.deepcopy(item)
            continue
        item_ok, fixed = _check(item, properties[key], f"{path}.{key}", errors)
        if item_ok:
            kept[key] = fixed
        elif key in required:
            ok = False
    for name in required:
        if name not in renamed:
            errors.append(f"{path}: missing required property {name!r}")
            ok = False
    return ok, kept if ok else None


def _check_array(
    value: list[Any], schema: Mapping[str, Any], path: str, errors: list[str]
) -> tuple[bool, Any]:
    """Validate the list ``value`` against the array ``schema`` at ``path``; return (ok, kept).

    Failing items are dropped; minItems and maxItems are checked on the kept items and an
    array out of bounds fails itself, never truncated; problems are appended to ``errors``.
    """
    item_schema: Mapping[str, Any] = schema.get("items") or {}
    kept: list[Any] = []
    for index, item in enumerate(value):
        item_ok, fixed = _check(item, item_schema, f"{path}[{index}]", errors)
        if item_ok:
            kept.append(fixed)
    low = schema.get("minItems")
    high = schema.get("maxItems")
    if isinstance(low, int) and len(kept) < low:
        errors.append(f"{path}: {len(kept)} valid items, fewer than minItems {low}")
        return False, None
    if isinstance(high, int) and len(kept) > high:
        errors.append(f"{path}: {len(kept)} items, more than maxItems {high}")
        return False, None
    return True, kept


def _check(value: Any, schema: Mapping[str, Any], path: str, errors: list[str]) -> tuple[bool, Any]:
    """Validate ``value`` against ``schema`` at ``path``; return (ok, kept), appending problems."""
    declared = schema.get("type")
    kind = ""
    if declared is not None:
        kinds = declared if isinstance(declared, list) else [declared]
        ok, kind, fixed = _pick_type(value, kinds)
        if not ok:
            errors.append(f"{path}: expected type {declared!r}, got {type(value).__name__}")
            return False, None
        value = fixed
    if kind == "object":
        ok, value = _check_object(value, schema, path, errors)
    elif kind == "array":
        ok, value = _check_array(value, schema, path, errors)
    else:
        ok, value = True, copy.deepcopy(value)
    allowed = schema.get("enum")
    if ok and isinstance(allowed, list):
        ok, value = _check_enum(value, allowed, path, errors)
    return ok, value if ok else None


def validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Check ``value`` against ``schema`` and return the kept value with the problems found.

    Only lossless fixes are applied; failing parts are dropped; a failing root gives None.
    Each message starts with its path ("$", ".name", "[i]"); ``value`` is never mutated.
    """
    errors: list[str] = []
    _ok, kept = _check(value, schema, "$", errors)
    return kept, errors
