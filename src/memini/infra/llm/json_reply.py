"""JSON replies of an LLM: ask for JSON, parse it, salvage partial lists, validate a schema.

Skeleton (SK-3): ask_json, aask_json, parse_json and salvage_items are implemented;
validate is a stub that a later task implements.
"""

from __future__ import annotations

import json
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


def validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Check ``value`` against ``schema`` and return the kept value with the problems found."""
    raise NotImplementedError
