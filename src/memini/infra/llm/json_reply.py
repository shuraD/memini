"""JSON replies of an LLM: ask for JSON, parse it, salvage partial lists, validate a schema.

Skeleton (SK-3): ask_json and aask_json are implemented; the others are stubs that
later tasks implement.
"""

from __future__ import annotations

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


def parse_json(
    text: str, schema: Mapping[str, Any] | None = None, *, key: str | None = None
) -> JsonResult:
    """Parse the JSON in ``text`` (validated against ``schema``) and return the result."""
    raise NotImplementedError


def salvage_items(text: str, key: str | None = None) -> list[Any]:
    """Recover the complete items of a truncated JSON list in ``text`` and return them."""
    raise NotImplementedError


def validate(value: Any, schema: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Check ``value`` against ``schema`` and return the kept value with the problems found."""
    raise NotImplementedError
