"""JSON replies of an LLM: ask for JSON, parse it, salvage partial lists, validate a schema.

Skeleton (SK-3): every function is a stub; later tasks implement them.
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


def ask_json(
    ask: Callable[[str], str],
    prompt: str,
    schema: Mapping[str, Any],
    *,
    key: str | None = None,
) -> JsonResult:
    """Ask ``ask`` with ``prompt`` for JSON matching ``schema`` and return the parsed result."""
    raise NotImplementedError


async def aask_json(
    ask: Callable[[str], Awaitable[str]],
    prompt: str,
    schema: Mapping[str, Any],
    *,
    key: str | None = None,
) -> JsonResult:
    """Await ``ask`` with ``prompt`` for JSON matching ``schema`` and return the parsed result."""
    raise NotImplementedError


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
