"""Telemetry: timed spans around the steps of a flow, and an in-memory recording of them.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any


def span(name: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Time the step ``name`` with its ``fields`` and yield the span record the step fills in."""
    raise NotImplementedError


def recording(
    *, profile: Sequence[Any] = (), texts: bool = False
) -> Iterator[list[dict[str, Any]]]:
    """Record the spans of a block (with ``profile`` and ``texts``) and yield the record list."""
    raise NotImplementedError
