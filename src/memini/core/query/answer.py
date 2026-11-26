"""Answering: filter the retrieved results, build the context, generate and score the answer.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def filter_results(
    results: Sequence[Mapping[str, Any]], question: str, *, route: str
) -> list[dict[str, Any]]:
    """Keep the ``results`` relevant to ``question`` on ``route`` and return them."""
    raise NotImplementedError


def build_context(results: Sequence[Mapping[str, Any]], *, route: str) -> str:
    """Render ``results`` of ``route`` as the LLM context text and return it."""
    raise NotImplementedError


def generate_answer(
    question: str, context: str, results: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
) -> dict[str, Any]:
    """Generate the answer to ``question`` from ``context`` and return it with its sources."""
    raise NotImplementedError


def confidence(results: Sequence[Mapping[str, Any]]) -> float:
    """Score the confidence of an answer from its ``results`` and return it."""
    raise NotImplementedError


def render_table(question: str, results: Sequence[Mapping[str, Any]]) -> str:
    """Render ``results`` as a table answering ``question`` and return the text."""
    raise NotImplementedError
