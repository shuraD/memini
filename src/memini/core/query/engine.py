"""The query engine: classify a question, route it, retrieve and answer.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.infra.graph.store import GraphStore


def answer_question(
    store: GraphStore,
    question: str,
    *,
    scope: str,
    mode: str | None = None,
    style: str = "chat",
    deep: bool = False,
    roles: bool = False,
    context_only: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer ``question`` from the graph of ``scope`` and return the answer record."""
    raise NotImplementedError


def classify_question(
    question: str, vocabulary: Mapping[str, Sequence[str]], *, use_llm: bool = True
) -> dict[str, Any]:
    """Classify ``question`` against ``vocabulary`` (with the LLM if allowed); return the class."""
    raise NotImplementedError


def classify_by_keywords(question: str, vocabulary: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Classify ``question`` by the ``vocabulary`` words it holds and return the class."""
    raise NotImplementedError


def route_question(question: str, params: Mapping[str, Any], *, forced: str | None = None) -> str:
    """Choose the retrieval route of ``question`` from ``params`` (or ``forced``); return it."""
    raise NotImplementedError
