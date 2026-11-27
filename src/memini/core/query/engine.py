"""The query engine: classify a question, route it, retrieve and answer.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

import re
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


def _tokens(text: str) -> list[str]:
    """Split ``text`` into lowercased word tokens (runs of word characters) and return them."""
    return re.findall(r"\w+", text.lower())


def _holds(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    """Tell whether ``phrase`` appears as consecutive items of ``tokens``; empty never does."""
    size = len(phrase)
    if size == 0:
        return False
    return any(list(tokens[i : i + size]) == list(phrase) for i in range(len(tokens) - size + 1))


def classify_by_keywords(question: str, vocabulary: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Classify ``question`` by the ``vocabulary`` words it holds and return the class.

    A key ``FIELD:VALUE`` is a category of a classification field; a key without ``:`` is an
    entity kind whose words are its known names. Matching is case-insensitive on whole word
    sequences. Each field gets the value with the most distinct matched words (first in
    vocabulary order on a tie, ``None`` if none, digit-only values as ``int``); ``kinds`` and
    ``keywords`` are the sorted matched kinds and words. No model is called.
    """
    tokens = _tokens(question)
    best: dict[str, tuple[int, str | None]] = {}
    kinds: set[str] = set()
    matched: set[str] = set()
    for key, words in vocabulary.items():
        hits = {w.strip() for w in words if _holds(tokens, _tokens(w))}
        matched |= hits
        field, sep, value = (part.strip() for part in key.partition(":"))
        if not sep:
            if hits:
                kinds.add(key.strip())
            continue
        if not field or not value:
            continue
        count, _ = best.setdefault(field, (0, None))
        if len(hits) > count:
            best[field] = (len(hits), value)
    result: dict[str, Any] = {"classifier": "keywords"}
    for field, (_, picked) in best.items():
        result[field] = (
            int(picked) if picked is not None and re.fullmatch(r"[0-9]+", picked) else picked
        )
    result["kinds"] = sorted(kinds)
    result["keywords"] = sorted(matched)
    return result


def route_question(question: str, params: Mapping[str, Any], *, forced: str | None = None) -> str:
    """Choose the retrieval route of ``question`` from ``params`` (or ``forced``); return it."""
    raise NotImplementedError
