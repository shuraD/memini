"""The benchmark extension: time indexing, memory, query and load on a corpus.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from memini.infra.graph.store import GraphStore


def run_bench(
    store: GraphStore,
    corpus: Path,
    *,
    project: str | None = None,
    sections: Sequence[str] = ("index", "memory", "query"),
    limit: int = 200,
    engine_questions: Path | None = None,
) -> dict[str, Any]:
    """Run the benchmark ``sections`` on ``corpus`` and return the report."""
    raise NotImplementedError


def bench_index(store: GraphStore, scope: str, items: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Time the indexing of ``items`` into ``scope`` and return the measurements."""
    raise NotImplementedError


def bench_memory(
    store: GraphStore,
    scope: str,
    items: Sequence[tuple[str, str]],
    *,
    checkpoints: Sequence[int] = (50, 100, 200),
) -> dict[str, Any]:
    """Time memory writes of ``items`` at ``checkpoints`` and return the measurements."""
    raise NotImplementedError


def bench_query(
    store: GraphStore, scope: str, *, engine_questions: Path | None = None
) -> dict[str, Any]:
    """Time the questions of ``engine_questions`` on ``scope`` and return the measurements."""
    raise NotImplementedError


def bench_load(store: GraphStore, scope: str, *, sections: Sequence[str]) -> dict[str, Any]:
    """Run ``sections`` under concurrent load on ``scope`` and return the measurements."""
    raise NotImplementedError
