"""The code-graph extension: ingest an exported code graph, judge its guards, analyse it.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from memini.infra.graph.store import GraphStore


def ingest_code_graph(
    store: GraphStore,
    scope: str,
    graph_json: Path,
    *,
    joern_dir: Path | None = None,
    judge: bool = False,
) -> dict[str, Any]:
    """Ingest the code graph file ``graph_json`` into ``scope`` and return the report."""
    raise NotImplementedError


def judge_guards(store: GraphStore, scope: str, *, limit: int = 0) -> int:
    """Judge up to ``limit`` code guards of ``scope`` and return how many were judged."""
    raise NotImplementedError


def backfill_code_graph(
    store: GraphStore, scope: str, graph_json: Path, *, guards: bool = False
) -> dict[str, int]:
    """Backfill missing code nodes of ``scope`` from ``graph_json`` and return the counts."""
    raise NotImplementedError


def analyze_code_graph(
    question: str,
    *,
    store: GraphStore | None = None,
    scope: str | None = None,
    graph_json: Path | None = None,
    sample: int = 8,
) -> dict[str, Any]:
    """Answer the code ``question`` from the graph or ``graph_json`` and return the analysis."""
    raise NotImplementedError
