"""Ingestion of a file tree: walk the files, detect documents, chunk them, index the artifacts.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from memini.infra.graph.store import GraphStore


def ingest_tree(
    store: GraphStore | None,
    root: Path,
    scope: str,
    *,
    project: str,
    limit: int = 0,
    verify: bool = False,
    categorize_only: Path | None = None,
    retire_reason: str | None = None,
) -> dict[str, int]:
    """Ingest the files under ``root`` into ``scope`` of ``project`` and return the counts."""
    raise NotImplementedError


def walk_files(
    root: Path, *, extensions: Sequence[str], skip_dirs: Sequence[str], limit: int = 0
) -> list[tuple[Path, str]]:
    """List up to ``limit`` files under ``root`` with ``extensions``; return (path, text) pairs."""
    raise NotImplementedError


def detect_document(text: str, path: str) -> dict[str, str]:
    """Detect the document kind of ``text`` at ``path`` and return its descriptive fields."""
    raise NotImplementedError


def chunk_text(text: str, max_chars: int = 4000) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters and return them."""
    raise NotImplementedError


def index_artifacts(
    store: GraphStore,
    scope: str,
    artifacts: Sequence[Mapping[str, Any]],
    *,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Write ``artifacts`` and their chunks into ``scope`` with ``workers``; return the records."""
    raise NotImplementedError
