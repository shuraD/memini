"""Categorisation of ingested files: outlines, categories from the vocabulary, and personas.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def categorize_files(
    files: Sequence[tuple[Path, str]],
    vocabulary: Mapping[str, Sequence[str]],
    *,
    retire_reason: str | None = None,
) -> list[dict[str, Any]]:
    """Categorise ``files`` against ``vocabulary`` and return one category record per file."""
    raise NotImplementedError


def build_outline(text: str, path: str, budget: int) -> str:
    """Build an outline of ``text`` at ``path`` within ``budget`` characters and return it."""
    raise NotImplementedError


def generate_persona(path: str, text: str, domains: Sequence[str]) -> dict[str, Any]:
    """Generate the extraction persona for the file ``path`` in ``domains`` and return it."""
    raise NotImplementedError


def load_personas(*, retire_reason: str | None = None) -> list[dict[str, Any]]:
    """Load the stored personas (retiring those for ``retire_reason``) and return them."""
    raise NotImplementedError
