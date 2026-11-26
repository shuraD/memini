"""Structure of a file: parse code and markup into units, and cut windows for extraction.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def parse_structure(text: str, path: str, *, mode: str | None = None) -> dict[str, Any] | None:
    """Parse ``text`` at ``path`` with the parser for ``mode``; return its structure or None."""
    raise NotImplementedError


def parse_python(text: str, path: str) -> dict[str, Any]:
    """Parse the Python source ``text`` at ``path`` and return its structure."""
    raise NotImplementedError


def parse_javascript(text: str, path: str) -> dict[str, Any]:
    """Parse the JavaScript source ``text`` at ``path`` and return its structure."""
    raise NotImplementedError


def parse_tree_sitter(text: str, path: str) -> dict[str, Any]:
    """Parse ``text`` at ``path`` with its tree-sitter grammar and return its structure."""
    raise NotImplementedError


def parse_markup(text: str, path: str) -> dict[str, Any]:
    """Parse the markup ``text`` at ``path`` into sections and return its structure."""
    raise NotImplementedError


def cut_windows(
    text: str,
    file_type: str,
    budget: int,
    *,
    spans: Sequence[tuple[int, int, int]] = (),
    structure_aligned: bool = False,
) -> list[dict[str, Any]]:
    """Cut ``text`` into windows of at most ``budget`` (along ``spans``) and return them."""
    raise NotImplementedError


def prefetch_grammars(languages: Sequence[str] = (), *, check: bool = False) -> dict[str, Any]:
    """Fetch (or only check) the grammars of ``languages`` and return their status."""
    raise NotImplementedError
