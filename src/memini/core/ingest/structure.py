"""Structure of a file: parse code and markup into units, and cut windows for extraction.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any


def parse_structure(text: str, path: str, *, mode: str | None = None) -> dict[str, Any] | None:
    """Parse ``text`` at ``path`` with the parser for ``mode``; return its structure or None."""
    raise NotImplementedError


_DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _collect(
    node: ast.AST,
    prefix: str,
    units: list[tuple[int, int, dict[str, Any]]],
    imports: list[tuple[int, int, list[str]]],
) -> None:
    """Walk ``node``'s children under the dotted ``prefix``, appending to ``units`` and ``imports``.

    Each entry is keyed by (lineno, col_offset) so callers can sort into source order; returns None.
    """
    for child in ast.iter_child_nodes(node):
        child_prefix = prefix
        if isinstance(child, _DEFINITIONS):
            name = f"{prefix}{child.name}"
            unit = {
                "name": name,
                "kind": type(child).__name__,
                "start_line": child.lineno,
                "end_line": child.end_lineno,
            }
            units.append((child.lineno, child.col_offset, unit))
            child_prefix = f"{name}."
        elif isinstance(child, ast.Import):
            imports.append((child.lineno, child.col_offset, [a.name for a in child.names]))
        elif isinstance(child, ast.ImportFrom):
            module = "." * child.level + (child.module or "")
            imports.append((child.lineno, child.col_offset, [module]))
        _collect(child, child_prefix, units, imports)


def parse_python(text: str, path: str) -> dict[str, Any]:
    """Parse the Python source ``text`` at ``path`` with stdlib ast; return its units and imports.

    Returns a new dict with "path", "parser" ("ast"), "units" (definitions at any depth with
    qualified names, kinds and line ranges, in source order) and "imports" (module names in
    source order). Invalid source raises the SyntaxError of ``ast.parse``.
    """
    tree = ast.parse(text, path)
    units: list[tuple[int, int, dict[str, Any]]] = []
    imports: list[tuple[int, int, list[str]]] = []
    _collect(tree, "", units, imports)
    units.sort(key=lambda entry: (entry[0], entry[1]))
    imports.sort(key=lambda entry: (entry[0], entry[1]))
    return {
        "path": path,
        "parser": "ast",
        "units": [unit for _line, _col, unit in units],
        "imports": [name for _line, _col, names in imports for name in names],
    }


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
