"""Hidden tests trace to their acceptance criteria (B-orchestrator-059, owner 2026-11-29).

Owner: "it shoudl be accpetance criteria and DOD that shoud lbe produced by spec as source of tru".
51 coder disputes came from hidden tests that asserted something the spec never asked. The chain
stops at the approved Version: the spec's acceptance lines (``- <id>: Given ... Then ...`` and
``- <id> done: ...``) restate it, and every hidden test must

- name the criterion it proves (its id, e.g. ``A14`` or ``AC2``, in the test's name, docstring
  or a comment inside it), and
- assert only values that criterion, its Version line or the spec's interface states: a number
  or a string compared in an ``assert`` that none of them contains was invented by the writer.

No model call: a pure check of text.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence

# literals too common to come from a requirement (counts, flags, empty values)
_TRIVIAL: frozenset[object] = frozenset({0, 1, 2, -1, "", None})
_MIN_TEXT = 3  # a shorter string is a separator or a key fragment, not a stated value


def criteria(acceptance: str) -> dict[str, str]:
    """Return criterion id -> its text, from the spec's acceptance block (``done`` lines merged)."""
    out: dict[str, str] = {}
    for m in re.finditer(r"^\s*-\s*([A-Z]{1,3}\d+)(?: done)?:\s*(.*)$", acceptance, re.MULTILINE):
        out[m[1]] = f"{out.get(m[1], '')} {m[2]}".strip()
    return out


def _names(text: str, ids: Sequence[str]) -> list[str]:
    return [i for i in ids if re.search(rf"(?<![A-Za-z0-9]){i}(?!\d)", text, re.IGNORECASE)]


def _asserted(node: ast.FunctionDef) -> list[object]:
    """Return the literal values compared in the function's asserts (messages left out)."""
    out: list[object] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assert):
            for lit in ast.walk(sub.test):
                if isinstance(lit, ast.Constant) and not isinstance(lit.value, bytes):
                    out.append(lit.value)
    return out


def _stated(value: object, text: str) -> bool:
    if isinstance(value, bool) or value is None or value in _TRIVIAL:
        return True
    if isinstance(value, str):
        return len(value) < _MIN_TEXT or value in text
    if isinstance(value, int | float):
        forms = {repr(value), str(value)}
        if isinstance(value, float) and value.is_integer():
            forms.add(str(int(value)))
        return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", text) for f in forms)
    return True


def problems(
    acceptance: str,
    interface: str,
    version_rows: Mapping[str, str],
    tests: Mapping[str, str],
) -> list[str]:
    """Return one problem per hidden test that names no criterion or asserts an unstated value.

    ``version_rows`` maps a card id to its Version text (``enqueue.card_text``); ``tests`` maps a
    test file name to its source.
    """
    crit = criteria(acceptance)
    ids = list(crit)
    found: list[str] = []
    for name, source in tests.items():
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            found.append(f"{name}: does not parse: {exc}")
            continue
        lines = source.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test"):
                continue
            body = "\n".join(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])
            named = _names(body, ids)
            if not named:
                found.append(
                    f"{name}::{node.name} names no acceptance criterion: put the id it proves "
                    f"({', '.join(ids) or 'none in the spec'}) in its name or docstring"
                )
                continue
            allowed = " ".join(
                [interface, *(crit[i] for i in named), *(version_rows.get(i, "") for i in named)]
            )
            loose = [v for v in _asserted(node) if not _stated(v, allowed)]
            if loose:
                shown = ", ".join(dict.fromkeys(map(repr, loose)))
                found.append(
                    f"{name}::{node.name} asserts {shown}, which neither its criterion "
                    f"({', '.join(named)}), its Version line nor the interface states: assert "
                    "only what the criterion says, or the criterion must say it"
                )
    return found
