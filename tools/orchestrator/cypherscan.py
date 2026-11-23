"""Find the stored items an old code base writes and reads in its query strings (no model call).

Every string literal of a Python file (an f-string keeps its literal parts) that holds a clause
keyword of ``[schema_census] writer_clauses`` or ``reader_clauses`` is a query. A query is cut
at those keywords; a part after a writer clause writes what it names, a part after a reader
clause reads it. Named are: the labels of a node pattern ``(v:Label)``, the types of a
relationship pattern ``[r:TYPE]``, the keys of a property map after a pattern
``(v:Label {key: ...})``, and ``v.property`` where ``v`` is bound to labels or types in the same
query. A use is recorded as ``<file>:<line> <function>`` (the function holding the string).
Queries assembled from several variables lose their bindings: such names are not found.

Only Cypher is read: docstrings are skipped, and a string is a query only when it holds a node
or relationship pattern or starts with a clause keyword. A name glued to an f-string placeholder
(``ArchRAG_Community_L{level}``) is dropped: the code chooses it at run time. ``SET v += $map``
(or ``= $map``) after a writer clause writes properties chosen at run time: the item
``<label>.*`` records that writer. ``rename`` gives an old label or type its new schema name.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tools.orchestrator import inventory

_NODE = re.compile(r"\(\s*(\w*)\s*((?::\s*`?[A-Za-z_]\w*`?\s*)+)(\{[^}]*\})?")
_REL = re.compile(
    r"\[\s*(\w*)\s*:\s*(`?[A-Za-z_]\w*`?(?:\s*\|\s*:?\s*`?[A-Za-z_]\w*`?)*)[^\]{]*(\{[^}]*\})?"
)
_LABEL = re.compile(r"`?([A-Za-z_]\w*)`?")
_KEY = re.compile(r"([A-Za-z_]\w*)\s*:")
_PROP = re.compile(r"(?<![\w$.])([A-Za-z_]\w*)\.([A-Za-z_]\w*)")
_DYNAMIC = re.compile(r"(?<![\w$.])([A-Za-z_]\w*)\s*\+?=\s*\$")  # SET v += $map
HOLE = "\ufffc"  # an f-string placeholder in a scanned string
_GLUED = re.compile(rf"[\w`]*{HOLE}[\w`]*")
DYNAMIC = "*"  # the property name of the item that records a run-time property map


@dataclass
class Uses:
    """Where the old code writes and reads one stored item (``file:line function``)."""

    kind: str  # node, relationship, node property, relationship property
    writers: list[str] = field(default_factory=list)
    readers: list[str] = field(default_factory=list)


def _docstring(node: ast.AST) -> ast.Constant | None:
    """Return the docstring literal of a module, class or function (None: it has none)."""
    if not isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return None
    first = node.body[0] if node.body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
        return first.value if isinstance(first.value.value, str) else None
    return None


def _strings(tree: ast.AST) -> Iterator[tuple[ast.AST, str, str]]:
    """Yield every string literal (no docstring) with the qualified name of its function."""
    docs = {id(d) for n in ast.walk(tree) if (d := _docstring(n)) is not None}

    def walk(node: ast.AST, where: str) -> Iterator[tuple[ast.AST, str, str]]:
        for child in ast.iter_child_nodes(node):
            if id(child) in docs:
                continue
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                yield from walk(child, f"{where}.{child.name}".lstrip("."))
            elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                yield child, child.value, where or "<module>"
            elif isinstance(child, ast.JoinedStr):
                parts = [
                    v.value if isinstance(v, ast.Constant) else HOLE
                    for v in child.values
                    if isinstance(v, ast.Constant | ast.FormattedValue)
                ]
                yield child, "".join(str(p) for p in parts), where or "<module>"
            else:
                yield from walk(child, where)

    yield from walk(tree, "")


def _bindings(query: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Return variable -> (node or relationship, its labels or types) for one query."""
    bound: dict[str, tuple[str, tuple[str, ...]]] = {}
    for m in _NODE.finditer(query):
        if m[1]:
            bound[m[1]] = ("node", tuple(_LABEL.findall(m[2])))
    for m in _REL.finditer(query):
        if m[1]:
            bound[m[1]] = ("relationship", tuple(_LABEL.findall(m[2])))
    return bound


def _named(
    part: str, bound: dict[str, tuple[str, tuple[str, ...]]], *, writes: bool = False
) -> Iterator[tuple[str, str]]:
    """Yield (item, kind) for every stored item one clause of a query names."""
    for pattern, kind in ((_NODE, "node"), (_REL, "relationship")):
        for m in pattern.finditer(part):
            names = _LABEL.findall(m[2])
            yield from ((n, kind) for n in names)
            keys = _KEY.findall(m[3] or "")
            yield from ((f"{n}.{k}", f"{kind} property") for n in names for k in keys)
    for m in _PROP.finditer(part):
        kind, owners = bound.get(m[1], ("", ()))
        yield from ((f"{n}.{m[2]}", f"{kind} property") for n in owners)
    for m in _DYNAMIC.finditer(part) if writes else ():
        kind, owners = bound.get(m[1], ("", ()))
        yield from ((f"{n}.{DYNAMIC}", f"{kind} property") for n in owners)


def is_cypher(text: str, keywords: Sequence[str]) -> bool:
    """Return True when ``text`` reads as a query: a pattern, or a clause keyword first."""
    first = re.match(r"\s*(" + "|".join(re.escape(k) for k in keywords) + r")\b", text)
    return bool(_NODE.search(text) or _REL.search(text) or (keywords and first))


_CITED = re.compile(
    r"(?<![\w/.-])((?:[\w-]+/)*[\w-]+\.py)(?::([A-Za-z_][\w.]*))?|`([A-Za-z_][\w.]*)`"
)


def cited(evidence: str) -> dict[str, set[str]]:
    """Return old file -> the names cited in it (none: the whole file) from evidence text.

    A file is ``<path>.py`` or ``<path>.py:<name>``; a backquoted name after a file belongs to
    that file (``src/a.py`` L3, ``load`` L9).
    """
    found: dict[str, set[str]] = {}
    current = ""
    for m in _CITED.finditer(evidence):
        if m[1]:
            current = m[1]
            found.setdefault(current, set()).update([m[2]] if m[2] else [])
        elif current:
            found[current].add(m[3])
    return found


def in_scope(use: str, files: Mapping[str, set[str]]) -> bool:
    """Return True when a use (``<file>:<line> <function>``) sits in a cited file or function."""
    where, _, function = use.partition(" ")
    path = where.rpartition(":")[0]
    for file, names in files.items():
        same = path == file or path.endswith(f"/{file}") or file.endswith(f"/{path}")
        last = {n.rpartition(".")[2] for n in names}
        if same and (not names or function in names or function.rpartition(".")[2] in last):
            return True
    return False


def rename(name: str, renames: Mapping[str, str]) -> str:
    """Return ``name`` with its label or type (the part before ``.``) under its new name."""
    owner, dot, rest = name.partition(".")
    new = next((v for k, v in renames.items() if re.fullmatch(k, owner)), owner)
    return new + dot + rest


def scan_text(
    text: str, writers: Sequence[str], readers: Sequence[str]
) -> list[tuple[str, str, str]]:
    """Return (item, kind, ``writer`` or ``reader``) for one query string, or [] for none."""
    keywords = sorted({*writers, *readers}, key=len, reverse=True)
    cut = re.compile(r"\b(" + "|".join(re.escape(k) for k in keywords) + r")\b")
    text = _GLUED.sub(HOLE, text)  # a name the code completes at run time is no name
    marks = list(cut.finditer(text))
    if not marks or not is_cypher(text, keywords):
        return []
    bound = _bindings(text)
    found: list[tuple[str, str, str]] = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        role = "writer" if m[1] in writers else "reader"
        named = _named(text[m.end() : end], bound, writes=role == "writer")
        found += [(item, kind, role) for item, kind in named]
    return found


def scan(
    base: Path, skip: Sequence[str], writers: Sequence[str], readers: Sequence[str]
) -> dict[str, Uses]:
    """Return item -> its old writers and readers, from every code file under ``base``."""
    out: dict[str, Uses] = {}
    for path in inventory.code_files(base, skip):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        rel = path.relative_to(base).as_posix()
        for node, text, function in _strings(tree):
            at = f"{rel}:{getattr(node, 'lineno', 0)} {function}"
            for item, kind, role in scan_text(text, writers, readers):
                uses = out.setdefault(item, Uses(kind))
                target = uses.writers if role == "writer" else uses.readers
                if at not in target:
                    target.append(at)
    return out
