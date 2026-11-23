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
(``ArchRAG_Community_L{level}``) is dropped: the code chooses it at run time. A quoted Cypher
string (``'tombstone: deleted'``) is data, never a name. ``SET v += $map`` (or ``= $map``)
after a writer clause writes properties chosen at run time: the item ``<label>.*`` records that
writer. ``rename`` gives an old label or type (or one old item) its new schema name.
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
    r"(?<![\w/.-])(?P<file>(?:[\w-]+/)*[\w-]+\.py)(?::(?P<named>[A-Za-z_][\w.]*))?"
    r"|`(?P<quoted>[A-Za-z_][\w.]*)`"
    r"|(?<![\w.:/-])(?P<bare>[A-Za-z_][\w.]*)(?=\s+L\d)"  # a name followed by its lines
    r"|\bL(?P<first>\d+)(?:\s*-\s*L?(?P<last>\d+))?\b"
)
Lines = tuple[int, int]
# old file -> cited name ("": lines of the file itself) -> its line ranges (empty: all of it)
Cited = dict[str, dict[str, list[Lines]]]


def cited(evidence: str) -> Cited:
    """Return old file -> the names cited in it -> their cited lines, from evidence text.

    A file is ``<path>.py`` or ``<path>.py:<name>``; a backquoted name, or a name followed by
    its lines (``run L20-30``), after a file belongs to that file. Line ranges (``L5``,
    ``L5-9``) belong to the name before them, or to the file when no name came since. A name
    cited once without lines counts whole; a file with no name and no lines counts whole.
    """
    citations: list[tuple[str, str, list[Lines]]] = []  # (file, name, its lines)
    for m in _CITED.finditer(evidence):
        if m["file"]:
            citations.append((m["file"], m["named"] or "", []))
        elif not citations:
            continue
        elif m["first"]:
            citations[-1][2].append((int(m["first"]), int(m["last"] or m["first"])))
        else:
            citations.append((citations[-1][0], m["quoted"] or m["bare"], []))
    found: Cited = {}
    whole: set[tuple[str, str]] = set()
    for file, name, lines in citations:
        names = found.setdefault(file, {})
        if name or lines:  # a file named alone adds nothing: with no name at all it is whole
            names.setdefault(name, []).extend(lines)
            whole |= {(file, name)} if not lines else set()
    for file, name in whole:
        found[file][name] = []
    return found


def same_file(path: str, file: str) -> bool:
    """Return True when a code file's path and a cited file name the same file."""
    return path == file or path.endswith(f"/{file}") or file.endswith(f"/{path}")


def in_scope(use: str, files: Cited) -> bool:
    """Return True when a use (``<file>:<line> <function>``) sits in cited old code.

    The use's file must be cited; then it counts when the file is cited whole, when its line is
    in the file's own cited lines, or when its function is a cited name (its last part) and
    the line is in that name's cited lines, if any.
    """
    where, _, function = use.partition(" ")
    path, _, number = where.rpartition(":")
    line = int(number) if number.isdigit() else 0
    last = function.rpartition(".")[2]
    for file, names in files.items():
        if not same_file(path, file):
            continue
        if not names:
            return True
        for name, ranges in names.items():
            fits = not ranges or any(a <= line <= b for a, b in ranges)
            same = not name or function == name or last == name.rpartition(".")[2]
            if fits and same:
                return True
    return False


def rename(name: str, renames: Mapping[str, str]) -> str:
    """Return ``name`` under its new schema name (``renames``: full-match patterns).

    A pattern matching the whole item renames it; else one matching its label or type (the part
    before ``.``) renames that part. A new name that is a property (``Label.property``) takes
    the old label or type and all its properties: they became that one property.
    """
    whole = next((v for k, v in renames.items() if re.fullmatch(k, name)), None)
    if whole is not None:
        return whole
    owner, dot, rest = name.partition(".")
    new = next((v for k, v in renames.items() if re.fullmatch(k, owner)), owner)
    return new if "." in new else new + dot + rest


_QUOTED = re.compile(r"'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"")  # a Cypher string literal


def scan_text(
    text: str, writers: Sequence[str], readers: Sequence[str]
) -> list[tuple[str, str, str]]:
    """Return (item, kind, ``writer`` or ``reader``) for one query string, or [] for none."""
    keywords = sorted({*writers, *readers}, key=len, reverse=True)
    cut = re.compile(r"\b(" + "|".join(re.escape(k) for k in keywords) + r")\b")
    text = _GLUED.sub(HOLE, text)  # a name the code completes at run time is no name
    text = _QUOTED.sub("''", text)  # a quoted string is data, never a name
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
