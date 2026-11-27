"""No-hard-coding gate: a value the configuration defines must not be a literal in code.

Owner 2026-11-25. Every code change is checked that it takes configured values from the
configuration and does not write them again. Settings: ``[gates.no_hardcoding]`` in
``config/gates.toml``. The forbidden terms are derived from the files that config names and are
never listed here:

- **word terms** (a whole word inside a literal): the project name, schema labels and
  relationship types, store names, hosts and ports of the env examples, the configured extra words;
- **exact terms** (a literal equal to the term): schema property names and allowed values, every
  string value under the store tables. Short generic words would flood prose, so they must be
  the whole literal.

Scope: ``*.py`` (string literals, docstrings excluded) and prompt ``*.txt`` (word terms, every
line) under the code roots; ``allow_paths`` are skipped. A line is waived only by an inline
``<waiver>: <owner approval id>`` marker, and the waiver is reported.

Modes::

    python -m tools.ci.no_hardcoding --staged        # added lines of the staged diff (pre-commit)
    python -m tools.ci.no_hardcoding --base REF      # added lines of REF...HEAD (CI); ROOT = all
    python -m tools.ci.no_hardcoding --all           # report the whole tree, never fails

Exit codes: 0 clean (or ``--all``), 1 findings, 2 usage or configuration error. Output names
``file:line``, the literal and the config key that defines it.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

_GIT = shutil.which("git") or "git"
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # git's empty tree: ROOT diffs against it
_SECRET_KEY = re.compile(r"PASS|SECRET|TOKEN|KEY", re.IGNORECASE)
_HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")
_MIN_TERM = 3
_SHORT = 5  # a schema property name shorter than this is common prose
CONFIG_PATH = Path("config/gates.toml")


class GateConfigError(Exception):
    """The gate cannot run as configured (exit 2)."""


@dataclass(frozen=True)
class Term:
    """One forbidden value and the config key that defines it."""

    text: str
    origin: str
    exact: bool  # True: the whole literal must equal it; False: a whole word inside a literal
    fold: bool = False  # case-insensitive word match
    roots: tuple[str, ...] = ()  # only files under these roots are checked; empty = every root
    in_query: bool = False  # a short or common word: counts only inside a store query string

    def applies(self, path: str) -> bool:
        """Return True when this term is checked in ``path``."""
        return not self.roots or path.startswith(self.roots)

    def hits(self, literal: str, query: re.Pattern[str] | None = None) -> bool:
        """Return True when ``literal`` writes this term (``query`` recognises a store query)."""
        if self.in_query:
            if query is None or not query.search(literal):
                return False
            # a word called like a function is the query language's own (Cypher labels(n))
            word = rf"(?<!\w){re.escape(self.text)}(?!\w)(?!\s*\()"
            return re.search(word, literal) is not None
        if self.exact:
            return literal == self.text
        flags = re.IGNORECASE if self.fold else 0
        return re.search(rf"(?<!\w){re.escape(self.text)}(?!\w)", literal, flags) is not None


@dataclass(frozen=True)
class Finding:
    """One hit: where, the literal, the config key, and the waiver id when waived."""

    path: str
    line: int
    literal: str
    origin: str
    waived_by: str = ""

    def __str__(self) -> str:
        """Render as ``file:line: literal 'x' defined by <key>``."""
        out = f"{self.path}:{self.line}: literal {self.literal!r} is defined in {self.origin}"
        return f"{out} [waived by {self.waived_by}]" if self.waived_by else out


@dataclass
class Settings:
    """The ``[gates.no_hardcoding]`` section."""

    roots: list[str]
    extensions: list[str]
    allow_paths: list[str]
    waiver: str
    terms: list[Term] = field(default_factory=list)
    query: re.Pattern[str] | None = None  # recognises a string of the store query language


# ------------------------------------------------------------------ deriving the terms
def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as err:
        msg = f"configured file not readable: {path}"
        raise GateConfigError(msg) from err


def _dig(data: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        data = data.get(part) if isinstance(data, dict) else None
    return data


def _strings(value: Any, key: str) -> Iterator[tuple[str, str]]:
    """Yield ``(string, key path)`` of every string inside ``value`` (dicts and lists walked)."""
    if isinstance(value, str):
        yield value, key
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(v, f"{key}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _strings(v, f"{key}[{i}]")


def project_terms(files: Iterable[str], root: Path) -> list[Term]:
    """Return the project name of each pyproject-style file."""
    out = []
    for name in files:
        data = tomllib.loads(_read(root / name))
        value = _dig(data, "project.name")
        if isinstance(value, str):
            out.append(Term(value, f"{name} project.name", exact=False, fold=True))
    return out


def schema_terms(
    files: Iterable[str],
    root: Path,
    roots: tuple[str, ...] = (),
    common: frozenset[str] = frozenset(),
) -> list[Term]:
    """Labels and relationship types (words); property names and allowed values (exact).

    A property name shorter than ``_SHORT`` characters, or listed in ``common``, is a
    query-only term: it counts inside a store query string, never as a whole literal.
    """
    out: list[Term] = []
    for name in files:
        data = yaml.safe_load(_read(root / name)) or {}
        for section in ("nodes", "relationships"):
            for label, raw in (data.get(section) or {}).items():
                out.append(Term(str(label), f"{name} {section}.{label}", exact=False, roots=roots))
                entry = raw or {}
                for prop in entry.get("properties") or ():
                    word = str(prop)
                    weak = len(word) < _SHORT or word in common
                    where = f"{name} {section}.{label}.properties"
                    out.append(Term(word, where, exact=not weak, roots=roots, in_query=weak))
                for prop, allowed in (entry.get("values") or {}).items():
                    where = f"{name} {section}.{label}.values.{prop}"
                    out += [Term(str(v), where, exact=True, roots=roots) for v in allowed or ()]
    return out


def store_terms(files: Iterable[str], tables: Iterable[str], root: Path) -> list[Term]:
    """Store names (words) and every string under a store table (exact)."""
    out: list[Term] = []
    for name in files:
        data = tomllib.loads(_read(root / name))
        for table in tables:
            for store, entry in (_dig(data, table) or {}).items():
                out.append(Term(str(store), f"{name} {table}.{store}", exact=False, fold=True))
                out += [
                    Term(text, f"{name} {key}", exact=True)
                    for text, key in _strings(entry, f"{table}.{store}")
                ]
    return out


def env_terms(files: Iterable[str], root: Path) -> list[Term]:
    """Hosts and ports of the KEY=URL lines of the env examples (secret-looking keys skipped)."""
    out: list[Term] = []
    for name in files:
        path = root / name
        if not path.is_file():
            continue  # an example file is optional
        for raw in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = raw.partition("=")
            if not sep or key.lstrip().startswith("#") or _SECRET_KEY.search(key):
                continue
            value = value.strip().strip("\"'")
            try:
                parts = urlsplit(value if "://" in value else f"//{value}")
                host, port = parts.hostname, parts.port
            except ValueError:
                continue
            if host and (parts.scheme or port):
                out.append(Term(host, f"{name} {key.strip()} (host)", exact=False, fold=True))
            if port:
                out.append(Term(str(port), f"{name} {key.strip()} (port)", exact=False))
    return out


def query_pattern(stores: Iterable[Term], extra: Iterable[str]) -> re.Pattern[str] | None:
    """Build the pattern that recognises a store query: its keywords, derived plus configured.

    The derived keywords are the first words of the multi-word, upper-case-led store strings
    (such as the configured queries); ``extra`` are the configured ``query_markers``.
    """
    words = {t.text.split()[0] for t in stores if " " in t.text and t.text.split()[0].isupper()}
    words |= set(extra)
    if not words:
        return None
    return re.compile(rf"(?<!\w)(?:{'|'.join(sorted(map(re.escape, words)))})(?!\w)")


def load_settings(root: Path, config: Path = CONFIG_PATH) -> Settings:
    """Read the gate config and derive the forbidden terms; refuse a config with none."""
    data = tomllib.loads(_read(root / config))
    cfg = (data.get("gates") or {}).get("no_hardcoding")
    if not isinstance(cfg, dict):
        msg = f"{config}: no [gates.no_hardcoding] section"
        raise GateConfigError(msg)

    def lst(key: str) -> list[str]:
        return [str(x) for x in cfg.get(key) or ()]

    stores = store_terms(lst("store_config_files"), lst("store_tables"), root)
    schema = schema_terms(
        lst("schema_files"), root, tuple(lst("schema_roots")), frozenset(lst("common_words"))
    )
    terms = (
        project_terms(lst("project_files"), root)
        + schema
        + stores
        + env_terms(lst("env_examples"), root)
        + [Term(w, f"{config} words", exact=False, fold=True) for w in lst("words")]
    )
    unique: dict[tuple[str, bool], Term] = {}
    for t in terms:
        if len(t.text) >= _MIN_TERM:
            unique.setdefault((t.text, t.exact), t)
    if not unique:
        msg = "no forbidden terms derived: a gate with no terms proves nothing"
        raise GateConfigError(msg)
    return Settings(
        roots=lst("roots"),
        extensions=lst("extensions"),
        allow_paths=lst("allow_paths"),
        waiver=str(cfg.get("waiver", "")),
        terms=list(unique.values()),
        query=query_pattern(stores, lst("query_markers")),
    )


# ------------------------------------------------------------------ scanning
def in_scope(path: str, s: Settings) -> bool:
    """Return True when ``path`` is code or prompt text under a root and not an allowed place."""
    if not any(path.startswith(r) for r in s.roots) or not path.endswith(tuple(s.extensions)):
        return False
    return not any(path.startswith(a) or fnmatch.fnmatch(path, a) for a in s.allow_paths)


def _docstrings(tree: ast.AST) -> set[int]:
    """Return ``id`` of every docstring constant node."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def _waiver(s: Settings, line: str) -> str:
    m = re.search(rf"{re.escape(s.waiver)}:\s*(\S+)", line) if s.waiver else None
    return m.group(1) if m else ""


def _placeholders(tree: ast.AST, lines: list[str]) -> dict[int, list[tuple[int, int]]]:
    """Return, per line, the column spans of f-string placeholders (``{expr}``) on it."""
    out: dict[int, list[tuple[int, int]]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FormattedValue):
            continue
        first, last = node.lineno, node.end_lineno or node.lineno
        for n in range(first, last + 1):
            start = node.col_offset if n == first else 0
            stop = (node.end_col_offset or 0) if n == last else len(lines[n - 1].encode())
            out.setdefault(n, []).append((start, stop))
    return out


def _blank(line: str, spans: Iterable[tuple[int, int]]) -> str:
    """Return ``line`` with the byte column ``spans`` replaced by spaces."""
    raw = bytearray(line.encode())
    for start, stop in spans:
        raw[start:stop] = b" " * (stop - start)
    return raw.decode(errors="replace")


def scan_python(path: str, text: str, added: set[int] | None, s: Settings) -> list[Finding]:
    """Return the findings in string literals of ``text`` on ``added`` lines (None = all)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []  # the lint gates report broken syntax
    lines = text.splitlines()
    skip = _docstrings(tree)
    holes = _placeholders(tree, lines)
    out: list[Finding] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)) or id(node) in skip:
            continue
        end = node.end_lineno or node.lineno
        for n in range(node.lineno, end + 1):
            if added is not None and n not in added:
                continue
            # a one-line literal is matched by its value; a multi-line one by each added line
            # (an f-string's {placeholders} are code, not literal text: they are blanked)
            probe = node.value if end == node.lineno else _blank(lines[n - 1], holes.get(n, ()))
            for term in s.terms:
                if term.applies(path) and term.hits(probe, s.query):
                    out.append(Finding(path, n, term.text, term.origin, _waiver(s, lines[n - 1])))
    return out


def scan_prompt(path: str, text: str, added: set[int] | None, s: Settings) -> list[Finding]:
    """Return the word-term findings on ``added`` lines of a prompt text (None = all)."""
    out: list[Finding] = []
    for n, line in enumerate(text.splitlines(), start=1):
        if added is not None and n not in added:
            continue
        out += [
            Finding(path, n, t.text, t.origin, _waiver(s, line))
            for t in s.terms
            if not t.exact and not t.in_query and t.applies(path) and t.hits(line)
        ]
    return out


def scan_file(path: str, text: str, added: set[int] | None, s: Settings) -> list[Finding]:
    """Scan one in-scope file; duplicates (same line, same term) are reported once."""
    scan = scan_python if path.endswith(".py") else scan_prompt
    seen = set()
    out = []
    for f in scan(path, text, added, s):
        if (f.line, f.literal, f.origin) not in seen:
            seen.add((f.line, f.literal, f.origin))
            out.append(f)
    return out


# ------------------------------------------------------------------ git
def _git(root: Path, *args: str) -> str:
    done = subprocess.run(  # noqa: S603 - fixed git binary, argument list, no shell
        [_GIT, *args], cwd=root, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        msg = f"git {args[0]} failed: {done.stderr.strip()}"
        raise GateConfigError(msg)
    return done.stdout


def parse_added_lines(diff: str) -> dict[str, set[int]]:
    """Return ``{path: added line numbers}`` of a ``-U0`` diff."""
    out: dict[str, set[int]] = {}
    path = ""
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[4:].removeprefix("b/") if raw != "+++ /dev/null" else ""
        elif path and (m := _HUNK.match(raw)):
            start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            out.setdefault(path, set()).update(range(start, start + count))
    return out


def run(root: Path, mode: str, base: str, s: Settings) -> list[Finding]:
    """Collect the findings for ``mode`` (``staged``, ``base`` or ``all``)."""
    findings: list[Finding] = []
    if mode == "all":
        for path in _git(root, "ls-files").splitlines():
            if in_scope(path, s) and (root / path).is_file():
                text = (root / path).read_text(encoding="utf-8", errors="replace")
                findings += scan_file(path, text, None, s)
        return findings
    if mode == "staged":
        diff = _git(
            root, "diff", "--cached", "-U0", "--no-color", "--no-renames", "--diff-filter=AM"
        )
        rev = ""  # ``git show :path`` is the index
    else:
        span = [_EMPTY_TREE, "HEAD"] if base == "ROOT" else [f"{base}...HEAD"]
        diff = _git(root, "diff", "-U0", "--no-color", "--no-renames", "--diff-filter=AM", *span)
        rev = "HEAD"
    for path, lines in parse_added_lines(diff).items():
        if in_scope(path, s):
            text = _git(root, "show", f"{rev}:{path}")
            findings += scan_file(path, text, lines, s)
    return findings


def top_files(findings: Iterable[Finding], n: int = 10) -> list[tuple[str, int]]:
    """Return the ``n`` files with the most findings."""
    return Counter(f.path for f in findings).most_common(n)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(prog="no_hardcoding")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="added lines of the staged diff")
    mode.add_argument("--base", metavar="REF", help="added lines of REF...HEAD (ROOT = all)")
    mode.add_argument("--all", action="store_true", help="report the whole tree, never fail")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    args = parser.parse_args(argv)
    try:
        s = load_settings(args.root)
        which = "all" if args.all else "staged" if args.staged else "base"
        findings = run(args.root, which, args.base or "", s)
    except (GateConfigError, tomllib.TOMLDecodeError, yaml.YAMLError) as err:
        print(f"no_hardcoding: {err}", file=sys.stderr)
        return 2
    for f in findings:
        print(f)
    open_ = [f for f in findings if not f.waived_by]
    if args.all:
        print(f"no_hardcoding: {len(findings)} existing hit(s) (report mode)")
        for path, count in top_files(findings):
            print(f"  {count:5d}  {path}")
        return 0
    print(f"no_hardcoding: {len(open_)} violation(s), {len(findings) - len(open_)} waived")
    return 1 if open_ else 0


if __name__ == "__main__":
    sys.exit(main())
