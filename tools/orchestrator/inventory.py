"""The capability inventory: what the environment, the standard library and the data stores provide.

``build`` writes ``<state_dir>/inventory/capabilities.json`` (everything) and ``SUMMARY.md`` (one
short block per package). Library code is read with ``ast`` from its source files, never
imported or run: per module, every public class, function and method with its signature and
the first line of its docstring, and the other public names it binds. A compiled module with no
source is listed as ``compiled`` (its attributes cannot be listed). A data store of
``[inventory.stores]`` is asked its configured read-only queries through its installed driver,
only when its URI variable is set and names this machine; one that cannot be reached is
recorded with the error.

``check_names`` resolves dotted names against the inventory and the repository's own sources:
an entry is cited as ``<distribution>/<module>:<name>`` (the standard library's distribution is
``stdlib``) or ``<store>:<name>``.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import json
import logging
import os
import re
import sys
import sysconfig
import tomllib
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from fnmatch import fnmatch
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from tools.orchestrator.config import Config, Interface, Store

STDLIB = "stdlib"
_DOC = 160  # characters kept of a docstring's first line
_TOPS = 10  # top modules a summary block names
_Def = ast.FunctionDef | ast.AsyncFunctionDef
Names = dict[str, dict[str, str]]  # name (Class.method for a method) -> kind, signature, doc
Index = dict[str, Names | None]  # module -> its names; None: compiled, attributes not listed
_CITE = re.compile(r"(?<![\w/.:-])([A-Za-z0-9][\w.-]*)/([A-Za-z_][\w.]*):([A-Za-z_][\w.]*)")
_DOTTED = re.compile(r"(?<![\w/.:-])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_SHOW = re.compile(r"\bSHOW(?: [A-Z]+)+")
_SHOW_END = ("YIELD", "WHERE")


def paths(cfg: Config) -> tuple[Path, Path]:
    """Return the full inventory file and its summary."""
    folder = cfg.state_dir / "inventory"
    return folder / "capabilities.json", folder / "SUMMARY.md"


def _norm(name: str) -> str:
    """Return a distribution name in its normalized form (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


# ------------------------------------------------------------------ reading source with ast
def _blocks(node: ast.stmt) -> list[ast.stmt]:
    """Return the statements of a module-level if or try (they still bind module names)."""
    if isinstance(node, ast.If):
        return [*node.body, *node.orelse]
    if isinstance(node, ast.Try | ast.TryStar):
        handlers = [s for h in node.handlers for s in h.body]
        return [*node.body, *node.orelse, *node.finalbody, *handlers]
    return []


def _bound(node: ast.stmt) -> list[str]:
    """Return the names a module-level statement binds that is not a def or a class."""
    if isinstance(node, ast.Import):
        return [a.asname or a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [a.asname or a.name for a in node.names]  # "*": names that cannot be listed
    targets = node.targets if isinstance(node, ast.Assign) else []
    targets += [node.target] if isinstance(node, ast.AnnAssign | ast.AugAssign) else []
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _doc(node: ast.AST) -> str:
    """Return the first line of a def's or class's docstring, cut short; empty when none."""
    doc = ast.get_docstring(node) if isinstance(node, _Def | ast.ClassDef) else None
    return (doc or "").strip().split("\n", 1)[0][:_DOC]


def _api(body: Iterable[ast.stmt], prefix: str = "") -> Names:
    """Return the public classes, functions, methods and (at module level) other names."""
    out: Names = {}
    for node in body:
        if not prefix:
            out.update(_api(_blocks(node)))
        if isinstance(node, _Def) and (not node.name.startswith("_") or node.name == "__getattr__"):
            sig = f"def {node.name}({ast.unparse(node.args)})"
            sig += f" -> {ast.unparse(node.returns)}" if node.returns else ""
            out[prefix + node.name] = {"kind": "function", "signature": sig, "doc": _doc(node)}
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            sig = f"class {node.name}({bases})"
            out[prefix + node.name] = {"kind": "class", "signature": sig, "doc": _doc(node)}
            out.update(_api(node.body, f"{prefix}{node.name}."))
        elif not prefix:
            for name in _bound(node):
                if not name.startswith("_"):
                    out.setdefault(name, {"kind": "name"})
    return out


def _parse(path: Path) -> ast.Module | None:
    """Return the parsed source file, or None when it does not parse."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # old escape sequences in library code
            return ast.parse(path.read_bytes())
    except (SyntaxError, ValueError, OSError, RecursionError):
        return None


def _module_name(rel: tuple[str, ...]) -> str | None:
    """Return the import name of a source file from its path parts, or None when it has none."""
    stem = rel[-1].split(".")[0]
    parts = (*rel[:-1], stem) if stem != "__init__" else rel[:-1]
    return ".".join(parts) if parts and all(p.isidentifier() for p in parts) else None


def _read(files: Mapping[str, list[Path]], compiled: Iterable[str]) -> dict[str, Any]:
    """Return the modules' names, the compiled modules and the files that do not parse."""
    modules: dict[str, Names] = {}
    bad: list[str] = []
    for name, sources in sorted(files.items()):
        for src in sources:
            tree = _parse(src)
            if tree is None:
                bad.append(str(src))
            else:
                modules.setdefault(name, {}).update(_api(tree.body))
    return {
        "modules": modules,
        "compiled": sorted(set(compiled) - set(modules)),
        "unparsable": bad,
    }


def _licence(md: Any) -> str:
    """Return a distribution's licence from its metadata: expression, classifiers, or text."""
    if md.get("License-Expression"):
        return str(md["License-Expression"])
    classifiers = [c for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    if classifiers:
        return ", ".join(c.rsplit(" :: ", 1)[-1] for c in classifiers)
    text = str(md.get("License") or "").strip().splitlines()
    return text[0][:80] if text else "unknown"


def _distribution(dist: metadata.Distribution) -> dict[str, Any]:
    """Return one distribution's entry: metadata, top modules, and its modules' names."""
    files: dict[str, list[Path]] = {}
    compiled: list[str] = []
    for f in dist.files or []:
        parts = f.parts
        if ".." in parts or any(p.endswith((".dist-info", ".egg-info")) for p in parts):
            continue
        name = _module_name(parts)
        if name is None:
            continue
        if f.suffix in (".py", ".pyi"):
            files.setdefault(name, []).append(Path(str(dist.locate_file(f))))
        elif f.suffix in (".so", ".pyd"):
            compiled.append(name)
    md = dist.metadata
    found = _read(files, compiled)
    tops = sorted({m.split(".")[0] for m in [*found["modules"], *found["compiled"]]})
    return {
        "name": md["Name"],
        "version": dist.version,
        "licence": _licence(md),
        "summary": str(md.get("Summary") or ""),
        "top_modules": tops,
        **found,
    }


def _stdlib() -> dict[str, Any]:
    """Return the standard library's entry, read from the interpreter's stdlib folder."""
    root = Path(sysconfig.get_paths()["stdlib"])
    files: dict[str, list[Path]] = {}
    compiled: list[str] = []
    for top in sorted(sys.stdlib_module_names):
        if (root / f"{top}.py").is_file():
            files[top] = [root / f"{top}.py"]
        elif (root / top / "__init__.py").is_file():
            for f in sorted((root / top).rglob("*.py")):
                name = _module_name(f.relative_to(root).parts)
                if name:
                    files.setdefault(name, []).append(f)
        else:
            compiled.append(top)  # built into the interpreter or a C extension
    return {
        "name": STDLIB,
        "version": ".".join(str(v) for v in sys.version_info[:3]),
        "licence": "PSF-2.0",
        "summary": "the Python standard library",
        "top_modules": sorted(sys.stdlib_module_names),
        **_read(files, compiled),
    }


# ------------------------------------------------------------------ data stores
def _error(exc: Exception) -> str:
    """Return an exception as one short line."""
    return f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:300]


def _open(store: Store, local: Iterable[str], env: Mapping[str, str]) -> tuple[Any, dict[str, Any]]:
    """Return a connection to a store and ``{}``, or None and why it was not asked or reached."""
    uri = env.get(store.uri_env, "")
    if not uri:
        return None, {"state": "skipped", "error": f"{store.uri_env} is not set"}
    host = urlsplit(uri).hostname or ""
    if not host:
        return None, {
            "state": "refused",
            "error": f"{store.uri_env} names no host (<scheme>://<host>)",
        }
    if host not in local:
        return None, {"state": "refused", "error": f"host {host!r} is not a local host"}
    auth = (
        (env.get(store.user_env, ""), env.get(store.password_env, "")) if store.user_env else None
    )
    try:
        module, _, attr = store.connect.partition(":")
        connect: Any = importlib.import_module(module)
        for part in attr.split("."):
            connect = getattr(connect, part)
        return connect(uri, auth=auth, **store.options), {}
    except Exception as exc:  # any driver error: the store is recorded, the command goes on
        return None, {"state": "unreachable", "error": _error(exc)}


def _ask(store: Store, local: Iterable[str], env: Mapping[str, str]) -> dict[str, Any]:
    """Return one store's query results, or why it was not asked or not reached."""
    conn, why = _open(store, local, env)
    if conn is None:
        return why
    results: dict[str, list[Any]] = {}
    errors: dict[str, str] = {}
    try:
        for query in store.queries:
            try:
                res = getattr(conn, store.run)(query)
                records = res[0] if isinstance(res, tuple) else res
                results[query] = [dict(r) if hasattr(r, "keys") else list(r) for r in records]
            except Exception as exc:  # one failing query does not hide the others
                errors[query] = _error(exc)
                if not results:
                    break  # the first query failed: the store is not reached
    finally:
        close = getattr(conn, "close", None)
        if callable(close):
            close()
    return {
        "state": "reachable" if results else "unreachable",
        "results": results,
        "errors": errors,
        "error": "" if results else next(iter(errors.values()), "no query configured"),
    }


def _key_values(path: Path, keys: Iterable[str]) -> dict[str, str]:
    """Return the values of ``keys`` in a ``KEY=value`` file (no other line is kept)."""
    want, found = set(keys), {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() in want:
            found[name.strip()] = value.strip().strip("\"'")
    return found


def store_env(cfg: Config, env: Mapping[str, str]) -> Mapping[str, str]:
    """Return the environment the stores are asked with (``env``, completed from a file).

    For each store whose URI ``env`` gives with no host, the store's URI, user and password come
    from ``[inventory] env_file``, looked up in the repository, then in its main checkout (a
    worktree has none).
    """
    rel = cfg.inventory.env_file
    missing = [s for s in cfg.inventory.stores if not urlsplit(env.get(s.uri_env, "")).hostname]
    if not rel or not missing:
        return env
    bases = [cfg.repo]
    common = cfg.repo / ".git"
    if common.is_file():  # a worktree: .git names its folder inside the main checkout's .git
        text = common.read_text(encoding="utf-8").partition("gitdir:")[2].strip()
        bases.append(Path(text).parent.parent.parent)
    path = next((b / rel for b in bases if (b / rel).is_file()), None)
    if path is None:
        return env
    keys = [k for s in missing for k in (s.uri_env, s.user_env, s.password_env) if k]
    return {**env, **_key_values(path, keys)}


def store_names(inv: Mapping[str, Any]) -> dict[str, set[str]]:
    """Return per store the ``name`` values of its query results (procedures, functions, ...)."""
    out: dict[str, set[str]] = {}
    for store, found in inv.get("stores", {}).items():
        rows = (r for rs in found.get("results", {}).values() for r in rs if isinstance(r, dict))
        out[store] = {str(r["name"]) for r in rows if r.get("name")}
    return out


# ------------------------------------------------------------------ build
def build(cfg: Config, env: Mapping[str, str]) -> tuple[Path, Path]:
    """Write the inventory and its summary; return their paths."""
    full, summary = paths(cfg)
    seen: dict[str, dict[str, Any]] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name and _norm(name) not in seen:
            seen[_norm(name)] = _distribution(dist)
    seen[STDLIB] = _stdlib()
    notes = cfg.inventory.notes_file
    inv = {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": seen[STDLIB]["version"],
        "distributions": dict(sorted(seen.items())),
        "stores": {
            s.name: _ask(s, cfg.inventory.local_hosts, store_env(cfg, env))
            for s in cfg.inventory.stores
        },
        "notes_file": str(notes or ""),
        "notes": notes.read_text(encoding="utf-8") if notes and notes.is_file() else "",
    }
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(json.dumps(inv, default=str), encoding="utf-8")
    summary.write_text(_summary(inv, full), encoding="utf-8")
    return full, summary


def _summary(inv: Mapping[str, Any], full: Path) -> str:
    """Return the summary text: the stores, then one block per package."""
    names = store_names(inv)
    lines = [
        "# Capability inventory",
        "",
        f"Built {inv['built']} with Python {inv['python']}. Every name: {full}.",
        "Cite a package entry as `<distribution>/<module>:<name>` (the standard library is "
        f"`{STDLIB}`), a data store entry as `<store>:<name>`.",
        "",
        "## Data stores",
    ]
    for store, found in inv["stores"].items():
        state = found["state"]
        detail = found.get("error") or f"{len(names[store])} names; queries: " + "; ".join(
            found.get("results", {})
        )
        lines.append(f"- {store}: {state}: {detail}")
    lines += [f"- notes (syntax the queries cannot list): {inv['notes_file'] or 'none'}", ""]
    lines.append(f"## Packages ({len(inv['distributions'])})")
    for d in inv["distributions"].values():
        tops = d["top_modules"][:_TOPS]
        more = f" (+{len(d['top_modules']) - _TOPS})" if len(d["top_modules"]) > _TOPS else ""
        lines += [
            f"### {d['name']} {d['version']} ({d['licence']})",
            d["summary"] or "no summary",
            f"modules: {', '.join(tops) or '-'}{more}",
        ]
    return "\n".join(lines) + "\n"


def ensure(cfg: Config, env: Mapping[str, str]) -> bool:
    """Build the inventory when it is missing or older than the files declaring the environment.

    A repository with none of ``[inventory] sources`` declares no environment: nothing is built.
    Return True when it was built.
    """
    sources = [p for p in (cfg.repo / s for s in cfg.inventory.sources) if p.is_file()]
    full, _ = paths(cfg)
    if not sources or (
        full.is_file() and full.stat().st_mtime >= max(p.stat().st_mtime for p in sources)
    ):
        return False
    build(cfg, env)
    return True


def load(cfg: Config) -> dict[str, Any] | None:
    """Return the inventory, or None when it is not built."""
    full, _ = paths(cfg)
    return json.loads(full.read_text(encoding="utf-8")) if full.is_file() else None


# ------------------------------------------------------------------ resolving names
def _sources(cfg: Config) -> Iterator[tuple[Path, str]]:
    """Yield each Python file of the repository's source roots with its import name."""
    for root in (cfg.repo / d for d in cfg.inventory.src_dirs):
        for f in sorted(root.rglob("*.py")) if root.is_dir() else []:
            name = _module_name(f.relative_to(root).parts)
            if name:
                yield f, name


def index(cfg: Config, inv: Mapping[str, Any]) -> Index:
    """Return every module of the inventory and of the repository's sources with its names."""
    out: Index = {}
    for d in inv["distributions"].values():
        for mod, names in d["modules"].items():
            known = out.get(mod)
            out[mod] = {**(known or {}), **names}
        for mod in d["compiled"]:
            out.setdefault(mod, None)
    for f, mod in _sources(cfg):
        tree = _parse(f)
        out[mod] = {**(out.get(mod) or {}), **(_api(tree.body) if tree else {})}
    return out


def resolves(idx: Index, dotted: str) -> bool:
    """Return True when ``dotted`` is a module, or a module and a name it defines or binds."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        mod = ".".join(parts[:i])
        if mod in idx:
            names, rest = idx[mod], parts[i:]
            if not rest or names is None:  # a compiled module's names cannot be listed
                return True
            return bool({rest[0], "__getattr__", "*"} & names.keys())
    return False


def _store_has(names: set[str], name: str) -> bool:
    """Return True when a store lists ``name`` or a namespace ``name`` holds one of its names."""
    return name in names or any(n.startswith(f"{name}.") for n in names)


def missing_citations(inv: Mapping[str, Any], text: str) -> list[str]:
    """Return the inventory citations in ``text`` that name nothing in the inventory."""
    dists = inv["distributions"]
    found: list[str] = []
    for m in _CITE.finditer(text):
        dist, module, name = m[1], m[2], m[3]
        if module.endswith((".py", ".pyi")):
            continue  # a file path with a function, not an inventory entry
        entry = dists.get(_norm(dist), {})
        names = entry.get("modules", {}).get(module)
        ok = module in entry.get("compiled", []) or (
            names is not None and bool({name.split(".")[0], "__getattr__", "*"} & set(names))
        )
        if not ok:
            found.append(m[0])
    stores = store_names(inv)
    for store, names in stores.items():
        for m in re.finditer(rf"(?<![\w/.:-]){re.escape(store)}:([A-Za-z_][\w.]*)", text):
            if not _store_has(names, m[1]):
                found.append(m[0])
    return found


def missing_names(cfg: Config, inv: Mapping[str, Any], idx: Index, text: str) -> list[str]:
    """Return the names a document cites that do not resolve.

    They are its inventory citations, its dotted names whose first part is a known module or a
    store namespace, and its ``SHOW ...`` commands (they must lead a query of a reachable store
    or appear in the notes file).
    """
    found = missing_citations(inv, text)
    stores = store_names(inv)
    spaces = {n.split(".")[0] for names in stores.values() for n in names}
    roots = {m.split(".")[0] for m in idx}
    for name in dict.fromkeys(_DOTTED.findall(text)):
        head = name.split(".")[0]
        in_store = any(_store_has(names, name) for names in stores.values())
        if head in roots | spaces and not (resolves(idx, name) or in_store):
            found.append(name)
    asked = [
        q.upper()
        for s in inv["stores"].values()
        if s.get("state") == "reachable"
        for q in s.get("results", {})
    ]
    for show in dict.fromkeys(_SHOW.findall(text)):
        words = show.split()
        cut = " ".join(words[: next((i for i, w in enumerate(words) if w in _SHOW_END), None)])
        if not any(q.startswith(cut) for q in asked) and cut not in inv.get("notes", ""):
            found.append(cut)
    return found


def _dotted(node: ast.expr) -> list[str] | None:
    """Return the parts of an attribute chain on a plain name (``a.b.c``), or None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.insert(0, node.attr)
        node = node.value
    return [node.id, *parts] if isinstance(node, ast.Name) else None


def used(cfg: Config) -> dict[str, str]:
    """Return every module and attribute the sources import or reach through an import.

    Maps the dotted name to its first ``file:line``.
    """
    out: dict[str, str] = {}
    for f, mod in _sources(cfg):
        tree = _parse(f)
        if tree is None:
            continue
        where = f"{f.relative_to(cfg.repo)}"
        package = mod if f.stem == "__init__" else mod.rpartition(".")[0]
        alias: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    out.setdefault(a.name, f"{where}:{node.lineno}")
                    alias[a.asname or a.name.split(".")[0]] = (
                        a.name if a.asname else a.name.split(".")[0]
                    )
            elif isinstance(node, ast.ImportFrom):
                up = (
                    package.split(".")[: len(package.split(".")) - node.level + 1]
                    if node.level
                    else []
                )
                base = ".".join([*up, *([node.module] if node.module else [])])
                for a in node.names:
                    full = base if a.name == "*" else f"{base}.{a.name}"
                    out.setdefault(full, f"{where}:{node.lineno}")
                    alias[a.asname or a.name] = full
        for node in ast.walk(tree):
            chain = _dotted(node) if isinstance(node, ast.Attribute) else None
            if chain and chain[0] in alias:
                out.setdefault(
                    ".".join([alias[chain[0]], *chain[1:]]), f"{where}:{getattr(node, 'lineno', 0)}"
                )
    return out


def entry_points(cfg: Config, base: Path | None = None, skip: Sequence[str] = ()) -> dict[str, str]:
    """Return the application's entry points: name -> its target or ``file:line``.

    They are the packaging entry points of ``pyproject.toml`` and every interface of every kind
    (``interfaces``). ``base`` reads another code tree (the old code) instead of the repository.
    """
    out = _scripts(base or cfg.repo)
    for found in interfaces(cfg, base, skip).values():
        for name, at in found.items():
            out.setdefault(name, at)
    return out


def _scripts(base: Path) -> dict[str, str]:
    """Return the packaging entry points of ``base``'s ``pyproject.toml``: name -> target."""
    out: dict[str, str] = {}
    py = base / "pyproject.toml"
    project = (
        tomllib.loads(py.read_text(encoding="utf-8")).get("project", {}) if py.is_file() else {}
    )
    for group in (
        project.get("scripts", {}),
        project.get("gui-scripts", {}),
        *project.get("entry-points", {}).values(),
    ):
        out.update({str(k): str(v).split("[")[0].strip() for k, v in group.items()})
    return out


def interfaces(
    cfg: Config, base: Path | None = None, skip: Sequence[str] = ()
) -> dict[str, dict[str, str]]:
    """Return kind -> name -> ``file:line`` of every interface the code registers.

    The kinds and their registrations are ``[inventory.interfaces]``; the name is a literal first
    argument or a ``name_keywords`` argument, else (a decorator) the function's name. The
    repository is read in its source roots; ``base`` (the old code) whole, minus the folders and
    files whose name matches a ``skip`` pattern.
    """
    root = base or cfg.repo
    files = [f for f, _ in _sources(cfg)] if base is None else code_files(base, skip)
    out: dict[str, dict[str, str]] = {kind: {} for kind in cfg.inventory.interfaces}
    for f in files:
        tree = _parse(f)
        for node in ast.walk(tree) if tree else ():
            for kind, how in cfg.inventory.interfaces.items():
                name = _command(node, how, cfg.inventory.name_keywords)
                if name:
                    out[kind].setdefault(
                        name, f"{f.relative_to(root)}:{getattr(node, 'lineno', 0)}"
                    )
    return out


def code_files(base: Path, skip: Sequence[str]) -> list[Path]:
    """Return every Python file under ``base`` whose folders and name match no ``skip`` pattern."""
    out: list[Path] = []
    for folder, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not any(fnmatch(d, s) for s in skip))
        out += [
            Path(folder) / f
            for f in sorted(files)
            if f.endswith(".py") and not any(fnmatch(f, s) for s in skip)
        ]
    return out


def _named(call: ast.Call, keywords: Sequence[str]) -> str | None:
    """Return the name a call gives: its first argument or a ``keywords`` one, as a literal."""
    given = [call.args[0]] if call.args else []
    given += [k.value for k in call.keywords if k.arg in keywords]
    return next(
        (str(a.value) for a in given if isinstance(a, ast.Constant) and isinstance(a.value, str)),
        None,
    )


def _command(node: ast.AST, how: Interface, keywords: Sequence[str]) -> str | None:
    """Return the name of the interface a node registers the way ``how`` says, or None."""

    def called(expr: ast.expr) -> str:
        return expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")

    if isinstance(node, ast.Call):
        return _named(node, keywords) if called(node.func) in how.calls else None
    if not isinstance(node, _Def):
        return None
    for dec in node.decorator_list:
        if called(dec.func if isinstance(dec, ast.Call) else dec) in how.decorators:
            given = _named(dec, keywords) if isinstance(dec, ast.Call) else None
            return given or node.name.replace("_", "-")
    return None


# ------------------------------------------------------------------ query plans
Operator = tuple[str, str]  # a plan operator: its type, its details


def _flatten(plan: Any, out: list[Operator]) -> list[Operator]:
    """Return the operators of a plan tree (a dict: operatorType, args, children), in order."""
    if isinstance(plan, Mapping):
        args = plan.get("args") or {}
        out.append(
            (str(plan.get("operatorType", "")), str(args.get("Details", args.get("details", ""))))
        )
        for child in plan.get("children") or ():
            _flatten(child, out)
    return out


def live_indexes(cfg: Config, env: Mapping[str, str]) -> set[tuple[str, str]] | None:
    """Return the (label, property) pairs the live store has an index on (None: not read).

    Read with the ``index_query`` of the store that has an ``explain`` prefix; a store with no
    such query, not reachable or refusing it gives None (the indexes are unknown).
    """
    store = next((s for s in cfg.inventory.stores if s.explain and s.index_query), None)
    if store is None:
        return None
    asked = _ask(
        dataclasses.replace(store, queries=(store.index_query,)),
        cfg.inventory.local_hosts,
        store_env(cfg, env),
    )
    rows = asked.get("results", {}).get(store.index_query)
    if asked.get("state") != "reachable" or rows is None:
        return None
    found: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        found.update(
            (str(o), str(p))
            for o in row.get("labelsOrTypes") or []
            for p in row.get("properties") or []
        )
    return found


def _notices(summary: Any, store: Store) -> list[tuple[str, str]]:
    """Return the (code, text) of each notification the store put on a plan."""
    out: list[tuple[str, str]] = []
    for note in getattr(summary, store.notifications, None) or ():
        get = note.get if isinstance(note, Mapping) else partial(getattr, note)
        out.append(
            (str(get(store.notice_code, "")), " ".join(str(get(store.notice_text, "")).split()))
        )
    return out


def explain(
    cfg: Config,
    env: Mapping[str, str],
    texts: Sequence[str],
    notices: dict[str, list[tuple[str, str]]] | None = None,
) -> tuple[dict[str, list[Operator] | str], str]:
    """Return the plan of each query text of the store that has an ``explain`` prefix.

    Per text: its operators, or the store's error line (the text does not parse). The second
    value is why no plan was asked ("": the store answered; else a note: no store, not reachable).
    ``notices``, when given, is filled with the (code, text) notifications of each text. The
    store's ``quiet_loggers`` are silenced to errors while the plans are asked.
    """
    store = next((s for s in cfg.inventory.stores if s.explain), None)
    if store is None:
        return {}, "no data store has an explain prefix: the query plans were not checked"
    conn, why = _open(store, cfg.inventory.local_hosts, store_env(cfg, env))
    if conn is None:
        return (
            {},
            f"store {store.name} {why['state']} ({why['error']}): the query plans were not checked",
        )
    plans: dict[str, list[Operator] | str] = {}
    loggers = [logging.getLogger(n) for n in store.quiet_loggers]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.ERROR)
    try:
        for text in texts:
            try:
                res = getattr(conn, store.run)(store.explain + text)
                summary = res[1] if isinstance(res, tuple) and len(res) > 1 else res
                plans[text] = _flatten(getattr(summary, store.plan, None), [])
                if notices is not None:
                    notices[text] = _notices(summary, store)
            except Exception as exc:  # the store refused this one text
                plans[text] = _error(exc)
    finally:
        for lg, level in zip(loggers, levels, strict=True):
            lg.setLevel(level)
        close = getattr(conn, "close", None)
        if callable(close):
            close()
    return plans, ""
