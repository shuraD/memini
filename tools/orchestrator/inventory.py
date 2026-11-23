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
import importlib
import json
import re
import sys
import sysconfig
import tomllib
import warnings
from collections.abc import Iterable, Iterator, Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from tools.orchestrator.config import Config, Store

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


def _ask(store: Store, local: Iterable[str], env: Mapping[str, str]) -> dict[str, Any]:
    """Return one store's query results, or why it was not asked or not reached."""
    uri = env.get(store.uri_env, "")
    if not uri:
        return {"state": "skipped", "error": f"{store.uri_env} is not set"}
    host = urlsplit(uri).hostname or ""
    if host not in local:
        return {"state": "refused", "error": f"host {host!r} is not a local host"}
    auth = (
        (env.get(store.user_env, ""), env.get(store.password_env, "")) if store.user_env else None
    )
    results: dict[str, list[Any]] = {}
    errors: dict[str, str] = {}
    try:
        module, _, attr = store.connect.partition(":")
        connect: Any = importlib.import_module(module)
        for part in attr.split("."):
            connect = getattr(connect, part)
        conn = connect(uri, auth=auth, **store.options)
    except Exception as exc:  # any driver error: the store is recorded, the command goes on
        return {"state": "unreachable", "error": _error(exc)}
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
        "stores": {s.name: _ask(s, cfg.inventory.local_hosts, env) for s in cfg.inventory.stores},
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
def _sources(cfg: Config, base: Path | None = None) -> Iterator[tuple[Path, str]]:
    """Yield each Python file of the source roots of the repository (or ``base``) with its name."""
    for root in ((base or cfg.repo) / d for d in cfg.inventory.src_dirs):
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


def entry_points(cfg: Config, base: Path | None = None) -> dict[str, str]:
    """Return the application's entry points: name -> its target or ``file:line``.

    They are the packaging entry points of ``pyproject.toml`` and every sub-command the sources
    register (a call of ``[inventory] command_calls`` with a literal name, or a function
    decorated by ``command_decorators``: the literal name, else the function's name). ``base``
    reads another code tree with the same layout (the old code) instead of the repository.
    """
    base = base or cfg.repo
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
    for f, _ in _sources(cfg, base):
        tree = _parse(f)
        for node in ast.walk(tree) if tree else ():
            name = _command(node, cfg.inventory.command_calls, cfg.inventory.command_decorators)
            if name:
                out.setdefault(name, f"{f.relative_to(base)}:{getattr(node, 'lineno', 0)}")
    return out


def _literal(args: list[ast.expr]) -> str | None:
    """Return the first argument when it is a string literal, else None."""
    first = args[0] if args else None
    ok = isinstance(first, ast.Constant) and isinstance(first.value, str)
    return str(first.value) if ok and isinstance(first, ast.Constant) else None


def _command(node: ast.AST, calls: tuple[str, ...], decorators: tuple[str, ...]) -> str | None:
    """Return the sub-command a node registers, or None."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return _literal(node.args) if node.func.attr in calls else None
    if not isinstance(node, _Def):
        return None
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        attr = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
        if attr in decorators:
            given = _literal(dec.args) if isinstance(dec, ast.Call) else None
            return given or node.name.replace("_", "-")
    return None
