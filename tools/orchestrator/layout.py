"""The layout rules of a skeleton's planned files (``[layout]``; no model call).

The size budget table ``| File | Why it exists | Rows | Lines on main | Estimated lines |`` gives
each planned file its estimated lines, which may not pass ``file_limit``. No file or package is
named after ``forbidden_names``. Every file sits in one of the project's ``layers`` (a folder of
that name), and no row is used by a row of a lower layer: a layer imports only itself and the
layers below it. The rules the architect is told come from ``rules_layout.txt`` with these
values.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

from tools.orchestrator import skeleton
from tools.orchestrator.config import Config

SIZE = ("File", "Why it exists", "Rows", "Lines on main", "Estimated lines")
PROMPT = "rules_layout"


def values(cfg: Config) -> dict[str, str]:
    """Return the template values of the layout rules prompt."""
    lay = cfg.layout
    return {
        "file_target": str(lay.file_target),
        "file_limit": str(lay.file_limit),
        "function_target": str(lay.function_target),
        "function_limit": str(lay.function_limit),
        "forbidden_names": ", ".join(lay.forbidden_names) or "none",
        "layers": ", ".join(lay.layers) or "none configured",
        "entry_modules": ", ".join(lay.entry_modules) or "none",
    }


def layer(cfg: Config, file: str) -> int | None:
    """Return the index of the layer a file sits in (None: in none)."""
    parts = PurePosixPath(file).parts[:-1]
    found = [cfg.layout.layers.index(p) for p in parts if p in cfg.layout.layers]
    return found[0] if found else None


def entry(cfg: Config, file: str, files: Sequence[str]) -> bool:
    """Return True when ``file`` is an entry module at a package top.

    A package top is the folder that holds the layer folders of ``files``.
    """
    tops = set()
    for other in files:
        parts = PurePosixPath(other).parts[:-1]
        at = next((i for i, p in enumerate(parts) if p in cfg.layout.layers), None)
        if at is not None:
            tops.add(PurePosixPath(*parts[:at]))
    path = PurePosixPath(file)
    return any(
        path.parent == top and fnmatch(path.name, glob)
        for top in tops
        for glob in cfg.layout.entry_modules
    )


def problems(cfg: Config, doc: Path, rows: Sequence[skeleton.Row]) -> list[str]:
    """Return where the skeleton's planned files break the layout rules (none: they pass)."""
    lay = cfg.layout
    found: list[str] = []
    files = list(dict.fromkeys(r.file for r in rows))
    sizes = {c[0]: c for c in skeleton.table(doc, SIZE)}
    for file in dict.fromkeys(r.file for r in rows):
        path = PurePosixPath(file)
        named = [p for p in (*path.parts[:-1], path.stem) if p in lay.forbidden_names]
        found += [f"{file}: {n!r} is a forbidden generic name" for n in named]
        if lay.layers and layer(cfg, file) is None and not entry(cfg, file, files):
            found.append(f"{file}: in no layer ({', '.join(lay.layers)})")
        size = sizes.get(file)
        estimate = size[SIZE.index("Estimated lines")] if size and len(size) >= len(SIZE) else ""
        if size is None:
            found.append(f"{file}: no row in the size budget table ({' | '.join(SIZE)})")
        elif not re.fullmatch(r"\d+", estimate.strip()):
            found.append(f"{file}: estimated lines {estimate!r} is not a number")
        elif lay.file_limit and int(estimate) > lay.file_limit:
            found.append(f"{file}: estimated {estimate} lines, above the limit of {lay.file_limit}")
    by_id = {r.id: r for r in rows if r.id}
    for r in rows:
        mine = layer(cfg, r.file)
        for used in r.used_by:
            caller = by_id.get(used)
            theirs = layer(cfg, caller.file) if caller else None
            if mine is not None and theirs is not None and theirs < mine:
                found.append(
                    f"line {r.line} {r.label}: used by {used} of the lower layer "
                    f"{lay.layers[theirs]}, against the import direction"
                )
    return found
