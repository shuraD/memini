"""Wrap the long lines a formatter leaves: comment-only lines and one-line docstrings.

Owner 2026-11-28: "againt the lint it hsoudl be auytoanticly repaired , and ot be blocked". The
formatter shortens code but never a comment or a docstring, so a hidden test with one long comment
was refused twice (B-orchestrator-054). Run as an ``autofix`` command after the formatter::

    python -m tools.orchestrator.wrap FILE...

The line limit is ``[tool.ruff] line-length`` of ``pyproject.toml`` in the working directory.
"""

from __future__ import annotations

import re
import sys
import textwrap
import tomllib
from pathlib import Path

_COMMENT = re.compile(r"^(\s*)# (.*)$")
_DOCSTRING = re.compile(r'^(\s*)(r?)"""(.*)"""\s*$')


def limit(root: Path = Path()) -> int:
    """Return the configured line length (100 when none is configured)."""
    path = root / "pyproject.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return int(data.get("tool", {}).get("ruff", {}).get("line-length", 100))


def wrap_text(text: str, width: int) -> str:
    """Return ``text`` with each too-long comment line and one-line docstring wrapped."""
    out: list[str] = []
    for line in text.splitlines():
        if len(line) <= width:
            out.append(line)
        elif m := _COMMENT.match(line):
            pad = f"{m[1]}# "
            out += textwrap.wrap(m[2], width - len(pad), initial_indent=pad, subsequent_indent=pad)
        elif m := _DOCSTRING.match(line):
            pad = m[1]
            body = textwrap.wrap(m[3], width - len(pad) - len(m[2]) - 3) or [""]
            out += [f'{pad}{m[2]}"""{body[0]}', *(f"{pad}{b}" for b in body[1:]), f'{pad}"""']
        else:
            out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def main(argv: list[str]) -> int:
    """Wrap the given files in place; return 0."""
    width = limit()
    for name in argv:
        path = Path(name)
        if path.suffix == ".py" and path.is_file():
            old = path.read_text(encoding="utf-8")
            new = wrap_text(old, width)
            if new != old:
                path.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
