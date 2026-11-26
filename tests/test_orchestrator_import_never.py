"""The AST allow-list: import_never modules stay refused, the newly allowed ones pass.

Rules guarded: argparse, asyncio (incl. create_subprocess_exec) and xml.etree import cleanly;
pickle, ctypes, importlib and subprocess are refused; import_never beats import_allow;
ElementInclude is refused.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from tools.orchestrator import astcheck
from tools.orchestrator.config import load_config

ROOT = Path(__file__).resolve().parents[1]
PATH = "src/memini/x.py"


def _rules() -> astcheck.Rules:
    return astcheck.rules(load_config(ROOT), ROOT)


@pytest.mark.parametrize(
    "source",
    [
        "import argparse\n",
        "import asyncio\n",
        "import asyncio\nasync def f():\n    await asyncio.create_subprocess_exec('ls')\n",
        "import xml.etree.ElementTree as ET\n",
        "from xml.etree import ElementTree\n",
    ],
)
def test_newly_allowed_imports_pass(source: str) -> None:
    """argparse, asyncio (with create_subprocess_exec) and xml.etree are allowed."""
    assert astcheck.problems(PATH, source, _rules()) == []


@pytest.mark.parametrize(
    "source",
    [
        "import pickle\n",
        "from ctypes import CDLL\n",
        "import importlib.util\n",
        "import subprocess\n",
    ],
)
def test_import_never_refused(source: str) -> None:
    """Modules on import_never are refused."""
    assert astcheck.problems(PATH, source, _rules()) != []


def test_import_never_beats_import_allow() -> None:
    """A blocked module stays refused even when import_allow lists it."""
    base = _rules()
    rules = dataclasses.replace(base, import_allow=(*base.import_allow, "pickle"))
    assert astcheck.problems(PATH, "import pickle\n", rules) != []


def test_element_include_refused() -> None:
    """xml.etree.ElementInclude (XInclude file reads) is refused."""
    assert astcheck.problems(PATH, "from xml.etree import ElementInclude\n", _rules()) != []
