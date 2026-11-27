"""B-orchestrator-049: a spec may name only what the approved skeleton or main has.

baseline-01-04 (memory._embed_whole), -17-03 (QueryEngine) and -25-08 (a community module no
ticket builds) asked for names no ticket builds; the coder could only dispute them.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from tools.orchestrator import config, enqueue, skeleton, split

ROOT = Path(__file__).resolve().parents[2]
CFG = config.load_config(ROOT, env={})
PKG = Path(next(iter(CFG.module_roots)).rstrip("/")).parent  # src/<package>
ROW = SimpleNamespace(name="Chain.generate", file=f"{PKG}/infra/llm/client.py")


@pytest.fixture(autouse=True)
def _plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        split, "_approved_splits", lambda _c: [(Path("sk"), [SimpleNamespace(ticket="T-1")])]
    )
    monkeypatch.setattr(skeleton, "read", lambda _p: ([ROW], []))
    on_main = {"setting", f"{PKG}/infra/runtime.py"}
    monkeypatch.setattr(enqueue, "_on_main", lambda _c, name, *, path: name in on_main)


def test_skeleton_and_main_names_pass() -> None:
    mod = PKG.name
    text = (
        "class Chain:\n  def generate(self)\ndef setting(name)\n"
        f"from {mod}.infra.llm.client import x\n{mod}.infra.runtime.setting"
    )
    assert split.off_skeleton(CFG, "T-1", text) == []


def test_invented_names_and_modules_are_refused() -> None:
    mod = PKG.name
    found = split.off_skeleton(
        CFG, "T-1", f"class QueryEngine:\nfrom {mod}.infra.graph.community import f"
    )
    assert any("QueryEngine" in p for p in found)
    assert any(f"{mod}.infra.graph.community" in p for p in found)
    assert split.off_skeleton(CFG, "T-2", "class QueryEngine:") == []  # no split line: no check
