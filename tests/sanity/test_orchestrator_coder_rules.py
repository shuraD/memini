"""The coder's ticket prompt names the libraries it may never import (owner 2026-11-26)."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config, engine

CFG = config.load_config(Path(__file__).resolve().parents[2], env={})


def test_coder_prompt_lists_the_imports_that_are_never_allowed() -> None:
    """Rule: every import_never module is named in the coder's $rules, on its own line."""
    text = engine.render(CFG, "coder", rules=engine.rules_text(CFG))
    line = next(x for x in text.splitlines() if x.startswith("- imports never allowed"))
    assert CFG.import_never and all(m in line for m in CFG.import_never)
