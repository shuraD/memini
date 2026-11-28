"""Lint repairs itself (B-orchestrator-054): long comments and docstrings are wrapped, and the
agents are told the no-hard-coding gate's own rule."""

from __future__ import annotations

from pathlib import Path

from tools.orchestrator import config, engine, wrap

ROOT = Path(__file__).resolve().parents[2]


def test_a_long_comment_and_a_one_line_docstring_are_wrapped_within_the_limit() -> None:
    long_doc = '    """' + "word " * 30 + '"""'
    long_comment = "    # " + "word " * 30
    out = wrap.wrap_text(f"def f():\n{long_doc}\n{long_comment}\n    return 1\n", 60)
    assert all(len(line) <= 60 for line in out.splitlines())
    assert out.splitlines()[1].startswith('    """word')
    assert out.rstrip().endswith("return 1")
    assert out.count('"""') == 2


def test_the_agents_are_told_what_the_no_hardcoding_gate_refuses() -> None:
    cfg = config.load_config(ROOT, overrides={"state_dir": "/nonexistent-state"}, env={})
    rules = engine.rules_text(cfg)
    assert "no-hard-coding gate" in rules and "dict key" in rules
