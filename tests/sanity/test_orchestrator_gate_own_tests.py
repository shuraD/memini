"""A ticket's QA acceptance gate runs only the tests created for it; pinned ones run at the end.

Owner 2026-11-27: "as i told ru only the relevat that was created for it , the full shoudl run at
teh end". B-orchestrator-043: 20 tickets were rejected on 28 skeleton stub tests that another
slice's merge had turned red, because the gate also ran the existing tests the ticket pins. The
fake engines of tests/gates; nothing under test is mocked.
"""

# ruff: noqa: F811
from __future__ import annotations

from typing import Any

import pytest
from tests.gates.test_orchestrator import (  # noqa: F401  (env is a fixture)
    AUDIT_PASS,
    GOOD,
    IMPL,
    _cfg,
    _coder,
    _git,
    _plan,
    _task,
    env,
)
from tests.gates.test_orchestrator_pinned import OLD, _pin
from tools.orchestrator import pipeline

RED = "def test_red_on_main():\n    assert 1 == 2\n"


@pytest.mark.parametrize(("runs_pinned", "status"), [(False, "merged"), (True, "rejected")])
def test_a_pinned_test_red_on_main_fails_the_gate_only_when_configured(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, runs_pinned: bool, status: str
) -> None:
    _plan(env, monkeypatch, coder=_coder({IMPL: GOOD}), audit=[{"stdout": AUDIT_PASS}])
    cfg = _cfg(env, gate_runs_pinned_tests=runs_pinned)
    _pin(env, cfg)
    (env["repo"] / OLD).write_text(RED)
    _git(env["repo"], "commit", "-qam", "main turns the pinned test red")
    out = pipeline.run_task(cfg, _task(env))
    assert out.status == status, out.reason
