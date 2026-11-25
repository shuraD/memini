"""EXPLAIN against the live store (owner 2026-11-25): ``inventory.explain`` asks the store at
NEO4J_URI for the plan of a trivial query. Skipped when NEO4J_URI is unset or the store is
unreachable. The address is never written here.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from tools.orchestrator import config, inventory

pytestmark = pytest.mark.skipif(not os.environ.get("NEO4J_URI"), reason="NEO4J_URI is not set")

REPO = Path(__file__).resolve().parents[2]


def test_explain_returns_the_operators_of_a_trivial_query_from_the_live_store() -> None:
    """Rule: explain gives the plan operators of a query the store parses, and an error line
    for text it does not."""
    cfg = config.load_config(REPO)
    good, bad = "MATCH (n) RETURN n LIMIT 1", "MATCH (n RETURN"
    plans, why = inventory.explain(cfg, os.environ, [good, bad])
    if why:
        pytest.skip(why)
    ops = plans[good]
    if isinstance(ops, str) and "Unauthorized" in ops:
        pytest.skip("the store refuses the credentials in the environment")
    assert isinstance(ops, list) and ops
    assert any(kind.split("@")[0] == "ProduceResults" for kind, _ in ops)
    assert isinstance(plans[bad], str)
