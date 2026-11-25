"""Schema design: store coverage through the configured gateway, and the plan gate that fails
the step when a required store cannot be reached. Pure: temporary documents, no network
(the store URI names no host, so the plan call is refused at once).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from tests.sanity.test_orchestrator_schema_design import Q1, Q2, Q3, doc_text
from tools.orchestrator import config, schemadesign, skeleton, skeletonsteps

REPO = Path(__file__).resolve().parents[2]
HEAD = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)


def _row(i: str, fn: str, top: str, used: str, reads: str = "-") -> str:
    return f"| {i} | src/app/m.py | {fn} | def {fn}(): | A1 | {top} | {used} | {reads} | - | n |\n"


# F1 offline top caller; F2 top caller opening the store; F3 gateway; F4 shared row reading it
ROWS = (
    _row("F1", "run", "app.m:run", "-")
    + _row("F2", "show", "app.m:show", "-")
    + _row("F3", "open_store", "app.m:show", "F2")
    + _row("F4", "cg", "app.m:run", "F1, F2", reads="Entity.name")
)
NAMES_F2 = (Q1 + Q3 + Q2).replace("| F1 |", "| F2 |")
NAMES_F1 = Q1 + Q3 + Q2


def _cover(tmp_path: Path, gateway: str, queries: str) -> list[str]:
    skel, doc = tmp_path / "SKELETON.md", tmp_path / "SCHEMA.md"
    skel.write_text(HEAD + ROWS)
    doc.write_text(doc_text(q=queries))
    rows, bad = skeleton.read(skel)
    assert bad == []
    return schemadesign.problems(doc, rows, None, gateway=gateway)


def _flagged(found: list[str], row: str) -> bool:
    return any(f"top caller {row} " in f and "no query names it" in f for f in found)


def test_an_offline_top_caller_is_not_flagged_when_a_gateway_is_set(tmp_path: Path) -> None:
    """Rule: with a store gateway set, a top caller whose chain lacks the gateway row is not
    reaching the store, though a shared row it calls reads it for another caller."""
    assert not _flagged(_cover(tmp_path, "open_store", NAMES_F2), "F1")


def test_a_gateway_caller_with_no_query_is_flagged(tmp_path: Path) -> None:
    """Rule: a top caller whose chain holds the gateway and a reading row needs a query."""
    assert _flagged(_cover(tmp_path, "open_store", NAMES_F1), "F2")


def test_an_empty_gateway_keeps_the_old_rule(tmp_path: Path) -> None:
    """Rule: with no gateway configured any chain row that reads counts (offline caller flagged)."""
    assert _flagged(_cover(tmp_path, "", NAMES_F2), "F1")


# ------------------------------------------------------------------- plan gate
MSG = "the store could not be reached to plan the queries"


def _design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, uri: str | None, require: bool
) -> list[str]:
    base = config.load_config(REPO)
    stores = tuple(
        dataclasses.replace(s, require_plan=require) if s.explain else s
        for s in base.inventory.stores
    )
    cfg = dataclasses.replace(base, inventory=dataclasses.replace(base.inventory, stores=stores))
    store = next(s for s in stores if s.explain)
    if uri is None:
        monkeypatch.delenv(store.uri_env, raising=False)
    else:
        monkeypatch.setenv(store.uri_env, uri)
    skel, doc = tmp_path / "SKELETON.md", tmp_path / "SCHEMA.md"
    skel.write_text(HEAD + ROWS)
    doc.write_text(doc_text(q=NAMES_F2))
    rows, bad = skeleton.read(skel)
    assert bad == []
    return skeletonsteps._design(cfg, "scope", doc, rows, set())


def test_a_refused_store_fails_the_step_when_the_plan_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: require_plan + the store URI set + plan call refused -> the step has the problem."""
    found = _design(tmp_path, monkeypatch, uri="bolt://", require=True)
    assert any(f.startswith(MSG) for f in found)


def test_an_unset_store_uri_is_a_note_not_a_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: with the store's URI variable unset the step is not failed for the plan."""
    assert not any(MSG in f for f in _design(tmp_path, monkeypatch, uri=None, require=True))


def test_require_plan_false_never_fails_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: require_plan false -> a refused store is never a problem of the step."""
    assert not any(MSG in f for f in _design(tmp_path, monkeypatch, uri="bolt://", require=False))
