"""The schema design document (owner 2026-11-25): a query table with Id, Name, Top caller; the
nodes, relationships and properties are only what the queries name.
Pure: documents in a temporary folder, no git, no engine.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tools.orchestrator import schemadesign, skeleton

FLOWS = (
    "| Flow | Step | Functionality | Does | Reads | Writes |\n"
    "|---|---|---|---|---|---|\n"
    "| ingest | S1 | A1 | stores: facts -> ids | - | Entity |\n"
    "| other | S2 | A2 | shows: ids -> text | - | - |\n"
)
SKELETON = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
    "| F1 | src/app/cli.py | run | def run(): | A1 | app.cli:run | - | - | Entity.name "
    "| step S1 |\n"
    "| F2 | src/app/cli.py | show | def show(): | A2 | app.cli:show | - | - | - | step S2 |\n"
)
QHEAD = (
    "| Id | Name | Query | Read or Write | What flow | Top caller | Description "
    "| Complexity for space | Complexity for speed |\n|---|---|---|---|---|---|---|---|---|\n"
)
Q1 = "| Q1 | store | CREATE (e:Entity {name: $n}) | add | ingest | F1 | stores | O(1) | O(1) |\n"
Q2 = "| Q2 | find | MATCH (e:Entity) RETURN e.name | read | ingest | F1 | finds | O(n) | O(n) |\n"
TABLES = (
    "\n| Node | Description | Queries |\n|---|---|---|\n| Entity | a thing | Q1, Q2 |\n"
    "\n| Relationship | From -> To | Description | Queries |\n|---|---|---|---|\n"
    "| LINKS | Entity -> Entity | a link | Q3 |\n"
)
Q3 = (
    "| Q3 | link | MATCH (a:Entity) CREATE (a)-[:LINKS]->(a) | add | ingest | F1 | l "
    "| O(1) | O(1) |\n"
)
PHEAD = (
    "\n| Owner | Property | Written by | Read by | Index | Verdict |\n|---|---|---|---|---|---|\n"
)
PROP = "| Entity | name | Q1 | Q2 | no: tiny | KEEP |\n"


def doc_text(*, q: str = Q1 + Q3 + Q2, prop: str = PROP, tables: str = TABLES) -> str:
    """Return a valid schema design document, with parts replaceable."""
    return QHEAD + q + tables + PHEAD + prop


def _problems(tmp_path: Path, text: str, *, flows: bool = True) -> list[str]:
    flow, skel, doc = tmp_path / "FLOW.md", tmp_path / "SKELETON.md", tmp_path / "SCHEMA.md"
    flow.write_text(FLOWS)
    skel.write_text(SKELETON)
    doc.write_text(text)
    rows, bad = skeleton.read(skel)
    assert bad == []
    return schemadesign.problems(doc, rows, flow if flows else None)


def _has(found: list[str], *parts: str) -> bool:
    return any(all(p in f for p in parts) for f in found)


def test_a_complete_document_passes(tmp_path: Path) -> None:
    """Rule: a document with every cell filled and consistent tables has no problem."""
    assert _problems(tmp_path, doc_text()) == []


@pytest.mark.parametrize("column", range(9))
def test_an_empty_query_cell_is_refused(tmp_path: Path, column: int) -> None:
    """Rule: every cell of a query row is filled (Id, Name, Query, ... Complexity for speed)."""
    cells = Q1.strip().strip("|").split("|")
    cells[column] = " "
    row = "|" + "|".join(cells) + "|\n"
    found = _problems(tmp_path, doc_text(q=row + Q3 + Q2))
    assert any(f"{schemadesign.QUERY[column]} is empty" in f for f in found) or (
        column == 0 and _has(found, "not a query id")
    )


def test_a_read_or_write_outside_the_four_kinds_is_refused(tmp_path: Path) -> None:
    """Rule: Read or Write is read, add, update or delete."""
    assert _problems(tmp_path, doc_text()) == []
    bad = Q1.replace("| add |", "| upsert |")
    assert _has(_problems(tmp_path, doc_text(q=bad + Q3 + Q2)), "Read or Write", "upsert")


def test_a_duplicate_query_id_is_refused(tmp_path: Path) -> None:
    """Rule: a query id is used once."""
    dup = Q3.replace("| Q3 |", "| Q1 |")
    assert _has(_problems(tmp_path, doc_text(q=Q1 + dup + Q2)), "Q1 is used twice")


def test_a_top_caller_that_is_no_skeleton_row_is_refused(tmp_path: Path) -> None:
    """Rule: Top caller names skeleton row ids."""
    bad = Q1.replace("| F1 |", "| F9 |")
    assert _has(_problems(tmp_path, doc_text(q=bad + Q3 + Q2)), "'F9' is no skeleton row")


def test_a_flow_that_is_not_a_flow_of_its_row_is_refused(tmp_path: Path) -> None:
    """Rule: What flow is a flow of the Top caller row (F1 implements ingest, not other)."""
    bad = Q2.replace("| ingest |", "| other |")
    assert _has(_problems(tmp_path, doc_text(q=Q1 + Q3 + bad)), "other is not a flow of row F1")


def test_a_flow_missing_from_the_flow_merge_document_is_refused(tmp_path: Path) -> None:
    """Rule: What flow is a flow of the flow-merge document; with no flow document it is skipped."""
    bad = Q2.replace("| ingest |", "| nowhere |")
    text = doc_text(q=Q1 + Q3 + bad)
    assert _has(_problems(tmp_path, text), "nowhere", "flow-merge")
    assert _problems(tmp_path, text, flows=False) == []


def test_a_store_touching_top_caller_with_no_query_is_refused(tmp_path: Path) -> None:
    """Rule: a top caller whose flow writes the store is named by some query's Top caller."""
    only_f2 = (Q1 + Q3 + Q2).replace("| F1 |", "| F2 |")
    found = _problems(tmp_path, doc_text(q=only_f2), flows=False)
    assert _has(found, "top caller F1", "no query names it")
    assert not _has(_problems(tmp_path, doc_text()), "no query names it")


@pytest.mark.parametrize(
    ("written", "read", "verdict"),
    [("Q1", "Q2", "KEEP"), ("Q1", "-", "PROPOSE REMOVE"), ("-", "Q2", "ADD WRITE")],
)
def test_the_property_verdict_follows_its_writers_and_readers(
    tmp_path: Path, written: str, read: str, verdict: str
) -> None:
    """Rule: no reader PROPOSE REMOVE; a reader but no writer ADD WRITE; else KEEP."""
    row = f"| Entity | name | {written} | {read} | no: tiny | {verdict} |\n"
    assert not _has(_problems(tmp_path, doc_text(prop=row)), "verdict")
    wrong = next(v for v in schemadesign.VERDICTS if v != verdict)
    row = row.replace(verdict, wrong)
    assert _has(_problems(tmp_path, doc_text(prop=row)), "verdict", f"must be {verdict}")


@pytest.mark.parametrize("index", ["yes: btree: lookups", "no: tiny", "NO: tiny"])
def test_a_well_formed_index_cell_passes(tmp_path: Path, index: str) -> None:
    """Rule: Index is 'yes: <kind>: <why>' or 'no: <why>'."""
    row = PROP.replace("no: tiny", index)
    assert _problems(tmp_path, doc_text(prop=row)) == []


@pytest.mark.parametrize("index", ["maybe", "yes", "yes: btree", "no", "no: -", "yes: -: why", ""])
def test_a_malformed_index_cell_is_refused(tmp_path: Path, index: str) -> None:
    """Rule: any other Index text (or a missing kind or why) is refused."""
    row = PROP.replace("no: tiny", index)
    assert _has(_problems(tmp_path, doc_text(prop=row)), "Index")


def test_a_node_named_by_a_query_but_missing_from_the_tables_is_refused(tmp_path: Path) -> None:
    """Rule: every node a query names is a row of the Node table."""
    bad = Q2.replace("(e:Entity)", "(e:Ghost)")
    assert _has(
        _problems(tmp_path, doc_text(q=Q1 + Q3 + bad)), "node Ghost is not in the Node table"
    )


def test_a_relationship_named_by_a_query_but_missing_from_the_tables_is_refused(
    tmp_path: Path,
) -> None:
    """Rule: every relationship a query names is a row of the Relationship table."""
    bad = Q3.replace("[:LINKS]", "[:HAUNTS]")
    assert _has(
        _problems(tmp_path, doc_text(q=Q1 + bad + Q2)),
        "relationship HAUNTS is not in the Relationship table",
    )
