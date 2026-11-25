"""Schema design optimality checks (owner 2026-11-25): the call-chain coverage rule, the plan
check, the inventory citation check and the modeling table check. Pure: temporary documents,
fake plans and a small fake inventory; no store.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.sanity.test_orchestrator_schema_design import (
    Q1,
    Q2,
    Q3,
    doc_text,
)
from tools.orchestrator import schemadesign, skeleton

SKEL_HEAD = (
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)
TOP = "| F1 | src/app/cli.py | run | def run(): | A1 | app.cli:run | - | - | - | step S1 |\n"
OTHER = "| F2 | src/app/cli.py | show | def show(): | A2 | app.cli:show | - | - | - | step S2 |\n"
PURE = "| F3 | src/app/lib.py | pure | def pure(): | A1 | app.cli:run | F1 | - | - | helper |\n"
WRITER = (
    "| F3 | src/app/lib.py | save | def save(): | A1 | app.cli:run | F1 | - | Entity.name "
    "| helper |\n"
)
ONLY_F2 = (Q1 + Q3 + Q2).replace("| F1 |", "| F2 |")


def _chain_problems(tmp_path: Path, skel_rows: str) -> list[str]:
    skel, doc = tmp_path / "SKELETON.md", tmp_path / "SCHEMA.md"
    skel.write_text(SKEL_HEAD + skel_rows)
    doc.write_text(doc_text(q=ONLY_F2))
    rows, bad = skeleton.read(skel)
    assert bad == []
    return schemadesign.problems(doc, rows, None)


def _has(found: list[str], *parts: str) -> bool:
    return any(all(p in f for p in parts) for f in found)


def test_a_top_caller_whose_chain_never_touches_the_store_needs_no_query(tmp_path: Path) -> None:
    """Rule: a top caller whose own call chain has no Reads or Writes needs no query, even if
    another row of its flow uses the store."""
    found = _chain_problems(tmp_path, TOP + OTHER + PURE)
    assert not _has(found, "top caller F1")


def test_a_top_caller_whose_called_row_writes_the_store_needs_a_query(tmp_path: Path) -> None:
    """Rule: a top caller whose called row (Used by link) writes the store is named by a query."""
    found = _chain_problems(tmp_path, TOP + OTHER + WRITER)
    assert _has(found, "top caller F1", "call chain", "no query names it")


# ----------------------------------------------------------------------- plans
IDX = "| Entity | name | Q1 | Q2 | yes: btree: lookups | KEEP |\n"
NOIDX = "| Entity | name | Q1 | Q2 | no: tiny | KEEP |\n"
Q2_TEXT = "MATCH (e:Entity) RETURN e.name"
SCANS = ("NodeByLabelScan", "AllNodesScan")
PRODUCTS = ("CartesianProduct",)


def _plans(tmp_path: Path, plans: dict, *, prop: str = IDX) -> list[str]:  # type: ignore[type-arg]
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(prop=prop))
    return schemadesign.plan_problems(doc, plans, SCANS, PRODUCTS)


def test_a_query_the_store_cannot_parse_is_refused(tmp_path: Path) -> None:
    """Rule: a query text the store refuses (parse error) is a problem naming the query."""
    assert _plans(tmp_path, {Q2_TEXT: [("ProduceResults@neo4j", "e.name")]}) == []
    found = _plans(tmp_path, {Q2_TEXT: "SyntaxError: invalid input"})
    assert _has(found, "query Q2", "does not parse", "SyntaxError")


@pytest.mark.parametrize("suffix", ["", "@neo4j"])
def test_a_label_scan_on_an_indexed_property_is_refused(tmp_path: Path, suffix: str) -> None:
    """Rule: a label scan over a label whose property the query names and the Properties table
    marks Index: yes is refused; an index seek passes."""
    seek = {Q2_TEXT: [(f"NodeIndexSeek{suffix}", "RANGE INDEX e:Entity(name)")]}
    assert _plans(tmp_path, seek) == []
    scan = {Q2_TEXT: [(f"NodeByLabelScan{suffix}", "e:Entity")]}
    assert _has(_plans(tmp_path, scan), "query Q2", "NodeByLabelScan", "Entity.name")
    assert _plans(tmp_path, scan, prop=NOIDX) == []  # no index declared: a scan is fine


@pytest.mark.parametrize("suffix", ["", "@neo4j"])
def test_a_cartesian_product_is_refused(tmp_path: Path, suffix: str) -> None:
    """Rule: a plan with a CartesianProduct (join with no shared key) is refused."""
    assert _plans(tmp_path, {Q2_TEXT: [(f"Apply{suffix}", "")]}) == []
    found = _plans(tmp_path, {Q2_TEXT: [(f"CartesianProduct{suffix}", "")]})
    assert _has(found, "query Q2", "CartesianProduct")


# ------------------------------------------------------------------- citations
INV = {
    "distributions": {},
    "stores": {"neo4j": {"results": {"SHOW PROCEDURES": [{"name": "db.index.vector.queryNodes"}]}}},
}


def _cite(tmp_path: Path, description: str) -> list[str]:
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(q=Q1.replace("| stores |", f"| {description} |") + Q3 + Q2))
    return schemadesign.citation_problems(INV, doc)


def test_a_cited_store_name_missing_from_the_inventory_is_refused(tmp_path: Path) -> None:
    """Rule: a cited <store>:<name> that the inventory does not list is refused."""
    assert _cite(tmp_path, "uses neo4j:db.index.vector.queryNodes") == []
    found = _cite(tmp_path, "uses neo4j:db.made.up")
    assert _has(found, "query Q1", "neo4j:db.made.up")


def test_none_found_with_what_was_searched_passes(tmp_path: Path) -> None:
    """Rule: 'none found: <searched>' cites nothing, so nothing is missing."""
    assert _cite(tmp_path, "none found: searched procedures for vector") == []


# -------------------------------------------------------------------- modeling
MHEAD = (
    "\n| Item | Modeled as | Alternatives considered | Why this one (the queries that need it) "
    "| Cost space | Cost speed |\n|---|---|---|---|---|---|\n"
)
ENT = "| Entity | node | a property of Chunk | Q1 and Q2 find it by name | O(n) | O(1) |\n"
LINK = "| LINKS | relationship | a list property | Q3 walks it | O(n) | O(1) |\n"


def _model(tmp_path: Path, rows: str) -> list[str]:
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(prop=IDX) + "\n" + MHEAD + rows)
    return schemadesign.modeling_problems(doc)


def test_a_complete_modeling_table_passes(tmp_path: Path) -> None:
    """Rule: one justified row per node and relationship passes."""
    assert _model(tmp_path, ENT + LINK) == []


def test_a_node_or_relationship_without_a_row_is_refused(tmp_path: Path) -> None:
    """Rule: every node and relationship of the schema tables has a modeling row."""
    assert _has(_model(tmp_path, ENT), "LINKS", "no row")
    assert _has(_model(tmp_path, LINK), "Entity", "no row")


def test_two_rows_for_one_item_are_refused(tmp_path: Path) -> None:
    """Rule: one row per item."""
    assert _has(_model(tmp_path, ENT + ENT + LINK), "Entity", "2 rows")


def test_a_row_for_an_item_that_is_no_node_or_relationship_is_refused(tmp_path: Path) -> None:
    """Rule: a modeling row names a node or relationship of the schema tables."""
    ghost = ENT.replace("Entity", "Ghost")
    assert _has(_model(tmp_path, ENT + LINK + ghost), "Ghost", "neither a node nor")


@pytest.mark.parametrize("form", ["node", "relationship", "property", "label", "Node"])
def test_modeled_as_inside_the_four_forms_passes(tmp_path: Path, form: str) -> None:
    """Rule: Modeled as is node, relationship, property or label."""
    assert _model(tmp_path, ENT.replace("| node |", f"| {form} |") + LINK) == []


@pytest.mark.parametrize("form", ["table", "document", "edge", "-"])
def test_modeled_as_outside_the_four_forms_is_refused(tmp_path: Path, form: str) -> None:
    """Rule: Modeled as outside node, relationship, property, label is refused."""
    found = _model(tmp_path, ENT.replace("| node |", f"| {form} |") + LINK)
    assert _has(found, "modeling Entity", "Modeled as")


@pytest.mark.parametrize("empty", ["-", " "])
@pytest.mark.parametrize("column", [2, 3])
def test_empty_alternatives_or_why_is_refused(tmp_path: Path, column: int, empty: str) -> None:
    """Rule: Alternatives considered and Why this one are filled."""
    cells = ENT.strip().strip("|").split("|")
    cells[column] = f" {empty} "
    row = "|" + "|".join(cells) + "|\n"
    found = _model(tmp_path, row + LINK)
    assert _has(found, "modeling Entity", schemadesign.MODELING[column], "empty")


def test_a_why_citing_an_unknown_query_id_is_refused(tmp_path: Path) -> None:
    """Rule: a query id cited in Why is a query of the query table."""
    found = _model(tmp_path, ENT.replace("Q1 and Q2", "Q9") + LINK)
    assert _has(found, "modeling Entity", "Q9", "not a query id")


# ------------------------------------------------------------------ live index
SCAN_PLAN = {Q2_TEXT: [("NodeByLabelScan", "e:Entity")]}


def _live(tmp_path: Path, live: set[tuple[str, str]] | None) -> list[str]:
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(prop=IDX))
    return schemadesign.plan_problems(doc, SCAN_PLAN, SCANS, PRODUCTS, live)


def test_a_scan_on_a_designed_index_absent_from_the_live_set_is_no_problem(tmp_path: Path) -> None:
    """Rule: a label scan on a designed index the live store lacks is not a problem (the index
    cannot be used yet); with the index live the same scan is a problem."""
    assert _live(tmp_path, set()) == []
    assert _live(tmp_path, {("Other", "name")}) == []
    assert _has(_live(tmp_path, {("Entity", "name")}), "Entity.name")


def test_a_scan_on_an_index_present_in_the_live_set_is_a_problem(tmp_path: Path) -> None:
    """Rule: a label scan over a property whose index exists live is refused; the index seek
    passes."""
    found = _live(tmp_path, {("Entity", "name"), ("Chunk", "id")})
    assert _has(found, "query Q2", "NodeByLabelScan", "Entity.name")
    seek = {Q2_TEXT: [("NodeIndexSeek", "RANGE INDEX e:Entity(name)")]}
    doc = tmp_path / "SCHEMA.md"
    assert schemadesign.plan_problems(doc, seek, SCANS, PRODUCTS, {("Entity", "name")}) == []


def test_a_live_set_of_none_keeps_the_old_refusal(tmp_path: Path) -> None:
    """Rule: live None (indexes unknown) counts every designed index, as before; omitting the
    argument is the same."""
    assert _has(_live(tmp_path, None), "query Q2", "Entity.name")
    doc = tmp_path / "SCHEMA.md"
    assert _has(schemadesign.plan_problems(doc, SCAN_PLAN, SCANS, PRODUCTS), "Entity.name")


def test_missing_indexes_lists_exactly_the_designed_ones_not_live(tmp_path: Path) -> None:
    """Rule: missing_indexes names each designed index absent from the live set, and none that
    is live or not designed."""
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(prop=IDX))
    gone = schemadesign.missing_indexes(doc, {("Other", "x")})
    assert len(gone) == 1 and "Entity.name" in gone[0]
    assert schemadesign.missing_indexes(doc, {("Entity", "name"), ("Other", "x")}) == []
    doc.write_text(doc_text(prop=NOIDX))
    assert schemadesign.missing_indexes(doc, set()) == []


# --------------------------------------------------------------- notifications
DEPRECATED = ("01N00", "01N01", "01N02")
REPLACEMENT = "Use the SEARCH clause instead of db.index.vector.queryNodes"


def _notified(tmp_path: Path, notices: list[tuple[str, str]]) -> list[str]:
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(prop=NOIDX))
    plans = {Q2_TEXT: [("ProduceResults@neo4j", "e.name")]}
    return schemadesign.plan_problems(
        doc, plans, SCANS, PRODUCTS, notices={Q2_TEXT: notices}, deprecated=DEPRECATED
    )


def test_a_query_with_a_deprecated_status_code_is_refused_quoting_the_replacement(
    tmp_path: Path,
) -> None:
    """Rule: a query whose notifications carry a deprecated status code is refused and the
    problem names the query and quotes the replacement text the store gave."""
    found = _notified(tmp_path, [("01N01", REPLACEMENT)])
    assert _has(found, "query Q2", "deprecated", REPLACEMENT)


def test_a_missing_label_notification_is_not_refused(tmp_path: Path) -> None:
    """Rule: a notification whose code is not in the deprecated list (01N50, missing label on
    an empty store) is no problem."""
    assert _notified(tmp_path, [("01N50", "the label Entity does not exist")]) == []


# ------------------------------------------------------------ missing index error
INDEX_MISSING = ("Neo.ClientError.Schema.IndexNotFound",)
NOT_FOUND = (
    "Neo.ClientError.Schema.IndexNotFound: There is no index named 'entityname' "
    "(the index entityname does not exist)"
)


def _index_error(tmp_path: Path, *, prop: str) -> list[str]:
    doc = tmp_path / "SCHEMA.md"
    doc.write_text(doc_text(prop=prop))
    return schemadesign.plan_problems(
        doc, {Q2_TEXT: NOT_FOUND}, SCANS, PRODUCTS, set(), index_missing=INDEX_MISSING
    )


def test_an_index_not_found_error_on_a_designed_index_is_no_problem(tmp_path: Path) -> None:
    """Rule: a plan error with an index_missing code on an index the design declares
    (Index: yes on that label and property) the store lacks is the create-it note, no problem."""
    assert _index_error(tmp_path, prop=IDX) == []


def test_an_index_not_found_error_on_an_undeclared_index_is_refused(tmp_path: Path) -> None:
    """Rule: the same error when the design does not declare that index stays a refusal."""
    assert _has(_index_error(tmp_path, prop=NOIDX), "query Q2", "does not parse")
