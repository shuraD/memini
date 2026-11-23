"""``schema-census <scope>`` lists every stored item, with no model call (owner 2026-11-23, item 2).

The list is the union of the schema files of ``[schema_census] files``, the live store's census
(read-only; a store that is not asked gives a note) and the old code's query strings (old writer
and reader with ``file:line function``). It is kept in the state folder and written as the
machine section of the schema document; New reader / New writer come from the skeleton's Reads
and Writes as ``<row id> <function>``. The review's cells and rows survive a re-run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tools.orchestrator import cli, config, cypherscan, inventory, schemausage

SCHEMA = """nodes:
  Entity:
    properties: [id, name, status]
    values:
      status: [active, deleted]
  Chunk:
    properties: [id]
relationships:
  HAS_ENTITY: {from: Chunk, to: Entity, properties: [order]}
"""
OLD = """QUERY_TOP = "MATCH (n:Legacy) RETURN n.flag"


def save_entity(tx, rows):
    tx.run("UNWIND $rows AS r MERGE (e:Entity {id: r.id}) SET e.name = r.name, e.rank = r.rank")


class Finder:
    def find(self, tx, x):
        tx.run(f"MATCH (c:Chunk)-[h:HAS_ENTITY]->(e:Entity) WHERE e.rank > 1 RETURN h.order, {x}")
        return "no query here: plain words"
"""
SKELETON = (
    "# Skeleton\n\n"
    "| Id | File | Function | Signature | Cards | Top caller | Used by | Reads | Writes | Note |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
    "| V01 | src/app/store.py | save_entity | def save_entity(): | A1 | app.store:save_entity "
    "| - | - | Entity, Entity.name, Entity.score | x |\n"
    "| V04 | src/app/find.py | find_entity | def find_entity(): | A2 | app.find:find_entity "
    "| - | Entity.name, Entity.status | - | x |\n"
)


def _cfg(tmp_path: Path) -> config.Config:
    repo = tmp_path / "r"
    repo.mkdir()
    (tmp_path / "schema.yaml").write_text(SCHEMA)
    old = tmp_path / "old"
    (old / "pkg").mkdir(parents=True)
    (old / "tests").mkdir()
    (old / "pkg" / "store.py").write_text(OLD)
    (old / "tests" / "test_x.py").write_text('Q = "MATCH (t:FromATest) RETURN t"\n')
    docs = tmp_path / "docs"
    docs.mkdir()
    over: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "skeleton": {"dir": str(docs), "old_code": str(old)},
        "schema_census": {"files": [str(tmp_path / "schema.yaml")]},
    }
    cfg = config.load_config(repo, overrides=over)
    cfg.skeleton.doc("skeleton", "v1").write_text(SKELETON)
    return cfg


def _table(cfg: config.Config) -> dict[str, dict[str, str]]:
    return schemausage.doc_rows(cfg.skeleton.doc(cfg.census.document, "v1"))


def test_the_census_is_the_union_of_schema_old_code_and_declared_items(tmp_path: Path) -> None:
    """Rule: one item per label, type, label.property, rel.property and allowed value of the
    schema, plus the old code's items (tests skipped) and the skeleton's undeclared ones (new);
    an unset store URI gives a note, not a failure."""
    cfg = _cfg(tmp_path)
    items, notes = schemausage.take(cfg, "v1", {})

    assert items["Entity.status=active"].kind == "value"
    assert items["HAS_ENTITY.order"].sources == ["schema", "old"]
    assert items["Entity.rank"].sources == ["old"]
    assert items["Legacy.flag"].old_readers == ["pkg/store.py:1 <module>"]
    assert items["Entity.name"].old_writers == ["pkg/store.py:5 save_entity"]
    assert items["Entity.rank"].old_readers == ["pkg/store.py:10 Finder.find"]
    assert items["Entity.score"].sources == ["new"]
    assert "FromATest" not in items
    assert any("live store neo4j: skipped" in n for n in notes)
    assert schemausage.load(cfg, "v1") == (items, notes)


def test_the_live_census_adds_the_store_s_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: the store's census rows (kind, name, property) are items with the source live; the
    store is asked with the census queries of its config only."""
    cfg = _cfg(tmp_path)
    asked: list[tuple[str, ...]] = []

    def ask(store: config.Store, local: object, env: object) -> dict[str, Any]:
        asked.append(store.queries)
        rows = [
            {"kind": "node", "name": "Entity", "property": "name"},
            {"kind": "node", "name": "Orphan", "property": None},
            {"kind": "relationship", "name": "HAS_ENTITY", "property": "weight"},
        ]
        return {"state": "reachable", "results": {"q": rows}, "error": ""}

    monkeypatch.setattr(inventory, "_ask", ask)
    items, notes = schemausage.take(cfg, "v1", {})
    store = next(s for s in cfg.inventory.stores if s.name == cfg.census.store)
    assert asked == [store.census]
    assert all(q.startswith("CALL db.schema.") for q in store.census)
    assert items["Entity.name"].sources == ["schema", "live", "old"]
    assert items["Orphan"].sources == ["live"]
    assert items["HAS_ENTITY.weight"].kind == "relationship property"
    assert "live store neo4j: reachable" in notes


def test_the_document_gets_machine_cells_and_keeps_the_review_s(tmp_path: Path) -> None:
    """Rule: the machine fills Item, Source, Old reader / writer, New reader and New writer
    (``<row id> <function>``, an allowed value through its property); a re-run keeps the
    review's cells, rows the census does not list, and the text around the section."""
    cfg = _cfg(tmp_path)
    schemausage.take(cfg, "v1", {})
    rows = _table(cfg)
    assert list(next(iter(rows.values()))) == list(schemausage.HEADER)
    assert rows["Entity.name"]["New reader"] == "V04 find_entity"
    assert rows["Entity.name"]["New writer"] == "V01 save_entity"
    assert rows["Entity.status=deleted"]["New reader"] == "V04 find_entity"
    assert rows["Chunk"]["New reader"] == "-"
    assert rows["Entity.rank"]["Old reader / writer"] == (
        "W pkg/store.py:5 save_entity; R pkg/store.py:10 Finder.find"
    )

    doc = cfg.skeleton.doc(cfg.census.document, "v1")
    text = doc.read_text().replace(
        "| Entity.name | schema, old |  |", "| Entity.name | schema, old | Shown in answers |"
    )
    extra = "| Entity.summary | new | Answer text | A2 | - | - | - | answers | ADD |\n"
    text = "Intro kept.\n" + text.replace("\n\nCensus notes:", "\n" + extra + "\nCensus notes:")
    doc.write_text(text + "\nAfter kept.\n")
    schemausage.take(cfg, "v1", {})
    rows = _table(cfg)
    assert rows["Entity.name"]["What it is for"] == "Shown in answers"
    assert rows["Entity.summary"]["Reader kind"] == "answers"
    assert rows["Entity.summary"]["Source"] == "new"
    after = doc.read_text()
    assert after.startswith("Intro kept.\n")
    assert after.endswith("After kept.\n")
    assert after.count(schemausage.START) == 1


def test_the_command_prints_the_counts_and_needs_the_skeleton(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule: schema-census prints the item count per source; without the skeleton document it
    refuses (exit 2)."""
    cfg = _cfg(tmp_path)
    for store in cfg.inventory.stores:  # no live store in a test
        monkeypatch.delenv(store.uri_env, raising=False)
    over = {
        "repo": str(cfg.repo),
        "state_dir": str(cfg.state_dir),
        "skeleton": {"dir": str(cfg.skeleton.dir), "old_code": str(cfg.skeleton.old_code)},
        "schema_census": {"files": [str(p) for p in cfg.census.files]},
    }
    argv = ["--config-json", json.dumps(over)]
    assert cli.main(["schema-census", "v1", *argv]) == 0
    out = capsys.readouterr().out
    assert "schema census v1:" in out and "new 1" in out
    cfg.skeleton.doc("skeleton", "v1").unlink()
    assert cli.main(["schema-census", "v1", *argv]) == 2


def test_old_query_strings_name_their_written_and_read_items() -> None:
    """Rule: a query is cut at its clause keywords; a pattern's labels, types and map keys and a
    bound variable's properties are written after a writer clause and read after a reader."""
    found = set(
        cypherscan.scan_text(
            "MATCH (a:Doc)-[r:LINKS|:CITES {w: 1}]->(b) MERGE (a)-[:SEEN]->(:Tag {name: $n}) "
            "SET a.seen = true RETURN r.w, $p.x, apoc.x",
            ["CREATE", "MERGE", "SET"],
            ["MATCH", "WHERE", "RETURN", "WITH"],
        )
    )
    assert found == {
        ("Doc", "node", "reader"),
        ("LINKS", "relationship", "reader"),
        ("CITES", "relationship", "reader"),
        ("LINKS.w", "relationship property", "reader"),
        ("CITES.w", "relationship property", "reader"),
        ("SEEN", "relationship", "writer"),
        ("Tag", "node", "writer"),
        ("Tag.name", "node property", "writer"),
        ("Doc.seen", "node property", "writer"),
    }
    assert cypherscan.scan_text("no clause words here (x:Y)", ["SET"], ["MATCH"]) == []
