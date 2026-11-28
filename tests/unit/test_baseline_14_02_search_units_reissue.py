"""baseline-14-02 acceptance: search_units (Q76 vector-only search, Q77 unranked bulk read).

Vector mode runs on the real test Neo4j (NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD /
NEO4J_DATABASE from the sandbox environment). Only embed_texts (baseline-01-04, another
ticket) is faked, through its frozen signature, so the query vector is known. List mode fakes
read_units (baseline-03-09, another ticket) the same way. Each test isolates itself with
scopes starting with ``qa-b1402r-``, removed before and after.
"""

from __future__ import annotations

import ast
import math
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import neo4j
import pytest
from neo4j_graphrag.indexes import create_vector_index

import memini.infra.graph.corpus as corpus_mod
import memini.infra.graph.store as store_mod
import memini.infra.llm.client as client_mod
from memini.infra.graph.schema import GraphNames, load_schema, vector_index_name
from memini.infra.graph.store import GraphStore, search_units, write_vectors

PREFIX = "qa-b1402r-"
DEFAULT_DIMENSION = 4
QUERY_TEXT = "where is the parser configured"


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


@pytest.fixture(scope="module")
def names() -> GraphNames:
    return load_schema().names


class Probe:
    """A plain driver to seed the graph and read the vector index back."""

    def __init__(self) -> None:
        self.driver = neo4j.GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )

    def rows(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(query, params, database_=_database())
        return [record.data() for record in records]

    def cleanup(self) -> None:
        self.rows("MATCH (n) WHERE n.scope STARTS WITH $prefix DETACH DELETE n", prefix=PREFIX)

    def vector_index(self, label: str, prop: str) -> tuple[str, int]:
        """Return (name, dimension) of the default vector index on label.prop; create if missing."""
        wanted = vector_index_name(label, prop)
        for _ in range(2):
            for row in self.rows(
                "SHOW INDEXES YIELD name, type, labelsOrTypes, properties, options "
                "RETURN name, type, labelsOrTypes, properties, options"
            ):
                if row["name"] == wanted:
                    assert str(row["type"]).upper() == "VECTOR"
                    assert row["labelsOrTypes"] == [label]
                    assert (row["properties"] or [None])[0] == prop
                    config = (row["options"] or {}).get("indexConfig") or {}
                    dim = int(config.get("vector.dimensions") or DEFAULT_DIMENSION)
                    self.rows("CALL db.awaitIndexes(120)")
                    return wanted, dim
            create_vector_index(
                self.driver,
                name=wanted,
                label=label,
                embedding_property=prop,
                dimensions=DEFAULT_DIMENSION,
                similarity_fn="cosine",
                fail_if_exists=False,
                neo4j_database=_database(),
            )
        raise AssertionError(f"no vector index {wanted} on {label}.{prop}")


@pytest.fixture
def probe() -> Iterator[Probe]:
    p = Probe()
    p.cleanup()
    try:
        yield p
    finally:
        p.cleanup()
        p.driver.close()


@pytest.fixture
def store(probe: Probe) -> Iterator[GraphStore]:
    s = GraphStore().connect()
    try:
        yield s
    finally:
        s.close()


@dataclass
class Ctx:
    """The real database pieces a vector-mode test needs."""

    probe: Probe
    store: GraphStore
    names: GraphNames
    index_name: str
    dim: int


@pytest.fixture
def ctx(probe: Probe, store: GraphStore, names: GraphNames) -> Ctx:
    index_name, dim = probe.vector_index(names.labels.entity, names.properties.embedding)
    return Ctx(probe, store, names, index_name, dim)


def vec(dim: int, *head: float) -> list[float]:
    assert dim >= len(head)
    return [float(x) for x in head] + [0.0] * (dim - len(head))


def angle_vec(dim: int, tilt: float) -> list[float]:
    """A vector whose cosine to vec(dim, 1.0) falls as ``tilt`` grows."""
    return vec(dim, 1.0, tilt)


class EmbedRecorder:
    """Stands in for embed_texts (another ticket): returns a fixed vector, records the calls."""

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[list[str]] = []

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [list(self.vector) for _ in texts]


@pytest.fixture
def read_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Replace read_units with a recorder so a test can prove vector mode never reaches it."""
    calls: list[Any] = []

    def recorder(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append((args, kwargs))
        return []

    monkeypatch.setattr(corpus_mod, "read_units", recorder)
    return calls


def _seed(
    probe: Probe,
    store: GraphStore,
    names: GraphNames,
    scope: str,
    units: list[tuple[str, list[float], dict[str, Any]]],
    *,
    superseded: Sequence[str] = (),
) -> None:
    """Write units through the real store (active) with their embeddings; supersede some."""
    p = names.properties
    label = names.labels.entity
    items = [{p.id: uid, p.content_hash: f"{scope}-{uid}", **props} for uid, _, props in units]
    store.write(label, scope, items, updated_by="qa-test")
    written = write_vectors(
        probe.driver,
        label,
        p.embedding,
        scope,
        {uid: v for uid, v, _ in units},
        database=_database(),
    )
    assert written == len(units)
    for old in superseded:
        replacement = f"{old}-new"
        store.write(
            label,
            scope,
            [{p.id: replacement, p.content_hash: f"{scope}-{replacement}"}],
            updated_by="qa-test",
        )
        store.supersede(label, scope, replacement, old, updated_by="qa-test")


def _ids(hits: list[dict[str, Any]], names: GraphNames) -> list[str]:
    return [hit[names.properties.id] for hit in hits]


def _assert_best_first(hits: list[dict[str, Any]], names: GraphNames) -> None:
    scores = [hit[names.properties.score] for hit in hits]
    assert all(isinstance(s, float) for s in scores)
    assert scores == sorted(scores, reverse=True)


def _main_fixture(ctx: Ctx) -> str:
    """Seed the scope under test, another nearer scope and a superseded unit; return the scope."""
    dim, names = ctx.dim, ctx.names
    scope = PREFIX + "main"
    _seed(
        ctx.probe,
        ctx.store,
        names,
        scope,
        [
            ("u-old", angle_vec(dim, 0.0), {"name": "old", "summary": "s-old", "type": "fn"}),
            ("u-1", angle_vec(dim, 0.1), {"name": "one", "summary": "s-one", "type": "fn"}),
            ("u-2", angle_vec(dim, 0.4), {"name": "two", "type": "fn"}),
            ("u-3", angle_vec(dim, 0.9), {"name": "three", "summary": "s-3", "type": "cls"}),
            ("u-4", angle_vec(dim, 2.0), {"name": "four", "summary": "s-4", "type": "cls"}),
        ],
        superseded=["u-old"],
    )
    _seed(
        ctx.probe,
        ctx.store,
        names,
        PREFIX + "other",
        [
            ("o-1", angle_vec(dim, 0.0), {"name": "o1", "summary": "x", "type": "fn"}),
            ("o-2", angle_vec(dim, 0.05), {"name": "o2", "summary": "y", "type": "fn"}),
        ],
    )
    return scope


# --- Q76: vector mode (AC2, AC4) ----------------------------------------------------------------


def test_q76_vector_search_returns_active_units_of_scope_best_first(
    ctx: Ctx, monkeypatch: pytest.MonkeyPatch, read_calls: list[Any]
) -> None:
    """Q76 / AC2 / AC6: ranked, active-only, scope-restricted hits with id, score and fields."""
    names = ctx.names
    scope = _main_fixture(ctx)
    embed = EmbedRecorder(vec(ctx.dim, 1.0))
    monkeypatch.setattr(client_mod, "embed_texts", embed)

    hits = search_units(
        ctx.store, scope, text=QUERY_TEXT, fields=["name", "summary"], index=ctx.index_name, top_k=3
    )

    p = names.properties
    assert _ids(hits, names) == ["u-1", "u-2", "u-3"]
    _assert_best_first(hits, names)
    assert hits[0][p.score] > hits[1][p.score] > hits[2][p.score]
    for hit in hits:
        assert set(hit) == {p.id, p.score, "name", "summary"}
        assert isinstance(hit[p.id], str)
    assert [hit["name"] for hit in hits] == ["one", "two", "three"]
    assert [hit["summary"] for hit in hits] == ["s-one", None, "s-3"]
    assert embed.calls == [[QUERY_TEXT]]
    assert read_calls == []


def test_q76_returns_every_match_when_fewer_than_top_k(
    ctx: Ctx, monkeypatch: pytest.MonkeyPatch, read_calls: list[Any]
) -> None:
    """Q76: fewer matches than top_k: every active unit of the scope, best first."""
    names = ctx.names
    scope = _main_fixture(ctx)
    monkeypatch.setattr(client_mod, "embed_texts", EmbedRecorder(vec(ctx.dim, 1.0)))

    hits = search_units(ctx.store, scope, text=QUERY_TEXT, index=ctx.index_name, top_k=50)

    p = names.properties
    # Not u-old (superseded), not its replacement (no embedding), not the other scope's units.
    assert _ids(hits, names) == ["u-1", "u-2", "u-3", "u-4"]
    _assert_best_first(hits, names)
    for hit in hits:
        assert set(hit) == {p.id, p.score}
    assert read_calls == []


def test_q76_score_is_the_index_similarity(ctx: Ctx, monkeypatch: pytest.MonkeyPatch) -> None:
    """Q76: the score is Neo4j's cosine similarity (1 + cos) / 2."""
    names = ctx.names
    scope = _main_fixture(ctx)
    monkeypatch.setattr(client_mod, "embed_texts", EmbedRecorder(vec(ctx.dim, 1.0)))

    hits = search_units(ctx.store, scope, text=QUERY_TEXT, index=ctx.index_name, top_k=1)

    assert _ids(hits, names) == ["u-1"]
    cos = 1.0 / math.sqrt(1.0 + 0.1**2)
    assert hits[0][names.properties.score] == pytest.approx((1.0 + cos) / 2.0, abs=1e-4)


def test_q76_where_filter_widens_pool_and_keeps_top_k_among_matches(
    ctx: Ctx, monkeypatch: pytest.MonkeyPatch, read_calls: list[Any]
) -> None:
    """Q76: where restricts by equality; the pool widens past nearer non-matching units."""
    names, dim = ctx.names, ctx.dim
    scope = PREFIX + "where"
    units: list[tuple[str, list[float], dict[str, Any]]] = [
        (f"near-{i}", angle_vec(dim, 0.01 * (i + 1)), {"name": f"n{i}", "type": "drop"})
        for i in range(6)
    ]
    units += [
        ("keep-a", angle_vec(dim, 0.5), {"name": "ka", "type": "keep"}),
        ("keep-b", angle_vec(dim, 1.0), {"name": "kb", "type": "keep"}),
        ("keep-c", angle_vec(dim, 3.0), {"name": "kc", "type": "keep"}),
    ]
    _seed(ctx.probe, ctx.store, names, scope, units)
    monkeypatch.setattr(client_mod, "embed_texts", EmbedRecorder(vec(dim, 1.0)))

    hits = search_units(
        ctx.store,
        scope,
        text=QUERY_TEXT,
        where={"type": "keep"},
        fields=["type", "name"],
        index=ctx.index_name,
        top_k=2,
    )

    assert _ids(hits, names) == ["keep-a", "keep-b"]
    assert [hit["type"] for hit in hits] == ["keep", "keep"]
    assert [hit["name"] for hit in hits] == ["ka", "kb"]
    _assert_best_first(hits, names)
    assert read_calls == []


def test_q76_default_index_is_the_unit_embedding_index(
    ctx: Ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q76: index=None uses vector_index_name(unit label, embedding)."""
    names = ctx.names
    assert ctx.index_name == vector_index_name(names.labels.entity, names.properties.embedding)
    scope = _main_fixture(ctx)
    monkeypatch.setattr(client_mod, "embed_texts", EmbedRecorder(vec(ctx.dim, 1.0)))

    named = search_units(
        ctx.store, scope, text=QUERY_TEXT, fields=["name"], index=ctx.index_name, top_k=3
    )
    found = search_units(ctx.store, scope, text=QUERY_TEXT, fields=["name"], top_k=3)

    p = names.properties
    assert _ids(found, names) == ["u-1", "u-2", "u-3"]
    assert [h[p.score] for h in found] == pytest.approx([h[p.score] for h in named])
    assert [h["name"] for h in found] == ["one", "two", "three"]


def test_q76_embed_failure_returns_empty_list(
    store: GraphStore, monkeypatch: pytest.MonkeyPatch, read_calls: list[Any]
) -> None:
    """Q76: [] on embed failure, and no fallback to the bulk read."""
    calls: list[list[str]] = []

    def failing(texts: Sequence[str]) -> list[list[float]]:
        calls.append(list(texts))
        raise RuntimeError("embedding provider unavailable")

    monkeypatch.setattr(client_mod, "embed_texts", failing)

    hits = search_units(store, PREFIX + "fail", text=QUERY_TEXT, fields=["name"], top_k=5)

    assert hits == []
    assert calls == [[QUERY_TEXT]]
    assert read_calls == []


@pytest.mark.parametrize(
    ("where", "fields"),
    [
        ({"not_a_unit_property": "x"}, ()),
        (None, ["name", "not_a_unit_property"]),
    ],
)
def test_q76_unknown_property_raises_before_embedding(
    store: GraphStore,
    monkeypatch: pytest.MonkeyPatch,
    read_calls: list[Any],
    where: dict[str, Any] | None,
    fields: Sequence[str],
) -> None:
    """Q76: a where key or field that is not a unit property is a ValueError, nothing embedded."""
    embed = EmbedRecorder(vec(DEFAULT_DIMENSION, 1.0))
    monkeypatch.setattr(client_mod, "embed_texts", embed)

    with pytest.raises(ValueError):
        search_units(store, PREFIX + "bad", text=QUERY_TEXT, where=where, fields=fields)

    assert embed.calls == []
    assert read_calls == []


def test_q76_unconnected_store_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch, read_calls: list[Any]
) -> None:
    """Q76: vector mode on a store that is not connected raises RuntimeError."""
    monkeypatch.setattr(client_mod, "embed_texts", EmbedRecorder(vec(DEFAULT_DIMENSION, 1.0)))

    with pytest.raises(RuntimeError, match="connect"):
        search_units(GraphStore(), PREFIX + "x", text=QUERY_TEXT, fields=["name"])

    assert read_calls == []


# --- Q77: list mode (AC3, AC5) ------------------------------------------------------------------


def _bind_read_units(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Map a read_units call onto its parameter names (store, scope, label, fields, ...)."""
    positional = ("store", "scope", "label", "fields")
    assert len(args) <= len(positional)
    bound: dict[str, Any] = {"where": None, "limit": 0}
    bound.update(dict(zip(positional, args, strict=False)))
    bound.update(kwargs)
    assert set(bound) == {"store", "scope", "label", "fields", "where", "limit"}
    return bound


class ReadRecorder:
    """Stands in for read_units (another ticket) through its frozen signature."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append((args, kwargs))
        return [dict(row) for row in self.rows]


def test_q77_list_mode_passes_filter_fields_and_limit(
    store: GraphStore, names: GraphNames, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q77 / AC3 / AC6: no text: one read_units call, its rows back in order, no embedding."""
    p = names.properties
    rows = [
        {p.id: "u-1", "name": "one", "type": "fn"},
        {p.id: "u-2", "name": "two", "type": "fn"},
    ]
    reader = ReadRecorder(rows)
    embed = EmbedRecorder(vec(DEFAULT_DIMENSION, 1.0))
    monkeypatch.setattr(corpus_mod, "read_units", reader)
    monkeypatch.setattr(client_mod, "embed_texts", embed)
    where = {"type": "fn"}

    result = search_units(store, PREFIX + "list", where=where, fields=("name", "type"), top_k=7)

    assert result == rows
    assert len(reader.calls) == 1
    bound = _bind_read_units(*reader.calls[0])
    assert bound["store"] is store
    assert bound["scope"] == PREFIX + "list"
    assert bound["label"] == names.labels.entity
    assert list(bound["fields"]) == ["name", "type"]
    assert dict(bound["where"]) == where
    assert bound["limit"] == 7
    assert embed.calls == []


def test_q77_list_mode_defaults(
    store: GraphStore, names: GraphNames, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q77: defaults pass no fields, no filter and the top_k default 10 as the limit."""
    reader = ReadRecorder([])
    embed = EmbedRecorder(vec(DEFAULT_DIMENSION, 1.0))
    monkeypatch.setattr(corpus_mod, "read_units", reader)
    monkeypatch.setattr(client_mod, "embed_texts", embed)

    result = search_units(store, PREFIX + "list-default")

    assert result == []
    assert len(reader.calls) == 1
    bound = _bind_read_units(*reader.calls[0])
    assert bound["label"] == names.labels.entity
    assert list(bound["fields"]) == []
    assert bound["where"] is None
    assert bound["limit"] == 10
    assert embed.calls == []


def test_q77_list_mode_strips_embeddings(
    store: GraphStore, names: GraphNames, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q77: every key starting with the embedding property is removed from the rows."""
    p = names.properties
    rows = [
        {p.id: "u-1", "name": "one", p.embedding: [0.1, 0.2], p.embedding_code: [0.3]},
        {p.id: "u-2", "summary": "s", p.embedding: [0.5]},
        {p.id: "u-3", "type": "fn"},
    ]
    monkeypatch.setattr(corpus_mod, "read_units", ReadRecorder(rows))
    monkeypatch.setattr(client_mod, "embed_texts", EmbedRecorder(vec(DEFAULT_DIMENSION, 1.0)))

    result = search_units(store, PREFIX + "strip", top_k=1000)

    assert result == [
        {p.id: "u-1", "name": "one"},
        {p.id: "u-2", "summary": "s"},
        {p.id: "u-3", "type": "fn"},
    ]


# --- AC1, AC7: the no-hardcoding rule and nothing else changed ----------------------------------

EXACT = {
    "active",
    "call",
    "canonical_id",
    "code_score",
    "content_hash",
    "cross_domain",
    "define",
    "deleted",
    "dirty",
    "embedding",
    "embedding_code",
    "execute_query",
    "extracted",
    "gql_status",
    "gql_status_objects",
    "import",
    "label",
    "line_end",
    "line_start",
    "scope",
    "sequence",
    "shared",
    "similarity",
    "status_description",
    "superseded",
    "updated_at",
    "updated_by",
    "Cypher",
    "EXPLAIN ",
    "NEO4J_PASSWORD",
    "NEO4J_URI",
    "NEO4J_USER",
    "AllNodesScan",
    "NodeByLabelScan",
    "CartesianProduct",
}
CONTAINS = (
    "Artifact",
    "BELONGS_TO_COMMUNITY",
    "CODE_LINK",
    "CONTAINS",
    "Chunk",
    "Community",
    "Domain",
    "Entity",
    "HAS_CHUNK",
    "HAS_DOMAIN",
    "HAS_ENTITY",
    "HIERARCHICAL_LINK",
    "INTER_LAYER_LINK",
    "Project",
    "RELATED_TO",
    "RelationType",
    "SIMILAR",
    "SUPERSEDES",
    "content",
    "description",
    "kind",
    "labels",
    "level",
    "line",
    "memini",
    "name",
    "neo4j",
    "order",
    "references",
    "role",
    "score",
    "status",
    "summary",
    "type",
)
MAIN_DEFS = {
    "_names",
    "_Shared",
    "_required",
    "get_driver",
    "close_driver",
    "GraphStore",
    "write_vectors",
    "delete",
    "_vector_search",
    "_cypher_search",
    "_domain_path",
    "search_entities",
    "search_communities",
    "stats",
    "forget",
    "search_units",
    "census",
    "write_units",
}


def _module_tree() -> ast.Module:
    assert store_mod.__file__ is not None
    return ast.parse(Path(store_mod.__file__).read_text(encoding="utf-8"))


def test_ac1_search_units_holds_no_refused_literal() -> None:
    """AC1: no string literal in search_units the no-hardcoding gate refuses (docstring aside)."""
    funcs = [
        node
        for node in _module_tree().body
        if isinstance(node, ast.FunctionDef) and node.name == "search_units"
    ]
    assert len(funcs) == 1
    func = funcs[0]
    doc = ast.get_docstring(func, clean=False)
    body = func.body[1:] if doc is not None else func.body
    # A body that only raises is the stub, not an implementation.
    assert not (len(body) == 1 and isinstance(body[0], ast.Raise))
    refused: list[tuple[int, str]] = []
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                if text in EXACT or any(word in text for word in CONTAINS):
                    refused.append((node.lineno, text))
    assert refused == []


def test_ac7_no_function_or_class_added_or_removed() -> None:
    """AC7: the work stays inside search_units; store.py's top-level defs are those of main."""
    defs = {
        node.name
        for node in _module_tree().body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }
    assert defs == MAIN_DEFS
