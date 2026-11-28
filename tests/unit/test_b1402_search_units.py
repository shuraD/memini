"""baseline-14-02 acceptance: ``store.search_units`` (card lines Q76 and Q77).

Q76 (text given) runs against the real test Neo4j: units are written through
``GraphStore.write`` and ``write_vectors``; only ``embed_texts`` (baseline-01-04, not built
yet) is faked, through its module attribute. Q77 (no text) fakes ``read_units``
(baseline-03-09, not built yet) the same way. The Neo4j settings come only from the
``NEO4J_*`` environment variables; every graph name comes from the typed schema names.
"""

from __future__ import annotations

import ast
import inspect
import math
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import neo4j
import pytest
from neo4j_graphrag.indexes import create_vector_index

import memini.infra.graph.corpus as corpus_mod
import memini.infra.graph.store as store_mod
import memini.infra.llm.client as client_mod
from memini.infra.graph.schema import load_schema, vector_index_name
from memini.infra.graph.store import GraphStore, get_driver, search_units, write_vectors

PREFIX = "qa-b1402-"
DEFAULT_DIMENSION = 4
AUTHOR = "qa-b1402"

SCHEMA = load_schema()
NAMES = SCHEMA.names
P = NAMES.properties
LABEL = NAMES.labels.entity
UNIT_PROPS = SCHEMA.nodes[LABEL]
ID, SCORE = P.id, P.score


def _database() -> str | None:
    return os.environ.get("NEO4J_DATABASE") or None


# --- fixtures ------------------------------------------------------------------------------------


class Probe:
    """A plain driver to prepare indexes, clean up and read back the graph."""

    def __init__(self) -> None:
        self.driver = neo4j.GraphDatabase.driver(
            os.environ["NEO4J_URI"],
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
        )

    def rows(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(query, params, database_=_database())
        return [record.data() for record in records]

    def cleanup(self) -> None:
        self.driver.execute_query(
            f"MATCH (n) WHERE n.`{P.scope}` STARTS WITH $prefix DETACH DELETE n",
            {"prefix": PREFIX},
            database_=_database(),
        )

    def index_dimension(self, prop: str) -> int:
        """Return the dimension of the vector index vector_index_name(LABEL, prop); create it."""
        name = vector_index_name(LABEL, prop)
        for _ in range(2):
            found = self.rows("SHOW INDEXES YIELD name, options WHERE name = $n", n=name)
            if found:
                config = (found[0]["options"] or {}).get("indexConfig") or {}
                self.driver.execute_query("CALL db.awaitIndexes(120)", database_=_database())
                return int(config.get("vector.dimensions") or DEFAULT_DIMENSION)
            create_vector_index(
                self.driver,
                name=name,
                label=LABEL,
                embedding_property=prop,
                dimensions=DEFAULT_DIMENSION,
                similarity_fn="cosine",
                fail_if_exists=False,
                neo4j_database=_database(),
            )
        raise AssertionError(f"no vector index {name}")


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


@pytest.fixture
def dim(probe: Probe) -> int:
    return probe.index_dimension(P.embedding)


@pytest.fixture
def embed(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake embed_texts (module attribute); state['vector'] is returned, state['error'] raised."""
    state: dict[str, Any] = {"calls": [], "vector": None, "error": None}

    def fake(texts: Sequence[str]) -> list[list[float]]:
        state["calls"].append(list(texts))
        if state["error"] is not None:
            raise state["error"]
        return [list(state["vector"]) for _ in texts]

    monkeypatch.setattr(client_mod, "embed_texts", fake)
    return state


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fake read_units (module attribute); records bound arguments, returns state['rows']."""
    signature = inspect.signature(corpus_mod.read_units)
    state: dict[str, Any] = {"calls": [], "rows": []}

    def fake(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        state["calls"].append(bound.arguments)
        return [dict(row) for row in state["rows"]]

    monkeypatch.setattr(corpus_mod, "read_units", fake)
    return state


# --- helpers -------------------------------------------------------------------------------------


def vec(d: int, *head: float) -> list[float]:
    assert d >= len(head)
    return [float(x) for x in head] + [0.0] * (d - len(head))


def cosine_score(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return (1.0 + dot / norm) / 2.0


def seed(
    store: GraphStore,
    scope: str,
    units: Sequence[tuple[str, dict[str, Any], list[float]]],
    prop: str | None = None,
) -> None:
    """Write units (id, properties, vector) through GraphStore.write and write_vectors."""
    items = [{P.id: uid, P.content_hash: f"{scope}:{uid}", **props} for uid, props, _ in units]
    store.write(LABEL, scope, items, updated_by=AUTHOR)
    written = write_vectors(
        get_driver(),
        LABEL,
        prop or P.embedding,
        scope,
        {uid: v for uid, _, v in units},
        database=store.database,
    )
    assert written == len(units)


def ids(hits: list[dict[str, Any]]) -> list[str]:
    return [hit[ID] for hit in hits]


def assert_best_first(hits: list[dict[str, Any]]) -> None:
    scores = [hit[SCORE] for hit in hits]
    assert scores == sorted(scores, reverse=True)


# --- Q76: vector-only search ---------------------------------------------------------------------


def _basic_scope(store: GraphStore, dim: int) -> tuple[str, dict[str, list[float]]]:
    scope = PREFIX + "basic"
    other = PREFIX + "basic-other"
    vectors = {
        "a": vec(dim, 1.0, 0.1),
        "b": vec(dim, 1.0, 1.0),
        "c": vec(dim, 0.1, 1.0),
        "old": vec(dim, 1.0),
    }
    seed(
        store,
        scope,
        [
            ("a", {P.name: "alpha", P.summary: "first"}, vectors["a"]),
            ("b", {P.name: "beta"}, vectors["b"]),
            ("c", {P.name: "gamma", P.summary: "third"}, vectors["c"]),
            ("old", {P.name: "old one", P.summary: "replaced"}, vectors["old"]),
        ],
    )
    store.supersede(LABEL, scope, "c", "old", updated_by=AUTHOR)
    seed(store, other, [("x", {P.name: "outsider"}, vec(dim, 1.0))])
    return scope, vectors


def test_q76_ranked_hits_keys_scores_scope_and_active_only(
    store: GraphStore, dim: int, embed: dict[str, Any], reads: dict[str, Any]
) -> None:
    scope, vectors = _basic_scope(store, dim)
    q = vec(dim, 1.0)
    embed["vector"] = q
    index = vector_index_name(LABEL, P.embedding)

    hits = search_units(
        store, scope, text="find me", fields=[P.name, P.summary], index=index, top_k=2
    )

    assert embed["calls"] == [["find me"]]
    assert reads["calls"] == []
    assert ids(hits) == ["a", "b"]
    for hit in hits:
        assert set(hit) == {ID, SCORE, P.name, P.summary}
        assert isinstance(hit[ID], str)
        assert isinstance(hit[SCORE], float)
        assert hit[SCORE] == pytest.approx(cosine_score(q, vectors[hit[ID]]), abs=1e-4)
    assert hits[0][P.name] == "alpha"
    assert hits[0][P.summary] == "first"
    assert hits[1][P.name] == "beta"
    assert hits[1][P.summary] is None
    assert hits[0][SCORE] > hits[1][SCORE]


def test_q76_fewer_units_than_top_k_returns_all_active_best_first(
    store: GraphStore, dim: int, embed: dict[str, Any], reads: dict[str, Any]
) -> None:
    scope, _ = _basic_scope(store, dim)
    embed["vector"] = vec(dim, 1.0)

    hits = search_units(
        store, scope, text="all", index=vector_index_name(LABEL, P.embedding), top_k=10
    )

    assert ids(hits) == ["a", "b", "c"]
    assert_best_first(hits)
    for hit in hits:
        assert set(hit) == {ID, SCORE}
    assert reads["calls"] == []


def test_q76_field_absent_on_node_is_none(
    store: GraphStore, dim: int, embed: dict[str, Any]
) -> None:
    scope, _ = _basic_scope(store, dim)
    embed["vector"] = vec(dim, 1.0)

    hits = search_units(store, scope, text="t", fields=[P.type], top_k=3)

    assert ids(hits) == ["a", "b", "c"]
    assert all(hit[P.type] is None for hit in hits)


def test_q76_where_filter_widens_pool_past_nearer_non_matching(
    store: GraphStore, dim: int, embed: dict[str, Any], reads: dict[str, Any]
) -> None:
    scope = PREFIX + "where"
    q = vec(dim, 1.0)
    near = [(f"n-{i:02d}", {P.type: "skip"}, vec(dim, 1.0, 0.001 * (i + 1))) for i in range(40)]
    keep = [
        ("k-1", {P.type: "keep", P.name: "one"}, vec(dim, 1.0, 1.0)),
        ("k-2", {P.type: "keep", P.name: "two"}, vec(dim, 0.5, 1.0)),
        ("k-3", {P.type: "keep", P.name: "three"}, vec(dim, 0.1, 1.0)),
    ]
    seed(store, scope, near + keep)
    seed(store, PREFIX + "where-other", [("k-0", {P.type: "keep"}, vec(dim, 1.0))])
    embed["vector"] = q

    hits = search_units(store, scope, text="t", where={P.type: "keep"}, fields=[P.type], top_k=2)

    assert ids(hits) == ["k-1", "k-2"]
    assert all(hit[P.type] == "keep" for hit in hits)
    assert_best_first(hits)
    assert reads["calls"] == []

    every = search_units(store, scope, text="t", where={P.type: "keep"}, top_k=10)
    assert ids(every) == ["k-1", "k-2", "k-3"]


def test_q76_where_on_two_keys(store: GraphStore, dim: int, embed: dict[str, Any]) -> None:
    scope = PREFIX + "where2"
    seed(
        store,
        scope,
        [
            ("a", {P.type: "t1", P.name: "x"}, vec(dim, 1.0)),
            ("b", {P.type: "t1", P.name: "y"}, vec(dim, 1.0, 0.2)),
            ("c", {P.type: "t2", P.name: "y"}, vec(dim, 1.0, 0.1)),
        ],
    )
    embed["vector"] = vec(dim, 1.0)

    hits = search_units(store, scope, text="t", where={P.type: "t1", P.name: "y"}, top_k=5)

    assert ids(hits) == ["b"]


def test_q76_default_index_same_as_named_entity_embedding(
    store: GraphStore, dim: int, embed: dict[str, Any]
) -> None:
    scope, _ = _basic_scope(store, dim)
    embed["vector"] = vec(dim, 1.0, 0.3)
    fields = [P.name, P.summary]

    default = search_units(store, scope, text="t", fields=fields, top_k=3)
    named = search_units(
        store,
        scope,
        text="t",
        fields=fields,
        index=vector_index_name(LABEL, P.embedding),
        top_k=3,
    )

    assert ids(default) == ["a", "b", "c"]
    assert ids(default) == ids(named)
    for d, n in zip(default, named, strict=True):
        assert set(d) == set(n)
        assert d[P.name] == n[P.name]
        assert d[P.summary] == n[P.summary]
        assert d[SCORE] == pytest.approx(n[SCORE])


def test_q76_given_structural_index_is_used_as_is(
    store: GraphStore, probe: Probe, dim: int, embed: dict[str, Any]
) -> None:
    code_dim = probe.index_dimension(P.embedding_code)
    scope = PREFIX + "structural"
    # The text vectors rank a, b, c; the structural vectors rank c, b, a.
    seed(
        store,
        scope,
        [
            ("a", {}, vec(dim, 1.0, 0.1)),
            ("b", {}, vec(dim, 1.0, 1.0)),
            ("c", {}, vec(dim, 0.1, 1.0)),
        ],
    )
    written = write_vectors(
        get_driver(),
        LABEL,
        P.embedding_code,
        scope,
        {
            "a": vec(code_dim, 0.1, 1.0),
            "b": vec(code_dim, 1.0, 1.0),
            "c": vec(code_dim, 1.0, 0.1),
        },
        database=store.database,
    )
    assert written == 3
    embed["vector"] = vec(code_dim, 1.0)

    hits = search_units(
        store, scope, text="t", index=vector_index_name(LABEL, P.embedding_code), top_k=3
    )

    assert ids(hits) == ["c", "b", "a"]
    assert hits[0][SCORE] == pytest.approx(
        cosine_score(vec(code_dim, 1.0), vec(code_dim, 1.0, 0.1)), abs=1e-4
    )


def test_q76_embed_failure_returns_empty(
    store: GraphStore, dim: int, embed: dict[str, Any], reads: dict[str, Any]
) -> None:
    scope, _ = _basic_scope(store, dim)
    embed["error"] = RuntimeError("embedding provider down")

    assert search_units(store, scope, text="t", fields=[P.name], top_k=3) == []
    assert embed["calls"] == [["t"]]
    assert reads["calls"] == []


@pytest.mark.parametrize(
    ("where", "fields"),
    [({"qa_not_a_unit_property": 1}, ()), (None, ("qa_not_a_unit_property",))],
)
def test_q76_unknown_where_key_or_field_raises_before_embedding(
    store: GraphStore,
    embed: dict[str, Any],
    reads: dict[str, Any],
    where: dict[str, Any] | None,
    fields: tuple[str, ...],
) -> None:
    assert "qa_not_a_unit_property" not in UNIT_PROPS
    embed["vector"] = vec(DEFAULT_DIMENSION, 1.0)

    with pytest.raises(ValueError):
        search_units(store, PREFIX + "bad", text="t", where=where, fields=fields)

    assert embed["calls"] == []
    assert reads["calls"] == []


def test_q76_not_connected_raises_runtime_error(
    embed: dict[str, Any], reads: dict[str, Any]
) -> None:
    embed["vector"] = vec(DEFAULT_DIMENSION, 1.0)

    with pytest.raises(RuntimeError) as raised:
        search_units(GraphStore(), PREFIX + "offline", text="t", fields=[P.name])

    assert not isinstance(raised.value, NotImplementedError)
    assert reads["calls"] == []


# --- Q77: unranked bulk read ---------------------------------------------------------------------


def test_q77_calls_read_units_once_and_returns_rows_in_order(
    embed: dict[str, Any], reads: dict[str, Any]
) -> None:
    store = GraphStore()
    scope = PREFIX + "bulk"
    rows = [
        {P.id: "z", P.name: "last"},
        {P.id: "a", P.name: "first"},
        {P.id: "m", P.name: None},
    ]
    reads["rows"] = rows
    where = {P.type: "service"}

    result = search_units(store, scope, where=where, fields=[P.id, P.name], top_k=7)

    assert result == rows
    assert embed["calls"] == []
    assert len(reads["calls"]) == 1
    call = reads["calls"][0]
    assert call["store"] is store
    assert call["scope"] == scope
    assert call["label"] == LABEL
    assert list(call["fields"]) == [P.id, P.name]
    assert call["where"] == where
    assert call["limit"] == 7


def test_q77_defaults(embed: dict[str, Any], reads: dict[str, Any]) -> None:
    store = GraphStore()
    reads["rows"] = [{P.id: "u-1"}]

    result = search_units(store, PREFIX + "bulk-default")

    assert result == [{P.id: "u-1"}]
    assert embed["calls"] == []
    assert len(reads["calls"]) == 1
    call = reads["calls"][0]
    assert call["store"] is store
    assert call["label"] == LABEL
    assert list(call["fields"]) == []
    assert call["where"] is None
    assert call["limit"] == 10


def test_q77_strips_every_embedding_key(embed: dict[str, Any], reads: dict[str, Any]) -> None:
    extra = P.embedding + "_qa_extra"
    reads["rows"] = [
        {
            P.id: "u-1",
            P.name: "one",
            P.embedding: [0.1, 0.2],
            P.embedding_code: [0.3, 0.4],
            P.summary: "kept",
        },
        {P.id: "u-2", extra: [1.0], P.labels: ["a", "b"], P.level: 0},
        {P.id: "u-3"},
    ]

    result = search_units(GraphStore(), PREFIX + "bulk-strip", top_k=3)

    assert result == [
        {P.id: "u-1", P.name: "one", P.summary: "kept"},
        {P.id: "u-2", P.labels: ["a", "b"], P.level: 0},
        {P.id: "u-3"},
    ]
    assert embed["calls"] == []


# --- AC1 / AC7: source checks --------------------------------------------------------------------

EXACT = {
    "01N00",
    "01N01",
    "01N02",
    "AllNodesScan",
    "CALL dbms.components()",
    "CartesianProduct",
    "Cypher",
    "EXPLAIN ",
    "NEO4J_PASSWORD",
    "NEO4J_URI",
    "NEO4J_USER",
    "Neo.ClientError.Schema.IndexNotFound",
    "NodeByLabelScan",
    "SHOW CONSTRAINTS YIELD *",
    "SHOW INDEXES YIELD *",
    "SHOW INDEXES YIELD labelsOrTypes, properties",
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
    "neo4j.notifications",
    "neo4j:GraphDatabase.driver",
    "scope",
    "sequence",
    "shared",
    "similarity",
    "status_description",
    "superseded",
    "updated_at",
    "updated_by",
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


def _store_tree() -> ast.Module:
    source = Path(inspect.getfile(store_mod)).read_text(encoding="utf-8")
    return ast.parse(source)


def _search_units_node() -> ast.FunctionDef:
    found = [
        node
        for node in _store_tree().body
        if isinstance(node, ast.FunctionDef) and node.name == "search_units"
    ]
    assert len(found) == 1
    return found[0]


def _raises_not_implemented(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                return True
    return False


def test_ac1_no_refused_literal_inside_search_units() -> None:
    fn = _search_units_node()
    assert not _raises_not_implemented(fn), "search_units is still a stub"
    body = fn.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    literals: list[str] = []
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                literals.append(node.value)
    refused = [
        s for s in literals if s in EXACT or s.strip() in EXACT or any(w in s for w in CONTAINS)
    ]
    assert refused == []


def test_ac7_module_functions_and_classes_unchanged() -> None:
    fn = _search_units_node()
    assert not _raises_not_implemented(fn), "search_units is still a stub"
    top = {
        node.name
        for node in _store_tree().body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }
    assert top == {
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
