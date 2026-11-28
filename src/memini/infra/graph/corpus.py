"""The corpus side of the graph: artifacts, their chunks, links, unit reads and the vocabulary.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from memini.infra.graph.schema import load_schema
from memini.infra.graph.store import GraphStore

_LINK_KEYS = frozenset({"source", "target", "source_label", "target_label"})  # non-property keys
_LINK_BATCH = 1000  # rows per UNWIND query


def register_artifact(
    store: GraphStore,
    scope: str,
    artifact: Mapping[str, Any],
    chunk_ids: Sequence[str],
    *,
    updated_by: str,
    structure: Mapping[str, Any] | None = None,
) -> str:
    """Write ``artifact`` of ``scope`` linked to its ``chunk_ids`` and return the artifact id."""
    raise NotImplementedError


def compose_artifact(store: GraphStore, scope: str, artifact_id: str) -> dict[str, Any] | None:
    """Rebuild artifact ``artifact_id`` of ``scope`` from its chunks; return it or None."""
    raise NotImplementedError


def select_artifacts(
    store: GraphStore,
    scope: str,
    *,
    only: Sequence[str] = (),
    force: bool = False,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Return the artifacts of ``scope`` still to process, filtered by ``only`` and ``limit``."""
    raise NotImplementedError


def _fold_links(
    rows: Sequence[Mapping[str, Any]], default_label: str
) -> dict[tuple[str, Any, str, Any], dict[str, Any]]:
    """Fold ``rows`` by (source label, source, target label, target); return each one's props.

    A later row's property value wins over an earlier one for the same key; a missing
    endpoint label is ``default_label``.
    """
    folded: dict[tuple[str, Any, str, Any], dict[str, Any]] = {}
    for row in rows:
        props = {k: v for k, v in row.items() if k not in _LINK_KEYS}
        key = (
            str(row.get("source_label") or default_label),
            row["source"],
            str(row.get("target_label") or default_label),
            row["target"],
        )
        folded.setdefault(key, {}).update(props)
    return folded


def write_links(store: GraphStore, scope: str, rel: str, rows: Sequence[Mapping[str, Any]]) -> int:
    """Merge the ``rel`` relations described by ``rows`` between nodes of ``scope``; return count.

    Endpoints are matched by (scope, id) under their label (default the unit label) and never
    created; a row with a missing endpoint is skipped. Rows of the same endpoints fold into one
    relation (later values win). Writes go in UNWIND batches of at most 1000 rows.
    ValueError for a ``rel`` or an endpoint label that is not in the schema.
    """
    schema = load_schema()
    if rel not in schema.relationships:
        raise ValueError(f"unknown relationship type {rel!r}")
    if not rows:
        return 0
    names = schema.names
    p = names.properties
    folded = _fold_links(rows, names.labels.entity)
    pairs = sorted({(sl, tl) for sl, _, tl, _ in folded})
    # every endpoint label is checked (ValueError) before any write; all give the same driver
    drivers = {store._checked(label)[0] for pair in pairs for label in pair}
    (driver,) = drivers
    items = [
        {"pair": pairs.index((sl, tl)), "s": s, "t": t, "props": props}
        for (sl, s, tl, t), props in folded.items()
    ]
    written = 0
    for start in range(0, len(items), _LINK_BATCH):
        batch = items[start : start + _LINK_BATCH]
        used = sorted({item["pair"] for item in batch})
        branches = " UNION ".join(
            f"WITH row WHERE row.pair = {i} "
            f"MATCH (a:`{pairs[i][0]}` {{`{p.scope}`: $part, `{p.id}`: row.s}}) "
            f"MATCH (b:`{pairs[i][1]}` {{`{p.scope}`: $part, `{p.id}`: row.t}}) "
            f"MERGE (a)-[r:`{rel}`]->(b) SET r += row.props RETURN 1 AS one"
            for i in used
        )
        records, _, _ = driver.execute_query(
            f"UNWIND $rows AS row CALL (row) {{ {branches} }} RETURN count(one) AS written",
            {"rows": batch, "part": scope},
            database_=store.database,
        )
        written += int(records[0]["written"])
    return written


def read_units(
    store: GraphStore,
    scope: str,
    label: str,
    fields: Sequence[str],
    *,
    where: Mapping[str, Any] | None = None,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Read the ``fields`` of the ``label`` nodes of ``scope`` matching ``where``; return rows."""
    raise NotImplementedError


def vocabulary(store: GraphStore, scope: str) -> dict[str, list[str]]:
    """Return the vocabulary of ``scope``: each kind of name mapped to its known values."""
    raise NotImplementedError


def project_scope(
    store: GraphStore,
    *,
    scope: str | None = None,
    project: str | None = None,
    updated_by: str = "gateway",
) -> str:
    """Resolve the scope of ``project`` (or the given ``scope``), registering it; return it.

    The scope is ``scope`` when it is a non-empty string, else ``project``. When ``project``
    is given, its Project node is merged on (scope, name) and stamped with ``updated_by`` and
    a database datetime, so a repeat call adds no second node. ValueError, before any
    database call, when neither ``scope`` nor ``project`` is a non-empty string.
    """
    given_scope = scope if scope and scope.strip() else None
    given_project = project if project and project.strip() else None
    resolved = given_scope or given_project
    if resolved is None:
        raise ValueError("project_scope needs a non-empty scope or project")
    if given_project is None:
        return resolved
    label = load_schema().names.labels.project
    driver, _, names = store._checked(label)
    p = names.properties
    driver.execute_query(
        f"MERGE (n:`{label}` {{`{p.scope}`: $part, `{p.name}`: $proj}}) "
        f"SET n.`{p.updated_by}` = $author, n.`{p.updated_at}` = datetime()",
        {"part": resolved, "proj": given_project, "author": updated_by},
        database_=store.database,
    )
    return resolved
