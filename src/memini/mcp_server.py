"""The memini MCP server: the tools an MCP client calls on a scope's graph.

Skeleton (SK-3): every tool is a stub; the MCP library and the tool registration are a later task.
"""

from __future__ import annotations

from typing import Any

from memini.infra import runtime
from memini.infra.graph import store

_STRUCTURAL_INDEX = "memoryunit_structural_embedding"


def main() -> None:
    """Start the MCP server with its tools registered; takes nothing and returns when it stops."""
    raise NotImplementedError


def memini_ask(
    question: str,
    scope: str | None = None,
    style: str = "chat",
    deep: bool = False,
    roles: bool = False,
) -> dict[str, Any]:
    """Answer ``question`` from the graph of ``scope`` in ``style`` and return the answer record."""
    raise NotImplementedError


def memini_delete(
    unit_id: str | None = None,
    where: dict[str, Any] | None = None,
    purge_scope: bool = False,
    hard: bool = False,
    scope: str | None = None,
) -> dict[str, int]:
    """Forget the units of ``scope`` selected by id, filter or purge and return the counts."""
    raise NotImplementedError


def memini_stats(scope: str | None = None) -> dict[str, Any]:
    """Return the census of the nodes and relations of ``scope``."""
    raise NotImplementedError


def memini_get_artifact(artifact_id: str, scope: str | None = None) -> dict[str, Any]:
    """Compose the artifact ``artifact_id`` of ``scope`` from its chunks and return it."""
    raise NotImplementedError


def memini_vector_search(  # noqa: PLR0917 - the MCP tool signature is fixed by the spec
    query_text: str,
    scope: str | None = None,
    where: dict[str, Any] | None = None,
    top_k: int = 10,
    structural: bool = False,
    domain: str | None = None,
    memory_type: str | None = None,
) -> list[dict[str, Any]]:
    """Search the units of ``scope`` nearest to ``query_text`` and return the ``top_k`` hits.

    A vector-only search: no LLM generation and no community retrieval. Takes the query
    text, the scope (``None`` resolves the default), the ``where`` filter, the hit count,
    ``structural`` (search the structural embedding index instead of the unit one) and the
    optional ``domain`` and ``memory_type`` added to a copy of ``where``. Returns the hits
    of the search unchanged; the store is closed afterwards, also when the search raises.
    """
    graph, resolved = runtime.open_store(guard=False, scope=scope)
    flt = where
    if domain is not None or memory_type is not None:
        flt = dict(where or {})
        if domain is not None:
            flt["domain"] = domain
        if memory_type is not None:
            flt["memory_type"] = memory_type
    try:
        if structural:
            hits = store.search_units(
                graph,
                resolved,
                text=query_text,
                where=flt,
                index=_STRUCTURAL_INDEX,
                top_k=top_k,
            )
        else:
            hits = store.search_units(graph, resolved, text=query_text, where=flt, top_k=top_k)
    finally:
        graph.close()
    return list(hits)


def memini_list_units(
    scope: str | None = None,
    where: dict[str, Any] | None = None,
    fields: list[str] | None = None,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """List up to ``limit`` units of ``scope`` matching ``where`` and return their ``fields``."""
    raise NotImplementedError
