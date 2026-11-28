"""Hidden acceptance tests for baseline-18-01: MCP vector search tool (card line Q76).

The callees open_store and search_units are still stubs; they are faked through their
frozen skeleton signatures. The flow's real end-to-end run is baseline-18-E2E.
"""

from __future__ import annotations

from typing import Any

import pytest

from memini import mcp_server
from memini.infra import runtime
from memini.infra.graph import store as graph_store
from memini.infra.llm import client as llm_client


class FakeStore:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _install(monkeypatch: pytest.MonkeyPatch, hits: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"open": [], "search": [], "store": FakeStore()}

    def fake_open_store(
        *, guard: bool, scope: str | None = None, project: str | None = None
    ) -> tuple[Any, str]:
        record["open"].append({"guard": guard, "scope": scope, "project": project})
        return record["store"], "resolved-scope"

    def fake_search_units(
        store: Any,
        scope: str,
        *,
        text: str | None = None,
        where: Any = None,
        fields: Any = (),
        index: str | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        record["search"].append(
            {
                "store": store,
                "scope": scope,
                "text": text,
                "where": where,
                "fields": tuple(fields),
                "index": index,
                "top_k": top_k,
            }
        )
        if isinstance(hits, Exception):
            raise hits
        return hits

    monkeypatch.setattr(runtime, "open_store", fake_open_store)
    monkeypatch.setattr(graph_store, "search_units", fake_search_units)
    return record


HITS = [
    {"id": "u1", "text": "first unit", "score": 0.91},
    {"id": "u2", "text": "second unit", "score": 0.75},
]


def test_q76_passes_query_scope_filter_and_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: vector-only search returns the hits of search_units for the resolved scope.
    record = _install(monkeypatch, [dict(h) for h in HITS])
    result = mcp_server.memini_vector_search("q", scope="s", where={"k": "v"}, top_k=3)
    assert result == HITS
    assert len(record["open"]) == 1
    assert record["open"][0]["scope"] == "s"
    assert len(record["search"]) == 1
    call = record["search"][0]
    assert call["store"] is record["store"]
    assert call["scope"] == "resolved-scope"
    assert call["text"] == "q"
    assert call["where"] == {"k": "v"}
    assert call["top_k"] == 3
    assert call["fields"] == ()
    assert call["index"] is None


def test_q76_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: defaults are no scope, no filter and top_k 10.
    record = _install(monkeypatch, [dict(h) for h in HITS])
    result = mcp_server.memini_vector_search("only text")
    assert result == HITS
    assert record["open"][0]["scope"] is None
    call = record["search"][0]
    assert call["text"] == "only text"
    assert call["where"] is None
    assert call["top_k"] == 10


def test_q76_structural_index(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: structural=True searches memoryunit_structural_embedding.
    record = _install(monkeypatch, [dict(h) for h in HITS])
    result = mcp_server.memini_vector_search("q", scope="s", structural=True)
    assert result == HITS
    assert len(record["search"]) == 1
    call = record["search"][0]
    assert call["index"] == "memoryunit_structural_embedding"
    assert call["fields"] == ()
    assert call["text"] == "q"
    assert call["scope"] == "resolved-scope"


def test_q76_domain_and_memory_type_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: domain and memory_type are added to the where filter without mutating it.
    record = _install(monkeypatch, [dict(h) for h in HITS])
    where = {"k": "v"}
    result = mcp_server.memini_vector_search(
        "q", scope="s", where=where, domain="d", memory_type="fact"
    )
    assert result == HITS
    assert record["search"][0]["where"] == {"k": "v", "domain": "d", "memory_type": "fact"}
    assert where == {"k": "v"}
    mcp_server.memini_vector_search("q", scope="s", domain="d")
    assert record["search"][1]["where"] == {"domain": "d"}


def test_q76_no_llm_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: a vector-only search without LLM generation.
    _install(monkeypatch, [dict(h) for h in HITS])

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM generation must not be called by a vector search")

    monkeypatch.setattr(llm_client, "generate", refuse)
    monkeypatch.setattr(llm_client.ProviderChain, "generate", refuse)
    assert mcp_server.memini_vector_search("q", scope="s") == HITS


def test_q76_closes_store(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: the store is closed after the search.
    record = _install(monkeypatch, [dict(h) for h in HITS])
    mcp_server.memini_vector_search("q", scope="s")
    assert record["store"].closed == 1


def test_q76_closes_store_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76: a search error propagates unchanged and the store is still closed.
    error = RuntimeError("search failed")
    record = _install(monkeypatch, error)
    with pytest.raises(RuntimeError) as caught:
        mcp_server.memini_vector_search("q", scope="s")
    assert caught.value is error
    assert record["store"].closed == 1


def test_q76_done_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    # Q76 done: the tool returns the (empty) hit list instead of raising NotImplementedError.
    _install(monkeypatch, [])
    assert mcp_server.memini_vector_search("q") == []
