"""Acceptance tests for baseline-18-01 (card line Q76): memini_vector_search.

open_store (baseline-02-02) and search_units (baseline-14-02) are other tickets' code that is
not built yet, so fakes stand in for them through monkeypatch on the module attributes.
"""

from __future__ import annotations

from typing import Any

import pytest

from memini import mcp_server
from memini.infra import runtime
from memini.infra.graph import store
from memini.infra.llm import client

HITS = [
    {"id": "u1", "text": "first", "score": 0.9},
    {"id": "u2", "text": "second", "score": 0.5},
]


class FakeStore:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class Recorder:
    def __init__(self, hits: list[dict[str, Any]] | None = None, error: Exception | None = None):
        self.store = FakeStore()
        self.open_calls: list[dict[str, Any]] = []
        self.search_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.hits = HITS if hits is None else hits
        self.error = error

    def open_store(self, *args: Any, **kwargs: Any) -> tuple[FakeStore, str]:
        assert args == ()
        self.open_calls.append(dict(kwargs))
        return self.store, "resolved-scope"

    def search_units(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.search_calls.append((args, dict(kwargs)))
        if self.error is not None:
            raise self.error
        return self.hits


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    return _install(monkeypatch, Recorder())


def _install(monkeypatch: pytest.MonkeyPatch, r: Recorder) -> Recorder:
    monkeypatch.setattr(runtime, "open_store", r.open_store)
    monkeypatch.setattr(store, "search_units", r.search_units)
    return r


def _search_kwargs(r: Recorder) -> dict[str, Any]:
    assert len(r.search_calls) == 1
    args, kwargs = r.search_calls[0]
    assert len(args) >= 1
    assert args[0] is r.store
    # the resolved scope is the second positional argument (or the keyword scope)
    if len(args) >= 2:
        assert args[1] == "resolved-scope"
        assert len(args) == 2
    else:
        assert kwargs.pop("scope") == "resolved-scope"
    return kwargs


def test_full_call_passes_scope_where_top_k_and_returns_hits(rec: Recorder) -> None:
    result = mcp_server.memini_vector_search("q", scope="s", where={"k": "v"}, top_k=3)

    assert len(rec.open_calls) == 1
    assert rec.open_calls[0]["scope"] == "s"
    assert isinstance(rec.open_calls[0]["guard"], bool)
    kwargs = _search_kwargs(rec)
    assert kwargs.get("text") == "q"
    assert kwargs.get("where") == {"k": "v"}
    assert kwargs.get("top_k") == 3
    assert "fields" not in kwargs or tuple(kwargs["fields"]) == ()
    assert kwargs.get("index") is None
    assert isinstance(result, list)
    assert result == HITS
    assert [h["id"] for h in result] == ["u1", "u2"]
    assert result[0] is HITS[0] and result[1] is HITS[1]


def test_query_only_defaults(rec: Recorder) -> None:
    result = mcp_server.memini_vector_search("only text")

    assert len(rec.open_calls) == 1
    assert rec.open_calls[0].get("scope") is None
    kwargs = _search_kwargs(rec)
    assert kwargs.get("text") == "only text"
    assert kwargs.get("where") is None
    assert kwargs.get("top_k", 10) == 10
    assert kwargs.get("index") is None
    assert result == HITS


def test_structural_uses_structural_index(rec: Recorder) -> None:
    result = mcp_server.memini_vector_search("q", scope="s", structural=True)

    kwargs = _search_kwargs(rec)
    assert kwargs.get("index") == "memoryunit_structural_embedding"
    assert "fields" not in kwargs or tuple(kwargs["fields"]) == ()
    assert kwargs.get("text") == "q"
    assert result == HITS


def test_structural_false_leaves_index_default(rec: Recorder) -> None:
    mcp_server.memini_vector_search("q", structural=False)

    kwargs = _search_kwargs(rec)
    assert kwargs.get("index") is None


def test_domain_and_memory_type_extend_where_without_mutating(rec: Recorder) -> None:
    where = {"k": "v"}
    mcp_server.memini_vector_search("q", where=where, domain="d", memory_type="fact")

    kwargs = _search_kwargs(rec)
    assert kwargs.get("where") == {"k": "v", "domain": "d", "memory_type": "fact"}
    assert where == {"k": "v"}


def test_only_domain_gives_domain_filter(rec: Recorder) -> None:
    mcp_server.memini_vector_search("q", domain="d")

    kwargs = _search_kwargs(rec)
    assert kwargs.get("where") == {"domain": "d"}


def test_only_memory_type_gives_memory_type_filter(rec: Recorder) -> None:
    mcp_server.memini_vector_search("q", memory_type="fact")

    kwargs = _search_kwargs(rec)
    assert kwargs.get("where") == {"memory_type": "fact"}


def test_no_llm_generation_is_called(rec: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LLM generation must not be called")

    monkeypatch.setattr(client, "generate", boom)
    monkeypatch.setattr(client.ProviderChain, "generate", boom)

    result = mcp_server.memini_vector_search("q", scope="s")
    assert result == HITS


def test_store_closed_once_after_search(rec: Recorder) -> None:
    mcp_server.memini_vector_search("q", scope="s")
    assert rec.store.closed == 1


def test_error_propagates_and_store_still_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    err = RuntimeError("search failed")
    r = _install(monkeypatch, Recorder(error=err))

    with pytest.raises(RuntimeError) as info:
        mcp_server.memini_vector_search("q", scope="s")

    assert info.value is err
    assert r.store.closed == 1


def test_empty_hits_return_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _install(monkeypatch, Recorder(hits=[]))

    result = mcp_server.memini_vector_search("q", scope="s")
    assert result == []
    assert isinstance(result, list)
    assert r.store.closed == 1


def test_done_no_not_implemented(rec: Recorder) -> None:
    try:
        result = mcp_server.memini_vector_search(
            "q", scope="s", where={"a": 1}, top_k=5, structural=True, domain="d"
        )
    except NotImplementedError:  # pragma: no cover - the failure we expect before the build
        pytest.fail("memini_vector_search still raises NotImplementedError")
    kwargs = _search_kwargs(rec)
    assert kwargs.get("where") == {"a": 1, "domain": "d"}
    assert kwargs.get("index") == "memoryunit_structural_embedding"
    assert kwargs.get("top_k") == 5
    assert result == HITS
    assert rec.store.closed == 1
