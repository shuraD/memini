"""The LLM client: generation over the provider chain, the reply cache and the embeddings.

Skeleton (SK-3): every function is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from memini.infra.llm.providers import Reply, Request

T = TypeVar("T")


def generate(
    prompt: str,
    *,
    model: str | None = None,
    tag: str = "",
    schema: dict[str, Any] | None = None,
    temperature: float = 0.0,
    timeout: float | None = None,
) -> Reply:
    """Generate a reply to ``prompt`` through the provider chain and return it."""
    raise NotImplementedError


async def in_worker(call: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:  # noqa: UP047 - the row names T
    """Run ``call(*args, **kwargs)`` in a worker thread and return its result."""
    raise NotImplementedError


def cache_lookup(table: str, keys: Sequence[str]) -> dict[str, Any]:
    """Look up ``keys`` in the cache ``table`` and return the values found by key."""
    raise NotImplementedError


def cache_store(table: str, values: Mapping[str, Any]) -> None:
    """Store ``values`` by key in the cache ``table``; returns nothing."""
    raise NotImplementedError


def cache_clear(table: str, *, path: Path | None = None) -> None:
    """Empty the cache ``table`` (in the cache file at ``path``); returns nothing."""
    raise NotImplementedError


class ProviderChain:
    """The configured providers, tried in order until one replies."""

    def generate(self, request: Request) -> Reply:
        """Send ``request`` to each provider in turn and return the first reply."""
        raise NotImplementedError


def classify_error(error: Exception) -> str:
    """Classify a provider ``error`` and return its error kind."""
    raise NotImplementedError


def embed_whole(
    texts: Sequence[str], *, batch: int = 100, fail_open: bool = False
) -> list[list[float] | None]:
    """Embed ``texts`` in batches; return one vector per text (None for a failure if fail-open)."""
    raise NotImplementedError


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed ``texts`` with the configured embedding provider and return one vector per text."""
    raise NotImplementedError


def embedding_dimension() -> int:
    """Return the dimension of the configured embedding model's vectors."""
    raise NotImplementedError
