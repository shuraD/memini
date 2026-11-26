"""The LLM providers: one class per wire protocol, and the loader of the configured providers.

Skeleton (SK-3): every method is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Request:
    """One generation request sent to a provider."""

    prompt: str
    model: str | None = None
    schema: dict[str, Any] | None = None
    temperature: float = 0.0
    timeout: float | None = None
    tag: str = ""


@dataclass(frozen=True)
class Reply:
    """One provider's reply to a generation request."""

    text: str
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


class Provider:
    """A configured LLM endpoint reached over HTTP."""

    def post(
        self, path: str, payload: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        """POST ``payload`` as JSON to ``path`` of the endpoint and return the decoded reply."""
        raise NotImplementedError


class OpenAICompatible(Provider):
    """A provider speaking the OpenAI-compatible chat protocol."""

    def generate(self, request: Request) -> Reply:
        """Send ``request`` as a chat completion and return the provider's reply."""
        raise NotImplementedError


class Gemini(Provider):
    """A provider speaking the Gemini protocol."""

    def generate(self, request: Request) -> Reply:
        """Send ``request`` as a Gemini content generation and return the reply."""
        raise NotImplementedError

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` with the Gemini embedding endpoint and return one vector per text."""
        raise NotImplementedError


class Ollama(Provider):
    """A provider speaking the Ollama protocol."""

    def generate(self, request: Request) -> Reply:
        """Send ``request`` to the Ollama generate endpoint and return the reply."""
        raise NotImplementedError

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` with the Ollama embedding endpoint and return one vector per text."""
        raise NotImplementedError


def load_providers(path: Path | None = None) -> list[Provider]:
    """Read the provider config at ``path`` (default config file) and return the providers."""
    raise NotImplementedError
