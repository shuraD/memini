"""The LLM providers: one class per wire protocol, and the loader of the configured providers.

Skeleton (SK-3): every method is a stub; later tasks implement them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from memini.infra.runtime import setting

SECTION = "llm"
DEFAULT_LOCAL_MODEL = "llama3.2"
RESIDENT = -1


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
        """Send ``request`` as a chat completion and return the provider's reply.

        The model is ``request.model`` or the ``openai_model`` setting; a schema only turns on
        JSON mode. Returns the first choice's content with the served model and usage.
        """
        model = request.model or setting(SECTION, "openai_model", "MEMINI_OPENAI_MODEL", "")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": request.prompt}],
            "temperature": request.temperature,
        }
        if request.schema is not None:
            payload["response_format"] = {"type": "json_object"}
        raw = self.post("chat/completions", payload, timeout=request.timeout)
        return Reply(
            text=raw["choices"][0]["message"]["content"],
            model=raw.get("model") or model,
            usage=raw.get("usage") or {},
        )


class Gemini(Provider):
    """A provider speaking the Gemini protocol."""

    def generate(self, request: Request) -> Reply:
        """Send ``request`` as a Gemini content generation and return the reply.

        The model is ``request.model`` or the ``gemini_model`` setting; the ``gemini_api_key``
        setting must be non-empty (RuntimeError naming GEMINI_API_KEY before any post). A schema
        only turns on the JSON mime type. Returns the non-thought text parts joined in order.
        """
        key = setting(SECTION, "gemini_api_key", "GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError("the Gemini backend requires GEMINI_API_KEY")
        model = request.model or setting(SECTION, "gemini_model", "MEMINI_GEMINI_MODEL", "")
        config: dict[str, Any] = {"temperature": request.temperature}
        if request.schema is not None:
            config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "generationConfig": config,
        }
        path = f"models/{model}:generateContent?key={key}"
        raw = self.post(path, payload, timeout=request.timeout)
        parts = raw["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if part.get("thought") is not True)
        return Reply(
            text=text, model=raw.get("model") or model, usage=raw.get("usageMetadata") or {}
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` with the Gemini embedding endpoint and return one vector per text."""
        raise NotImplementedError


class Ollama(Provider):
    """A provider speaking the Ollama protocol."""

    def generate(self, request: Request) -> Reply:
        """Send ``request`` to the Ollama generate endpoint and return the reply.

        The model is ``request.model`` or the ``ollama_model`` setting (the default local model,
        kept loaded with keep_alive -1; other models use the ``keep_alive`` setting). Options carry
        the temperature and the ``num_ctx``/``num_predict`` settings; a schema is sent unchanged
        as ``format``. A non-empty ``error`` in the reply raises RuntimeError with its text.
        Returns the response text, the served model and the prompt/eval counts present.
        """
        default_model = setting(SECTION, "ollama_model", "MEMINI_OLLAMA_MODEL", DEFAULT_LOCAL_MODEL)
        model = request.model or default_model
        keep_alive: str | int = (
            RESIDENT
            if model == default_model
            else setting(SECTION, "keep_alive", "MEMINI_OLLAMA_KEEP_ALIVE", "5m")
        )
        payload: dict[str, Any] = {
            "model": model,
            "prompt": request.prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": request.temperature,
                "num_ctx": setting(SECTION, "num_ctx", "MEMINI_OLLAMA_NUM_CTX", 8192, int),
                "num_predict": setting(
                    SECTION, "num_predict", "MEMINI_OLLAMA_NUM_PREDICT", 4096, int
                ),
            },
        }
        if request.schema is not None:
            payload["format"] = request.schema
        raw = self.post("api/generate", payload, timeout=request.timeout)
        error = raw.get("error")
        if error:
            raise RuntimeError(f"Ollama error: {error}")
        usage: dict[str, Any] = {k: raw[k] for k in ("prompt_eval_count", "eval_count") if k in raw}
        return Reply(text=raw.get("response") or "", model=raw.get("model") or model, usage=usage)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed ``texts`` with the Ollama embedding endpoint and return one vector per text."""
        raise NotImplementedError


def load_providers(path: Path | None = None) -> list[Provider]:
    """Read the provider config at ``path`` (default config file) and return the providers."""
    raise NotImplementedError
