"""Local Ollama embeddings using the BGE-M3 model."""

from __future__ import annotations

import ipaddress
import math
import time
from urllib.parse import urlsplit

import httpx

from app.config import settings


MODEL = "bge-m3"
MAX_BATCH_SIZE = 32
_MAX_ATTEMPTS = 3
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """Raised when Ollama cannot return valid embeddings."""


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed text inputs locally with Ollama, preserving their order."""
    if not texts:
        return []
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("All embedding inputs must be strings.")

    url = _embedding_url()
    embeddings: list[list[float]] = []
    with httpx.Client(timeout=settings.ollama.timeout, trust_env=False) as client:
        for start in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[start : start + MAX_BATCH_SIZE]
            embeddings.extend(_embed_batch(client, url, batch))
    return embeddings


def embed_query(text: str) -> list[float]:
    """Embed one query with the same local model and configuration."""
    embeddings = embed_texts([text])
    return embeddings[0]


def _embedding_url() -> str:
    """Return Ollama's local embedding endpoint, rejecting remote hosts."""
    base_url = settings.ollama.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise EmbeddingError("OLLAMA_BASE_URL must be a valid local HTTP URL.")
    hostname = parsed.hostname.lower()
    is_local = hostname == "localhost" or hostname.endswith(".localhost")
    if not is_local:
        try:
            is_local = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_local = False
    if not is_local:
        raise EmbeddingError(
            "Embeddings are restricted to a local Ollama endpoint."
        )
    return f"{base_url}/api/embed"


def _embed_batch(
    client: httpx.Client, url: str, texts: list[str]
) -> list[list[float]]:
    """Request one batch and retry only transient Ollama failures."""
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = client.post(
                url,
                json={"model": MODEL, "input": texts},
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise EmbeddingError("Ollama returned an invalid embeddings response.")
            vectors = payload.get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise EmbeddingError(
                    "Ollama returned a different number of embeddings "
                    "than input texts."
                )
            if any(
                not isinstance(vector, list)
                or not vector
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in vector
                )
                for vector in vectors
            ):
                raise EmbeddingError("Ollama returned an invalid embedding vector.")
            return [[float(value) for value in vector] for vector in vectors]
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in _RETRYABLE_STATUSES:
                raise EmbeddingError(
                    f"Ollama embeddings failed with HTTP "
                    f"{exc.response.status_code}: {exc.response.text[:300]}"
                ) from exc
            if attempt == _MAX_ATTEMPTS - 1:
                raise EmbeddingError(
                    f"Ollama embeddings failed with HTTP "
                    f"{exc.response.status_code} after {_MAX_ATTEMPTS} attempts."
                ) from exc
        except httpx.RequestError as exc:
            if attempt == _MAX_ATTEMPTS - 1:
                raise EmbeddingError(
                    f"Could not reach local Ollama at {url} after "
                    f"{_MAX_ATTEMPTS} attempts: {exc}"
                ) from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise EmbeddingError(
                "Ollama returned an invalid embeddings response."
            ) from exc

        time.sleep(min(0.5 * (2**attempt), 2.0))

    raise EmbeddingError("Ollama embeddings failed unexpectedly.")
