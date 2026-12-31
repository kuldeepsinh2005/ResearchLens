"""Dedicated HTTP client for generating validated text embeddings via FastAPI NLP service."""

from __future__ import annotations

import logging
import math
from typing import Any

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)

EXPECTED_EMBEDDING_DIMENSIONS = 384
DEFAULT_EMBEDDING_CONNECT_TIMEOUT = 3.0
DEFAULT_EMBEDDING_READ_TIMEOUT = 30.0
DEFAULT_SYNC_EMBEDDING_READ_TIMEOUT = 5.0
MAX_EMBEDDING_BATCH_SIZE = 64


class EmbeddingClientError(RuntimeError):
    """Application-level error raised when embedding generation or validation fails."""

    def __init__(self, message: str, *, code: str = "embedding_error", status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _get_nlp_base_url() -> str:
    base = getattr(settings, "NLP_SERVICE_URL", "http://nlp:8001") or "http://nlp:8001"
    return str(base).rstrip("/")


def _validate_embeddings_payload(
    data: Any,
    *,
    expected_count: int,
    expected_dimensions: int,
    expected_model: str | None = None,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise EmbeddingClientError(
            "Embedding service returned a malformed response (expected JSON object).",
            code="malformed_response",
        )

    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        raise EmbeddingClientError(
            "Embedding service response missing valid 'model' string.",
            code="malformed_response",
        )
    if expected_model and model.strip() != expected_model:
        raise EmbeddingClientError(
            f"Embedding model mismatch: expected '{expected_model}', got '{model}'.",
            code="model_mismatch",
        )

    dimensions = data.get("dimensions")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise EmbeddingClientError(
            "Embedding service response missing valid integer 'dimensions'.",
            code="malformed_response",
        )
    if dimensions != expected_dimensions:
        raise EmbeddingClientError(
            f"Embedding dimensions mismatch: expected {expected_dimensions}, got {dimensions}.",
            code="dimension_mismatch",
        )

    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list):
        raise EmbeddingClientError(
            "Embedding service response missing 'embeddings' list.",
            code="malformed_response",
        )
    if len(embeddings) != expected_count:
        raise EmbeddingClientError(
            f"Embedding count mismatch: sent {expected_count} text(s), received {len(embeddings)} vector(s).",
            code="count_mismatch",
        )

    validated_vectors: list[list[float]] = []
    for idx, vec in enumerate(embeddings):
        if not isinstance(vec, list):
            raise EmbeddingClientError(
                f"Embedding vector at index {idx} is not a list.",
                code="malformed_response",
            )
        if len(vec) != expected_dimensions:
            raise EmbeddingClientError(
                f"Embedding vector at index {idx} has {len(vec)} dimensions; expected {expected_dimensions}.",
                code="dimension_mismatch",
            )
        clean_vec: list[float] = []
        for pos, value in enumerate(vec):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingClientError(
                    f"Embedding vector at index {idx}, position {pos} contains a non-numeric value.",
                    code="invalid_value",
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise EmbeddingClientError(
                    f"Embedding vector at index {idx}, position {pos} contains a non-finite value.",
                    code="non_finite_value",
                )
            clean_vec.append(fval)
        validated_vectors.append(clean_vec)

    return {
        "model": model.strip(),
        "dimensions": dimensions,
        "embeddings": validated_vectors,
    }


def generate_embeddings(
    texts: list[str],
    *,
    expected_dimensions: int = EXPECTED_EMBEDDING_DIMENSIONS,
    expected_model: str | None = None,
    is_query: bool = False,
    connect_timeout: float = DEFAULT_EMBEDDING_CONNECT_TIMEOUT,
    read_timeout: float = DEFAULT_EMBEDDING_READ_TIMEOUT,
) -> dict[str, Any]:
    """Request single or batch text embeddings from FastAPI with strict validation.

    Never call this inside model save() methods or while holding DB transactions open.
    """
    if not isinstance(texts, list) or not texts:
        raise EmbeddingClientError(
            "texts must be a non-empty list of strings.",
            code="invalid_input",
        )
    if len(texts) > MAX_EMBEDDING_BATCH_SIZE:
        raise EmbeddingClientError(
            f"Batch size {len(texts)} exceeds maximum allowed ({MAX_EMBEDDING_BATCH_SIZE}).",
            code="invalid_input",
        )

    cleaned_texts: list[str] = []
    for idx, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingClientError(
                f"texts[{idx}] must be a non-empty string.",
                code="invalid_input",
            )
        cleaned_texts.append(text.strip())

    url = f"{_get_nlp_base_url()}/nlp/embeddings/generate/"
    timeout = httpx.Timeout(
        connect=connect_timeout,
        read=read_timeout,
        write=connect_timeout,
        pool=connect_timeout,
    )

    request_payload: dict[str, Any] = {"texts": cleaned_texts}
    if is_query:
        request_payload["is_query"] = True

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, json=request_payload)
            response.raise_for_status()
            data = response.json()
    except httpx.TimeoutException as exc:
        logger.warning("Embedding service request timed out: %s", type(exc).__name__)
        raise EmbeddingClientError(
            "Embedding service request timed out.",
            code="timeout",
        ) from exc
    except httpx.RequestError as exc:
        logger.warning("Embedding service connection error: %s", type(exc).__name__)
        raise EmbeddingClientError(
            "Embedding service is unreachable.",
            code="connection_error",
        ) from exc
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        logger.warning("Embedding service returned HTTP %s.", status_code)
        raise EmbeddingClientError(
            f"Embedding service returned HTTP {status_code}.",
            code="http_error",
            status_code=status_code,
        ) from exc
    except ValueError as exc:
        logger.warning("Embedding service returned invalid JSON.")
        raise EmbeddingClientError(
            "Embedding service returned invalid JSON.",
            code="invalid_json",
        ) from exc

    return _validate_embeddings_payload(
        data,
        expected_count=len(cleaned_texts),
        expected_dimensions=expected_dimensions,
        expected_model=expected_model,
    )
