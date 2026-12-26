"""Centralized sentence-transformers embedding model loader and inference helpers.

Stateless inference layer: receives prepared text and returns validated float vectors.
Owns no database credentials, canonical models, or authentication logic.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMENSIONS = 384
DEFAULT_MODEL_CACHE_DIR = "/models"
# Recommended BGE instruction prefix for short queries when encoding queries in later steps.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

MAX_BATCH_SIZE = 64
MAX_TEXT_LENGTH = 8192


class EmbeddingModelUnavailableError(RuntimeError):
    """Raised when the configured embedding model is not loaded or unavailable."""


class EmbeddingInferenceError(RuntimeError):
    """Raised when embedding inference fails or produces invalid vectors."""


class EmbeddingService:
    """Manages lifecycle, configuration, and validated inference for a single embedding model."""

    def __init__(
        self,
        *,
        model_name: str | None = None,
        dimensions: int | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = (
            model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        ).strip()
        raw_dims = dimensions if dimensions is not None else os.getenv(
            "EMBEDDING_DIMENSIONS", str(DEFAULT_EMBEDDING_DIMENSIONS)
        )
        try:
            self.dimensions = int(raw_dims)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"EMBEDDING_DIMENSIONS must be a positive integer, got {raw_dims!r}.") from exc
        if self.dimensions <= 0:
            raise ValueError(f"EMBEDDING_DIMENSIONS must be > 0, got {self.dimensions}.")

        self.cache_dir = (
            cache_dir or os.getenv("MODEL_CACHE_DIR", DEFAULT_MODEL_CACHE_DIR)
        ).strip()
        self.device = "cpu"
        self._model: Any = None
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _select_device(self) -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def load(self) -> None:
        """Load the configured SentenceTransformer model once into memory."""
        if self._model is not None:
            return
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            os.environ.setdefault("HF_HOME", self.cache_dir)
            from sentence_transformers import SentenceTransformer

            self.device = self._select_device()
            logger.info(
                "Loading embedding model '%s' on device='%s' (cache_dir='%s')",
                self.model_name,
                self.device,
                self.cache_dir,
            )
            model = SentenceTransformer(
                self.model_name,
                cache_folder=self.cache_dir,
                device=self.device,
            )
            actual_dims = model.get_sentence_embedding_dimension()
            if actual_dims != self.dimensions:
                raise EmbeddingInferenceError(
                    f"Loaded model '{self.model_name}' produces {actual_dims}-dimensional vectors, "
                    f"expected {self.dimensions}."
                )
            self._model = model
            self._load_error = None
            logger.info(
                "Embedding model '%s' ready (dimensions=%d, device='%s').",
                self.model_name,
                self.dimensions,
                self.device,
            )
        except Exception as exc:
            self._model = None
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "Failed to load embedding model '%s': %s",
                self.model_name,
                self._load_error,
            )

    def _validate_vectors(self, raw_vectors: Any, expected_count: int) -> list[list[float]]:
        if hasattr(raw_vectors, "tolist"):
            raw_vectors = raw_vectors.tolist()
        if not isinstance(raw_vectors, list) or len(raw_vectors) != expected_count:
            raise EmbeddingInferenceError(
                f"Embedding output count mismatch: expected {expected_count} vector(s)."
            )

        validated: list[list[float]] = []
        for idx, vec in enumerate(raw_vectors):
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            if not isinstance(vec, list) or len(vec) != self.dimensions:
                actual = len(vec) if isinstance(vec, list) else type(vec).__name__
                raise EmbeddingInferenceError(
                    f"Embedding vector at index {idx} has invalid dimension: "
                    f"expected {self.dimensions}, got {actual}."
                )
            clean_vec: list[float] = []
            for j, value in enumerate(vec):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingInferenceError(
                        f"Embedding vector at index {idx}, position {j} is not numeric."
                    )
                fval = float(value)
                if not math.isfinite(fval):
                    raise EmbeddingInferenceError(
                        f"Embedding vector at index {idx}, position {j} is non-finite ({value!r})."
                    )
                clean_vec.append(fval)
            validated.append(clean_vec)
        return validated

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        """Encode prepared texts into normalized, validated float vectors."""
        if self._model is None:
            raise EmbeddingModelUnavailableError(
                self._load_error or f"Embedding model '{self.model_name}' is not loaded."
            )

        prepared = [
            f"{BGE_QUERY_INSTRUCTION}{text}" if is_query else text
            for text in texts
        ]
        try:
            raw_vectors = self._model.encode(
                prepared,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.error("Embedding inference failed (%s).", type(exc).__name__)
            raise EmbeddingInferenceError(f"Embedding inference failed: {exc}") from exc

        return self._validate_vectors(raw_vectors, expected_count=len(texts))

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "model": self.model_name,
            "dimensions": self.dimensions,
            "device": self.device,
            "error": self._load_error,
        }


embedding_service = EmbeddingService()
