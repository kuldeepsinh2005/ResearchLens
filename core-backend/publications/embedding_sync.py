"""Automatic, transaction-aware embedding synchronization for canonical records.

Reuses Step 1 text builders, hashing, embedding client, and models.
Never executes HTTP requests inside open database transactions or model save() methods.
All failures are logged and isolated so canonical writes always succeed.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from django.conf import settings
from django.db import transaction

from config.env_validation import validate_float_value
from faculty.models import FacultyProfile

from .embedding_client import (
    DEFAULT_EMBEDDING_CONNECT_TIMEOUT,
    DEFAULT_SYNC_EMBEDDING_READ_TIMEOUT,
    EXPECTED_EMBEDDING_DIMENSIONS,
    EmbeddingClientError,
    generate_embeddings,
)
from .embedding_text import (
    build_faculty_embedding_text,
    build_publication_embedding_text,
    compute_content_hash,
)
from .models import (
    EMBEDDING_DIMENSIONS,
    FacultyEmbedding,
    Publication,
    PublicationEmbedding,
)

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

PUBLICATION_EMBEDDING_FIELDS = frozenset({"title", "abstract", "keywords", "venue_name"})
FACULTY_EMBEDDING_FIELDS = frozenset(
    {"full_name", "designation", "qualifications", "research_interests"}
)


def _get_configured_model() -> str:
    value = getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    if not isinstance(value, str) or not value.strip():
        return DEFAULT_EMBEDDING_MODEL
    return value.strip()


def _get_configured_dimensions() -> int:
    value = getattr(settings, "EMBEDDING_DIMENSIONS", EXPECTED_EMBEDDING_DIMENSIONS)
    if isinstance(value, bool) or not isinstance(value, int) or value != EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS
    return value


def _get_configured_sync_read_timeout() -> float:
    return validate_float_value(
        "EMBEDDING_SYNC_READ_TIMEOUT_SECONDS",
        getattr(settings, "EMBEDDING_SYNC_READ_TIMEOUT_SECONDS", DEFAULT_SYNC_EMBEDDING_READ_TIMEOUT),
        min_value=1.0,
        max_value=30.0,
    )


def _sync_record_embedding(
    *,
    source_model,
    embedding_model,
    fk_field: str,
    text_builder: Callable[[Any], str],
    record_id: Any,
    expected_hash: str | None = None,
) -> str:
    """Synchronize a single record's embedding outside any open DB transaction.

    Returns a short status string for observability and testing:
    'created' | 'updated' | 'skipped' | 'deleted' | 'stale' | 'empty' | 'failed'.
    """
    label = source_model.__name__
    fk_id_field = f"{fk_field}_id"
    model_name = _get_configured_model()
    dimensions = _get_configured_dimensions()

    try:
        record = source_model.objects.filter(pk=record_id).first()
        if record is None:
            return "deleted"

        text = text_builder(record)
        if not text:
            logger.warning(
                "Embedding sync skipped for %s %s: empty embedding text.",
                label,
                record_id,
            )
            return "empty"

        current_hash = compute_content_hash(text)
        # Stale callback protection: if a newer update already changed the source row,
        # let the newer update's own callback handle embedding generation.
        if expected_hash is not None and current_hash != expected_hash:
            logger.info(
                "Embedding sync skipped stale callback for %s %s.",
                label,
                record_id,
            )
            return "stale"

        existing_meta = (
            embedding_model.objects.filter(**{fk_id_field: record_id})
            .values("content_hash", "model_name")
            .first()
        )
        if (
            existing_meta is not None
            and existing_meta["content_hash"] == current_hash
            and existing_meta["model_name"] == model_name
        ):
            return "skipped"

        # External HTTP inference — strictly outside any DB transaction/lock.
        response = generate_embeddings(
            [text],
            expected_dimensions=dimensions,
            expected_model=model_name,
            connect_timeout=DEFAULT_EMBEDDING_CONNECT_TIMEOUT,
            read_timeout=_get_configured_sync_read_timeout(),
        )
        vector = response["embeddings"][0]
        actual_model = response["model"]
        if actual_model != model_name or len(vector) != dimensions:
            logger.error(
                "Embedding sync rejected invalid response for %s %s (model=%s, dims=%s).",
                label,
                record_id,
                actual_model,
                len(vector),
            )
            return "failed"

        # Short atomic write with stale-content re-verification.
        with transaction.atomic():
            fresh_record = (
                source_model.objects.select_for_update()
                .filter(pk=record_id)
                .first()
            )
            if fresh_record is None:
                return "deleted"

            fresh_text = text_builder(fresh_record)
            fresh_hash = compute_content_hash(fresh_text)
            if not fresh_text or fresh_hash != current_hash:
                logger.info(
                    "Embedding sync skipped stale write for %s %s (changed during inference).",
                    label,
                    record_id,
                )
                return "stale"

            existing = (
                embedding_model.objects.select_for_update()
                .filter(**{fk_id_field: record_id})
                .first()
            )
            if existing is None:
                embedding_model.objects.create(
                    **{
                        fk_id_field: record_id,
                        "embedding": vector,
                        "model_name": actual_model,
                        "content_hash": current_hash,
                    }
                )
                return "created"

            existing.embedding = vector
            existing.model_name = actual_model
            existing.content_hash = current_hash
            existing.save(
                update_fields=["embedding", "model_name", "content_hash", "updated_at"]
            )
            return "updated"

    except EmbeddingClientError as exc:
        logger.warning(
            "Embedding sync failed for %s %s (%s): %s. Run backfill_embeddings to repair.",
            label,
            record_id,
            exc.code,
            exc,
        )
        return "failed"
    except Exception:
        logger.exception(
            "Unexpected embedding sync failure for %s %s. Run backfill_embeddings to repair.",
            label,
            record_id,
        )
        return "failed"


def sync_publication_embedding(publication_id: Any, *, expected_hash: str | None = None) -> str:
    """Synchronize embedding for a single Publication record."""
    return _sync_record_embedding(
        source_model=Publication,
        embedding_model=PublicationEmbedding,
        fk_field="publication",
        text_builder=build_publication_embedding_text,
        record_id=publication_id,
        expected_hash=expected_hash,
    )


def sync_faculty_embedding(faculty_id: Any, *, expected_hash: str | None = None) -> str:
    """Synchronize embedding for a single FacultyProfile record."""
    return _sync_record_embedding(
        source_model=FacultyProfile,
        embedding_model=FacultyEmbedding,
        fk_field="faculty",
        text_builder=build_faculty_embedding_text,
        record_id=faculty_id,
        expected_hash=expected_hash,
    )


def schedule_publication_embedding_sync(publication_id: Any, *, expected_hash: str | None = None) -> None:
    """Schedule post-commit embedding synchronization for a Publication."""
    transaction.on_commit(
        lambda: sync_publication_embedding(publication_id, expected_hash=expected_hash)
    )


def schedule_faculty_embedding_sync(faculty_id: Any, *, expected_hash: str | None = None) -> None:
    """Schedule post-commit embedding synchronization for a FacultyProfile."""
    transaction.on_commit(
        lambda: sync_faculty_embedding(faculty_id, expected_hash=expected_hash)
    )
