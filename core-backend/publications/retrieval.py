"""Read-only PostgreSQL FTS and pgvector similarity retrieval services (Step 4).

Strictly enforces existing public visibility rules for both publications and faculty.
Never triggers embedding generation for stored records and never exposes raw vectors.
"""

from __future__ import annotations

from typing import Any

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db.models import TextField, Value
from django.db.models.functions import Cast, Coalesce
from pgvector.django import CosineDistance
from rest_framework.exceptions import ValidationError

from faculty.models import FacultyProfile

from .embedding_client import (
    EXPECTED_EMBEDDING_DIMENSIONS,
    EmbeddingClientError,
    generate_embeddings,
)
from .models import EMBEDDING_DIMENSIONS
from .services import get_public_publications_queryset

DEFAULT_RETRIEVAL_LIMIT = 10
MAX_RETRIEVAL_LIMIT = 50
MAX_QUERY_LENGTH = 500
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
FTS_CONFIG = "english"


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


def validate_retrieval_params(raw_query: Any, raw_limit: Any = None) -> tuple[str, int]:
    """Validate and normalize query string and result limit."""
    if not isinstance(raw_query, str):
        raise ValidationError({"q": "Query parameter 'q' is required."})
    query = " ".join(raw_query.split()).strip()
    if not query:
        raise ValidationError({"q": "Query parameter 'q' cannot be empty."})
    if len(query) > MAX_QUERY_LENGTH:
        raise ValidationError(
            {"q": f"Query parameter 'q' cannot exceed {MAX_QUERY_LENGTH} characters."}
        )

    if raw_limit is None or (isinstance(raw_limit, str) and not raw_limit.strip()):
        return query, DEFAULT_RETRIEVAL_LIMIT

    if isinstance(raw_limit, bool):
        raise ValidationError({"limit": "limit must be an integer between 1 and 50."})
    try:
        limit = int(str(raw_limit).strip())
    except (ValueError, TypeError) as exc:
        raise ValidationError(
            {"limit": f"limit must be an integer between 1 and {MAX_RETRIEVAL_LIMIT}."}
        ) from exc

    if limit < 1 or limit > MAX_RETRIEVAL_LIMIT:
        raise ValidationError(
            {"limit": f"limit must be between 1 and {MAX_RETRIEVAL_LIMIT}."}
        )
    return query, limit


def _build_publication_search_vector():
    """Weighted multi-field PostgreSQL SearchVector matching embedding content fields.

    Weights:
      A: title
      B: keywords (JSONField array cast to text; punctuation tokenized cleanly by english parser)
      C: abstract
      D: venue_name
    """
    return (
        SearchVector("title", weight="A", config=FTS_CONFIG)
        + SearchVector(
            Coalesce(
                Cast("keywords", output_field=TextField()),
                Value("[]", output_field=TextField()),
                output_field=TextField(),
            ),
            weight="B",
            config=FTS_CONFIG,
        )
        + SearchVector("abstract", weight="C", config=FTS_CONFIG)
        + SearchVector("venue_name", weight="D", config=FTS_CONFIG)
    )


def search_publications_fts(query: str, *, limit: int = DEFAULT_RETRIEVAL_LIMIT) -> list[dict[str, Any]]:
    """Run weighted PostgreSQL full-text search across publicly visible publications."""
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    search_vector = _build_publication_search_vector()
    search_query = SearchQuery(cleaned_query, config=FTS_CONFIG, search_type="websearch")

    qs = (
        get_public_publications_queryset()
        .annotate(
            search_vector=search_vector,
            rank=SearchRank(search_vector, search_query),
        )
        .filter(search_vector=search_query)
        .order_by("-rank", "-publication_year", "title")[:safe_limit]
    )

    return [
        {
            "publication": pub,
            "score": round(float(pub.rank or 0.0), 4),
        }
        for pub in qs
    ]


def _embed_query(query: str) -> tuple[list[float], str]:
    """Generate and validate a query embedding vector using the FastAPI service."""
    model_name = _get_configured_model()
    dimensions = _get_configured_dimensions()
    result = generate_embeddings(
        [query],
        expected_dimensions=dimensions,
        expected_model=model_name,
        is_query=True,
    )
    return result["embeddings"][0], result["model"]


def _distance_to_similarity(distance: float | None) -> float:
    if distance is None:
        return 0.0
    return round(max(0.0, min(1.0, 1.0 - float(distance))), 4)


def search_publications_vector(
    query: str, *, limit: int = DEFAULT_RETRIEVAL_LIMIT
) -> tuple[list[dict[str, Any]], str]:
    """Run pgvector cosine-similarity search across publicly visible publications.

    Raises EmbeddingClientError if the NLP service is unavailable or returns invalid data.
    """
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    query_vector, model_name = _embed_query(cleaned_query)

    qs = (
        get_public_publications_queryset()
        .filter(
            embedding__isnull=False,
            embedding__model_name=model_name,
        )
        .annotate(distance=CosineDistance("embedding__embedding", query_vector))
        .order_by("distance", "-publication_year", "title")[:safe_limit]
    )

    results = [
        {
            "publication": pub,
            "distance": round(float(pub.distance), 4),
            "similarity": _distance_to_similarity(pub.distance),
        }
        for pub in qs
    ]
    return results, model_name


def get_active_public_faculty_queryset():
    """Return publicly visible active faculty profiles (active profile, user, and department)."""
    return (
        FacultyProfile.objects.select_related("department")
        .filter(
            is_active=True,
            user__is_active=True,
            department__is_active=True,
        )
        .order_by("full_name")
    )


def search_faculty_vector(
    query: str, *, limit: int = DEFAULT_RETRIEVAL_LIMIT
) -> tuple[list[dict[str, Any]], str]:
    """Run pgvector cosine-similarity search across active public faculty profiles.

    Raises EmbeddingClientError if the NLP service is unavailable or returns invalid data.
    """
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    query_vector, model_name = _embed_query(cleaned_query)

    qs = (
        get_active_public_faculty_queryset()
        .filter(
            embedding__isnull=False,
            embedding__model_name=model_name,
        )
        .annotate(distance=CosineDistance("embedding__embedding", query_vector))
        .order_by("distance", "full_name")[:safe_limit]
    )

    results = [
        {
            "faculty": profile,
            "distance": round(float(profile.distance), 4),
            "similarity": _distance_to_similarity(profile.distance),
        }
        for profile in qs
    ]
    return results, model_name
