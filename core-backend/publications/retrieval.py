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
RRF_K = 60


def _candidate_limit(limit: int) -> int:
    """Bound per-source candidate pool to avoid fetching unnecessarily large lists."""
    return min(max(limit * 3, 20), MAX_RETRIEVAL_LIMIT)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[dict[str, Any]]],
    *,
    entity_key: str,
    k: int = RRF_K,
    limit: int = DEFAULT_RETRIEVAL_LIMIT,
) -> list[dict[str, Any]]:
    """Combine multiple 1-based ranked result lists using standard Reciprocal Rank Fusion.

    RRF_score(d) = sum(1 / (k + rank_i(d))) across all sources containing canonical ID d.
    Deterministic tie-breaking: (-rrf_score, -num_sources, best_rank, canonical_id).
    """
    fused: dict[str, dict[str, Any]] = {}

    for source_name, items in ranked_lists.items():
        seen_in_source: set[str] = set()
        rank = 0
        for item in items:
            entity = item.get(entity_key)
            if entity is None:
                continue
            canonical_id = str(entity.id)
            if canonical_id in seen_in_source:
                continue
            seen_in_source.add(canonical_id)
            rank += 1

            entry = fused.get(canonical_id)
            if entry is None:
                entry = {
                    "id": canonical_id,
                    entity_key: entity,
                    "rrf_score": 0.0,
                    "sources": [],
                    "source_ranks": {},
                    "fts_score": None,
                    "vector_similarity": None,
                    "vector_distance": None,
                    "_best_rank": rank,
                }
                fused[canonical_id] = entry

            entry["rrf_score"] += 1.0 / (k + rank)
            entry["sources"].append(source_name)
            entry["source_ranks"][source_name] = rank
            if rank < entry["_best_rank"]:
                entry["_best_rank"] = rank

            if "score" in item:
                entry["fts_score"] = item["score"]
            if "similarity" in item:
                entry["vector_similarity"] = item["similarity"]
            if "distance" in item:
                entry["vector_distance"] = item["distance"]

    ordered = sorted(
        fused.values(),
        key=lambda e: (-round(e["rrf_score"], 12), -len(e["sources"]), e["_best_rank"], e["id"]),
    )[:limit]

    results: list[dict[str, Any]] = []
    for final_rank, entry in enumerate(ordered, start=1):
        results.append(
            {
                "rank": final_rank,
                "id": entry["id"],
                entity_key: entry[entity_key],
                "rrf_score": round(entry["rrf_score"], 6),
                "sources": sorted(entry["sources"]),
                "source_ranks": entry["source_ranks"],
                "fts_score": entry["fts_score"],
                "vector_similarity": entry["vector_similarity"],
                "vector_distance": entry["vector_distance"],
            }
        )
    return results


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


def _apply_pub_year_filters(qs, *, year: int | None = None, year_from: int | None = None, year_to: int | None = None):
    if year is not None:
        qs = qs.filter(publication_year=year)
    if year_from is not None:
        qs = qs.filter(publication_year__gte=year_from)
    if year_to is not None:
        qs = qs.filter(publication_year__lte=year_to)
    return qs


def search_publications_fts(
    query: str,
    *,
    limit: int = DEFAULT_RETRIEVAL_LIMIT,
    year: int | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[dict[str, Any]]:
    """Run weighted PostgreSQL full-text search across publicly visible publications."""
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    search_vector = _build_publication_search_vector()
    search_query = SearchQuery(cleaned_query, config=FTS_CONFIG, search_type="websearch")

    qs = (
        _apply_pub_year_filters(
            get_public_publications_queryset(),
            year=year,
            year_from=year_from,
            year_to=year_to,
        )
        .annotate(
            search_vector=search_vector,
            rank=SearchRank(search_vector, search_query),
        )
        .filter(search_vector=search_query)
        .order_by("-rank", "-publication_year", "title", "id")[:safe_limit]
    )

    return [
        {
            "publication": pub,
            "score": round(float(pub.rank or 0.0), 4),
        }
        for pub in qs
    ]


def count_publications_fts(
    query: str,
    *,
    year: int | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> int:
    """Return exact DB-level count of distinct public publications matching FTS query."""
    cleaned_query, _ = validate_retrieval_params(query, 1)
    search_vector = _build_publication_search_vector()
    search_query = SearchQuery(cleaned_query, config=FTS_CONFIG, search_type="websearch")
    qs = get_public_publications_queryset()
    if year is not None:
        qs = qs.filter(publication_year=year)
    if year_from is not None:
        qs = qs.filter(publication_year__gte=year_from)
    if year_to is not None:
        qs = qs.filter(publication_year__lte=year_to)
    return (
        qs.annotate(search_vector=search_vector)
        .filter(search_vector=search_query)
        .distinct()
        .count()
    )


def _embed_query(query: str) -> tuple[list[float], str]:
    """Generate and validate a query embedding vector using the FastAPI service."""
    model_name = _get_configured_model()
    dimensions = _get_configured_dimensions()
    result = generate_embeddings(
        [query],
        expected_dimensions=dimensions,
        expected_model=model_name,
        is_query=True,
        connect_timeout=2.0,
        read_timeout=5.0,
    )
    return result["embeddings"][0], result["model"]


def _distance_to_similarity(distance: float | None) -> float:
    if distance is None:
        return 0.0
    return round(max(0.0, min(1.0, 1.0 - float(distance))), 4)


def search_publications_vector(
    query: str,
    *,
    limit: int = DEFAULT_RETRIEVAL_LIMIT,
    year: int | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run pgvector cosine-similarity search across publicly visible publications.

    Raises EmbeddingClientError if the NLP service is unavailable or returns invalid data.
    """
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    query_vector, model_name = _embed_query(cleaned_query)

    qs = (
        _apply_pub_year_filters(
            get_public_publications_queryset(),
            year=year,
            year_from=year_from,
            year_to=year_to,
        )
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


def _build_faculty_search_vector():
    """Weighted PostgreSQL SearchVector across public faculty metadata fields."""
    return (
        SearchVector("full_name", weight="A", config=FTS_CONFIG)
        + SearchVector("research_interests", weight="B", config=FTS_CONFIG)
        + SearchVector("qualifications", weight="C", config=FTS_CONFIG)
        + SearchVector("designation", weight="D", config=FTS_CONFIG)
    )


def search_faculty_fts(query: str, *, limit: int = DEFAULT_RETRIEVAL_LIMIT) -> list[dict[str, Any]]:
    """Run weighted PostgreSQL full-text search across active public faculty profiles."""
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    search_vector = _build_faculty_search_vector()
    search_query = SearchQuery(cleaned_query, config=FTS_CONFIG, search_type="websearch")

    qs = (
        get_active_public_faculty_queryset()
        .annotate(
            search_vector=search_vector,
            rank=SearchRank(search_vector, search_query),
        )
        .filter(search_vector=search_query)
        .order_by("-rank", "full_name", "id")[:safe_limit]
    )

    return [
        {
            "faculty": profile,
            "score": round(float(profile.rank or 0.0), 4),
        }
        for profile in qs
    ]


def count_faculty_fts(query: str) -> int:
    """Return exact DB-level count of distinct active public faculty matching FTS query."""
    cleaned_query, _ = validate_retrieval_params(query, 1)
    search_vector = _build_faculty_search_vector()
    search_query = SearchQuery(cleaned_query, config=FTS_CONFIG, search_type="websearch")
    return (
        get_active_public_faculty_queryset()
        .annotate(search_vector=search_vector)
        .filter(search_vector=search_query)
        .distinct()
        .count()
    )


def search_publications_hybrid(
    query: str,
    *,
    limit: int = DEFAULT_RETRIEVAL_LIMIT,
    k: int = RRF_K,
    year: int | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> dict[str, Any]:
    """Combine publication FTS and vector similarity rankings with Reciprocal Rank Fusion."""
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    pool_limit = _candidate_limit(safe_limit)

    fts_rows = search_publications_fts(
        cleaned_query,
        limit=pool_limit,
        year=year,
        year_from=year_from,
        year_to=year_to,
    )
    ranked_lists: dict[str, list[dict[str, Any]]] = {"fts": fts_rows}
    model_name: str | None = None
    degraded = False
    warnings: list[str] = []

    try:
        vector_rows, model_name = search_publications_vector(
            cleaned_query,
            limit=pool_limit,
            year=year,
            year_from=year_from,
            year_to=year_to,
        )
        ranked_lists["vector"] = vector_rows
    except EmbeddingClientError as exc:
        degraded = True
        warnings.append(
            f"Vector retrieval unavailable ({exc.code}); returning FTS results only."
        )

    fused = reciprocal_rank_fusion(
        ranked_lists,
        entity_key="publication",
        k=k,
        limit=safe_limit,
    )
    return {
        "query": cleaned_query,
        "method": "hybrid",
        "rrf_k": k,
        "model": model_name,
        "degraded": degraded,
        "warnings": warnings,
        "results": fused,
    }


def search_faculty_hybrid(
    query: str, *, limit: int = DEFAULT_RETRIEVAL_LIMIT, k: int = RRF_K
) -> dict[str, Any]:
    """Combine faculty lexical FTS and vector similarity rankings with Reciprocal Rank Fusion."""
    cleaned_query, safe_limit = validate_retrieval_params(query, limit)
    pool_limit = _candidate_limit(safe_limit)

    fts_rows = search_faculty_fts(cleaned_query, limit=pool_limit)
    ranked_lists: dict[str, list[dict[str, Any]]] = {"fts": fts_rows}
    model_name: str | None = None
    degraded = False
    warnings: list[str] = []

    try:
        vector_rows, model_name = search_faculty_vector(cleaned_query, limit=pool_limit)
        ranked_lists["vector"] = vector_rows
    except EmbeddingClientError as exc:
        degraded = True
        warnings.append(
            f"Vector retrieval unavailable ({exc.code}); returning lexical faculty results only."
        )

    fused = reciprocal_rank_fusion(
        ranked_lists,
        entity_key="faculty",
        k=k,
        limit=safe_limit,
    )
    return {
        "query": cleaned_query,
        "method": "hybrid",
        "rrf_k": k,
        "model": model_name,
        "degraded": degraded,
        "warnings": warnings,
        "results": fused,
    }
