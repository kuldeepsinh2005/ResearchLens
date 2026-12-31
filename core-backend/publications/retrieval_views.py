"""Read-only API views for PostgreSQL FTS and pgvector similarity retrieval (Step 4)."""

from __future__ import annotations

from rest_framework import status
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from faculty.serializers import PublicFacultySerializer

from .embedding_client import EmbeddingClientError
from .retrieval import (
    search_faculty_fts,
    search_faculty_hybrid,
    search_faculty_vector,
    search_publications_fts,
    search_publications_hybrid,
    search_publications_vector,
    validate_retrieval_params,
)
from .serializers import PublicPublicationSerializer


class PublicationFTSSearchView(APIView):
    """Public read-only weighted PostgreSQL full-text search across visible publications."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "retrieval_search"

    def get(self, request):
        query, limit = validate_retrieval_params(
            request.query_params.get("q"),
            request.query_params.get("limit"),
        )
        rows = search_publications_fts(query, limit=limit)
        return Response(
            {
                "query": query,
                "method": "fts",
                "count": len(rows),
                "limit": limit,
                "results": [
                    {
                        "publication": PublicPublicationSerializer(item["publication"]).data,
                        "score": item["score"],
                    }
                    for item in rows
                ],
            },
            status=status.HTTP_200_OK,
        )


class PublicationVectorSearchView(APIView):
    """Public read-only pgvector semantic search across visible publications."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "retrieval_search"

    def get(self, request):
        query, limit = validate_retrieval_params(
            request.query_params.get("q"),
            request.query_params.get("limit"),
        )
        try:
            rows, model_name = search_publications_vector(query, limit=limit)
        except EmbeddingClientError as exc:
            return Response(
                {
                    "detail": str(exc),
                    "code": exc.code,
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(
            {
                "query": query,
                "method": "vector",
                "model": model_name,
                "count": len(rows),
                "limit": limit,
                "results": [
                    {
                        "publication": PublicPublicationSerializer(item["publication"]).data,
                        "similarity": item["similarity"],
                        "distance": item["distance"],
                    }
                    for item in rows
                ],
            },
            status=status.HTTP_200_OK,
        )


class FacultyFTSSearchView(APIView):
    """Public read-only weighted PostgreSQL full-text search across active faculty profiles."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "retrieval_search"

    def get(self, request):
        query, limit = validate_retrieval_params(
            request.query_params.get("q"),
            request.query_params.get("limit"),
        )
        rows = search_faculty_fts(query, limit=limit)
        return Response(
            {
                "query": query,
                "method": "fts",
                "count": len(rows),
                "limit": limit,
                "results": [
                    {
                        "faculty": PublicFacultySerializer(item["faculty"]).data,
                        "score": item["score"],
                    }
                    for item in rows
                ],
            },
            status=status.HTTP_200_OK,
        )


class FacultyVectorSearchView(APIView):
    """Public read-only pgvector semantic search across active public faculty profiles."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "retrieval_search"

    def get(self, request):
        query, limit = validate_retrieval_params(
            request.query_params.get("q"),
            request.query_params.get("limit"),
        )
        try:
            rows, model_name = search_faculty_vector(query, limit=limit)
        except EmbeddingClientError as exc:
            return Response(
                {
                    "detail": str(exc),
                    "code": exc.code,
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(
            {
                "query": query,
                "method": "vector",
                "model": model_name,
                "count": len(rows),
                "limit": limit,
                "results": [
                    {
                        "faculty": PublicFacultySerializer(item["faculty"]).data,
                        "similarity": item["similarity"],
                        "distance": item["distance"],
                    }
                    for item in rows
                ],
            },
            status=status.HTTP_200_OK,
        )


class PublicationHybridSearchView(APIView):
    """Public read-only hybrid (FTS + pgvector + RRF) search across visible publications."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "retrieval_search"

    def get(self, request):
        query, limit = validate_retrieval_params(
            request.query_params.get("q"),
            request.query_params.get("limit"),
        )
        payload = search_publications_hybrid(query, limit=limit)
        results = payload["results"]
        return Response(
            {
                "query": payload["query"],
                "method": payload["method"],
                "rrf_k": payload["rrf_k"],
                "model": payload["model"],
                "degraded": payload["degraded"],
                "warnings": payload["warnings"],
                "count": len(results),
                "limit": limit,
                "results": [
                    {
                        "rank": item["rank"],
                        "id": item["id"],
                        "rrf_score": item["rrf_score"],
                        "sources": item["sources"],
                        "source_ranks": item["source_ranks"],
                        "fts_score": item["fts_score"],
                        "vector_similarity": item["vector_similarity"],
                        "vector_distance": item["vector_distance"],
                        "publication": PublicPublicationSerializer(item["publication"]).data,
                    }
                    for item in results
                ],
            },
            status=status.HTTP_200_OK,
        )


class FacultyHybridSearchView(APIView):
    """Public read-only hybrid (FTS + pgvector + RRF) search across active faculty profiles."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "retrieval_search"

    def get(self, request):
        query, limit = validate_retrieval_params(
            request.query_params.get("q"),
            request.query_params.get("limit"),
        )
        payload = search_faculty_hybrid(query, limit=limit)
        results = payload["results"]
        return Response(
            {
                "query": payload["query"],
                "method": payload["method"],
                "rrf_k": payload["rrf_k"],
                "model": payload["model"],
                "degraded": payload["degraded"],
                "warnings": payload["warnings"],
                "count": len(results),
                "limit": limit,
                "results": [
                    {
                        "rank": item["rank"],
                        "id": item["id"],
                        "rrf_score": item["rrf_score"],
                        "sources": item["sources"],
                        "source_ranks": item["source_ranks"],
                        "fts_score": item["fts_score"],
                        "vector_similarity": item["vector_similarity"],
                        "vector_distance": item["vector_distance"],
                        "faculty": PublicFacultySerializer(item["faculty"]).data,
                    }
                    for item in results
                ],
            },
            status=status.HTTP_200_OK,
        )
