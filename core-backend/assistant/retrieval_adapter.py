"""QA-3 retrieval adapter wrapping publications.retrieval without modifying v1 files.

Key runtime guarantees:
  - Embedding HTTP calls execute strictly OUTSIDE transaction.atomic() / read_only_timeout_block().
  - Publication lexical FTS includes PublicationAuthor.author_name via Exists() (safe distinct counts).
  - Compact bidirectional CS acronym expansion for short lexical queries.
  - Strict lexical (websearch AND) and relaxed OR fallback (PARTIAL_LEXICAL) kept strictly separate.
  - Separate injectable PUBLICATION_VECTOR_MIN_SIMILARITY / FACULTY_VECTOR_MIN_SIMILARITY thresholds.
  - When threshold is None, no numeric cutoff is applied; bounded top-K returned strictly inside
    SuggestionSet with an explicit "threshold_uncalibrated" note.
  - Deterministic vector tie-breaking by ("distance", "id").
  - EmbeddingClientError preserves lexical results and reports PARTIAL_DATA + warning.
  - TopicMatchBasis respected for faculty topic search with missing_research_interests completeness.
  - Standalone compute_topic_frequencies() helper for normalized token counts (keeping keywords
    and research_interests aggregatable=False in FIELD_REGISTRY).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Any

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db.models import Exists, OuterRef, Q, TextField, Value
from django.db.models.functions import Cast, Coalesce
from pgvector.django import CosineDistance

from publications.embedding_client import (
    EXPECTED_EMBEDDING_DIMENSIONS,
    EmbeddingClientError,
    generate_embeddings,
)
from publications.models import ApprovalStatus, EMBEDDING_DIMENSIONS, PublicationAuthor
from publications.retrieval import (
    DEFAULT_EMBEDDING_MODEL,
    FTS_CONFIG,
    RRF_K,
    _build_faculty_search_vector,
    _build_publication_search_vector,
    _distance_to_similarity,
    get_active_public_faculty_queryset,
    reciprocal_rank_fusion,
)
from publications.services import get_public_publications_queryset

from assistant.types import MatchQuality, ObservationStatus, TopicMatchBasis

from .db_safety import read_only_timeout_block
from .runtime_types import ExecutionContext

# Compact bidirectional CS acronym expansion map for short lexical queries.
CS_ACRONYM_MAP: dict[str, str] = {
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "llm": "large language model",
    "rag": "retrieval augmented generation",
    "tcp": "transmission control protocol",
    "iot": "internet of things",
    "svm": "support vector machine",
    "gan": "generative adversarial network",
}
_CS_PHRASE_TO_ACRONYM: dict[str, str] = {v: k for k, v in CS_ACRONYM_MAP.items()}
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _get_embedding_model() -> str:
    value = getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return value.strip() if isinstance(value, str) and value.strip() else DEFAULT_EMBEDDING_MODEL


def _get_embedding_dimensions() -> int:
    value = getattr(settings, "EMBEDDING_DIMENSIONS", EXPECTED_EMBEDDING_DIMENSIONS)
    if isinstance(value, bool) or not isinstance(value, int) or value != EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS
    return value


_CONVERSATIONAL_STOPWORDS: frozenset[str] = frozenset({
    "find", "show", "list", "get", "give", "me", "the", "a", "an", "of", "for",
    "in", "on", "to", "by", "with", "about", "related", "regarding", "papers",
    "paper", "publications", "publication", "research", "articles", "article",
    "works", "work", "all", "are", "is", "what", "which", "who", "whose", "from",
    "and", "or",
})


def expand_cs_query_variants(query: str) -> list[str]:
    """Return deduplicated bidirectional acronym/phrase expansions for short CS queries."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return []
    variants = [cleaned]
    lowered = cleaned.lower()

    # Phrase -> acronym inside surrounding words (e.g. "machine learning papers" -> "ML papers")
    for phrase, acr in _CS_PHRASE_TO_ACRONYM.items():
        pat = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        if pat.search(lowered):
            replaced = pat.sub(acr.upper(), lowered)
            if replaced not in variants:
                variants.append(replaced)

    # Acronym -> phrase inside short queries (e.g. "ML papers" -> "machine learning papers")
    tokens = _TOKEN_RE.findall(lowered)
    if len(tokens) <= 7:
        for tok in tokens:
            if tok in CS_ACRONYM_MAP:
                expanded = re.sub(rf"\b{re.escape(tok)}\b", CS_ACRONYM_MAP[tok], lowered)
                if expanded not in variants:
                    variants.append(expanded)
    return variants


def _build_relaxed_or_websearch(query: str) -> str | None:
    """Build a safe PostgreSQL websearch OR query stripping conversational stopwords."""
    seen: list[str] = []
    for variant in expand_cs_query_variants(query):
        for tok in _TOKEN_RE.findall(variant.lower()):
            if len(tok) >= 2 and tok not in _CONVERSATIONAL_STOPWORDS and tok not in seen:
                seen.append(tok)
    if len(seen) <= 1:
        return None
    return " OR ".join(seen[:12])


def _embed_query_outside_tx(query: str) -> tuple[list[float], str]:
    """Generate query embedding strictly OUTSIDE any transaction.atomic() block."""
    model_name = _get_embedding_model()
    dimensions = _get_embedding_dimensions()
    payload = generate_embeddings(
        [query],
        expected_dimensions=dimensions,
        expected_model=model_name,
        is_query=True,
        connect_timeout=2.0,
        read_timeout=5.0,
    )
    return payload["embeddings"][0], payload["model"]


@dataclass(frozen=True)
class RetrievalResponse:
    """Structured result from QA-3 lexical, vector, or hybrid retrieval."""

    entity_name: str
    items: list[dict[str, Any]]
    status: ObservationStatus
    match_quality: MatchQuality | None
    total_count: int
    truncated: bool = False
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    completeness: dict[str, Any] = field(default_factory=dict)
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    suggestions_truncated: bool = False


def _publication_author_fts_exists(search_query: SearchQuery) -> Exists:
    """Exists subquery matching PublicationAuthor.author_name without inflating distinct counts."""
    author_qs = (
        PublicationAuthor.objects.filter(publication_id=OuterRef("pk"))
        .annotate(author_sv=SearchVector("author_name", config=FTS_CONFIG))
        .filter(author_sv=search_query)
    )
    return Exists(author_qs)


def _strict_publication_fts_qs(base_qs, variant: str):
    sv = _build_publication_search_vector()
    sq = SearchQuery(variant, config=FTS_CONFIG, search_type="websearch")
    author_hit = _publication_author_fts_exists(sq)
    return (
        base_qs.annotate(
            _qa3_sv=sv,
            _qa3_rank=SearchRank(sv, sq),
            _qa3_author_hit=author_hit,
        )
        .filter(Q(_qa3_sv=sq) | Q(_qa3_author_hit=True))
        .distinct()
        .order_by("-_qa3_author_hit", "-_qa3_rank", "-publication_year", "title", "id")
    )


def search_publications_lexical(
    query: str,
    *,
    base_qs=None,
    limit: int = 20,
    timeout_ms: int = 3000,
) -> RetrievalResponse:
    """Run strict publication FTS (including author names via Exists) with relaxed OR fallback."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return RetrievalResponse("Publication", [], ObservationStatus.EMPTY, None, 0)

    qs_root = base_qs if base_qs is not None else get_public_publications_queryset()
    variants = expand_cs_query_variants(cleaned)

    fetch_cap = max(limit, 50)
    with read_only_timeout_block(timeout_ms):
        matched: dict[str, dict[str, Any]] = {}
        pool_truncated = False
        for var in variants:
            rows = list(_strict_publication_fts_qs(qs_root, var)[: fetch_cap + 1])
            if len(rows) > fetch_cap:
                pool_truncated = True
                rows = rows[:fetch_cap]
            for pub in rows:
                pid = str(pub.id)
                score = round(float(pub._qa3_rank or 0.0) + (1.0 if pub._qa3_author_hit else 0.0), 4)
                existing = matched.get(pid)
                if existing is None or score > existing["score"]:
                    matched[pid] = {
                        "publication": pub,
                        "id": pid,
                        "score": score,
                        "author_match": bool(pub._qa3_author_hit),
                        "match_quality": MatchQuality.EXACT.value if pub.title.strip().lower() == cleaned.lower() else MatchQuality.STRONG_LEXICAL.value,
                    }

        if matched:
            ordered = sorted(
                matched.values(),
                key=lambda x: (-x["score"], -x["publication"].publication_year, x["publication"].title, x["id"]),
            )
            total = len(ordered)
            sliced = ordered[:limit]
            mq = MatchQuality.EXACT if any(r["match_quality"] == MatchQuality.EXACT.value for r in sliced) else MatchQuality.STRONG_LEXICAL
            lex_notes: list[str] = []
            if len(variants) > 1:
                lex_notes.append(f"lexical_variants={variants}")
            if pool_truncated:
                lex_notes.append("lexical_pool_capped_lower_bound")
            return RetrievalResponse(
                entity_name="Publication",
                items=sliced,
                status=ObservationStatus.OK,
                match_quality=mq,
                total_count=total,
                truncated=pool_truncated or (total > len(sliced)),
                notes=tuple(lex_notes),
            )

        # Relaxed OR fallback ONLY when strict lexical matching returned 0 factual results.
        or_expr = _build_relaxed_or_websearch(cleaned)
        if or_expr:
            relaxed_rows = list(_strict_publication_fts_qs(qs_root, or_expr)[: fetch_cap + 1])
            relaxed_pool_truncated = len(relaxed_rows) > fetch_cap
            if relaxed_pool_truncated:
                relaxed_rows = relaxed_rows[:fetch_cap]
            if relaxed_rows:
                items = [
                    {
                        "publication": pub,
                        "id": str(pub.id),
                        "score": round(float(pub._qa3_rank or 0.0) + (0.5 if pub._qa3_author_hit else 0.0), 4),
                        "author_match": bool(pub._qa3_author_hit),
                        "match_quality": MatchQuality.PARTIAL_LEXICAL.value,
                    }
                    for pub in relaxed_rows
                ]
                total = len(items)
                sliced = items[:limit]
                rel_notes = ["relaxed_or_fallback_used"]
                if relaxed_pool_truncated:
                    rel_notes.append("lexical_pool_capped_lower_bound")
                return RetrievalResponse(
                    entity_name="Publication",
                    items=sliced,
                    status=ObservationStatus.OK,
                    match_quality=MatchQuality.PARTIAL_LEXICAL,
                    total_count=total,
                    truncated=relaxed_pool_truncated or (total > len(sliced)),
                    notes=tuple(rel_notes),
                )

    return RetrievalResponse("Publication", [], ObservationStatus.EMPTY, None, 0)


def search_publications_vector_qa3(
    query: str,
    *,
    context: ExecutionContext,
    base_qs=None,
    limit: int = 20,
) -> RetrievalResponse:
    """Vector suggestion search for publications with injectable threshold and deterministic tie-break."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return RetrievalResponse("Publication", [], ObservationStatus.EMPTY, MatchQuality.SEMANTIC_SUGGESTION, 0)

    # STRICTLY outside read_only_timeout_block / transaction.atomic()!
    query_vector, model_name = _embed_query_outside_tx(cleaned)
    threshold = context.publication_vector_min_similarity
    notes: list[str] = []

    qs_root = base_qs if base_qs is not None else get_public_publications_queryset()
    with read_only_timeout_block(context.db_statement_timeout_ms):
        vqs = (
            qs_root.filter(embedding__isnull=False, embedding__model_name=model_name)
            .annotate(distance=CosineDistance("embedding__embedding", query_vector))
        )
        if threshold is None:
            notes.append("threshold_uncalibrated")
        else:
            max_distance = 1.0 - float(threshold)
            vqs = vqs.filter(distance__lte=max_distance)
            notes.append(f"publication_min_similarity={threshold}")

        vqs = vqs.order_by("distance", "id")
        total = vqs.count()
        rows = list(vqs[:limit])

    items = [
        {
            "publication": pub,
            "id": str(pub.id),
            "distance": round(float(pub.distance), 4),
            "similarity": _distance_to_similarity(pub.distance),
            "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value,
        }
        for pub in rows
    ]
    return RetrievalResponse(
        entity_name="Publication",
        items=items,
        status=ObservationStatus.OK if items else ObservationStatus.EMPTY,
        match_quality=MatchQuality.SEMANTIC_SUGGESTION,
        total_count=total,
        truncated=total > len(items),
        notes=tuple(notes),
    )


def search_publications_hybrid_qa3(
    query: str,
    *,
    context: ExecutionContext,
    base_qs=None,
    limit: int = 20,
) -> RetrievalResponse:
    """Hybrid RRF wrapper preserving lexical results as PARTIAL_DATA on EmbeddingClientError."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return RetrievalResponse("Publication", [], ObservationStatus.EMPTY, None, 0)

    pool_limit = min(max(limit * 3, 20), 50)
    lex = search_publications_lexical(
        cleaned,
        base_qs=base_qs,
        limit=pool_limit,
        timeout_ms=context.db_statement_timeout_ms,
    )
    ranked_lists: dict[str, list[dict[str, Any]]] = {"fts": lex.items}
    warnings: list[str] = list(lex.warnings)
    notes: list[str] = list(lex.notes)
    status = lex.status
    vector_items: list[dict[str, Any]] = []
    vec_truncated = False

    try:
        vec = search_publications_vector_qa3(
            cleaned,
            context=context,
            base_qs=base_qs,
            limit=pool_limit,
        )
        vec_truncated = vec.truncated
        if vec.items:
            vector_items = vec.items
            ranked_lists["vector"] = vec.items
        notes.extend(vec.notes)
    except EmbeddingClientError as exc:
        status = ObservationStatus.PARTIAL_DATA
        warnings.append(
            f"Embedding service unavailable ({exc.code}); returning lexical-only fallback results."
        )

    if lex.truncated:
        notes.append("lexical_truncated")
    if vec_truncated:
        notes.append("vector_truncated")

    # Strict separation: when lexical returned ZERO factual hits, do NOT promote vector-only
    # hits into factual `items`; keep them separate in `suggestions` with factual status EMPTY
    # (or PARTIAL_DATA if embedding generation failed).
    if not lex.items:
        tagged_suggestions = [
            {
                **it,
                "sources": ["vector"],
                "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value,
            }
            for it in vector_items
        ]
        sliced_suggestions = tagged_suggestions[:limit]
        sug_truncated = vec_truncated or (len(vector_items) > len(sliced_suggestions))
        if sliced_suggestions:
            notes.append("vector_only_hits_isolated_in_suggestions")
        if sug_truncated:
            notes.append("suggestions_truncated")
        if lex.truncated or vec_truncated:
            notes.append("total_count_is_lower_bound")
        return RetrievalResponse(
            entity_name="Publication",
            items=[],
            status=ObservationStatus.PARTIAL_DATA if status == ObservationStatus.PARTIAL_DATA else ObservationStatus.EMPTY,
            match_quality=None,
            total_count=0,
            truncated=lex.truncated or vec_truncated or sug_truncated,
            warnings=tuple(warnings),
            notes=tuple(notes),
            suggestions=sliced_suggestions,
            suggestions_truncated=sug_truncated,
        )

    # Fuse over the full combined pool so vector-only hits never crowd factual lexical rows
    # out of the top-`limit` factual list.
    fusion_limit = max(pool_limit * 2, limit)
    fused = reciprocal_rank_fusion(ranked_lists, entity_key="publication", k=RRF_K, limit=fusion_limit)
    lex_quality_by_id = {it["id"]: it.get("match_quality") for it in lex.items if it.get("id")}
    factual_pool: list[dict[str, Any]] = []
    vector_only_suggestions: list[dict[str, Any]] = []
    seen_suggestion_ids: set[str] = set()
    for row in fused:
        sources = row.get("sources") or []
        if "fts" in sources:
            row["match_quality"] = lex_quality_by_id.get(row["id"]) or (
                lex.match_quality.value if lex.match_quality else MatchQuality.STRONG_LEXICAL.value
            )
            factual_pool.append(row)
        elif sources == ["vector"]:
            row["match_quality"] = MatchQuality.SEMANTIC_SUGGESTION.value
            vector_only_suggestions.append(row)
            if row.get("id"):
                seen_suggestion_ids.add(row["id"])

    # Preserve any vector-only rows beyond the fusion list as suggestions (never factual items).
    factual_ids = {r.get("id") for r in factual_pool if r.get("id")}
    for it in vector_items:
        vid = it.get("id")
        if vid and vid not in factual_ids and vid not in seen_suggestion_ids:
            seen_suggestion_ids.add(vid)
            vector_only_suggestions.append({
                **it,
                "sources": ["vector"],
                "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value,
            })

    items = factual_pool[:limit]
    sliced_suggestions = vector_only_suggestions[:limit]
    total_unique_lexical = len({it["id"] for it in lex.items if it.get("id")})
    fusion_capped = total_unique_lexical > len(items)
    sug_truncated = vec_truncated or (len(vector_only_suggestions) > len(sliced_suggestions))
    truncated = lex.truncated or vec_truncated or fusion_capped

    if fusion_capped:
        notes.append("fusion_capped")
    if sug_truncated:
        notes.append("suggestions_truncated")
    if lex.truncated or vec_truncated:
        notes.append("total_count_is_lower_bound")

    return RetrievalResponse(
        entity_name="Publication",
        items=items,
        status=status,
        match_quality=lex.match_quality,
        total_count=total_unique_lexical,
        truncated=truncated,
        warnings=tuple(warnings),
        notes=tuple(notes),
        suggestions=sliced_suggestions,
        suggestions_truncated=sug_truncated,
    )


def search_faculty_topic_lexical(
    query: str,
    *,
    basis: TopicMatchBasis = TopicMatchBasis.BOTH_EXPLICIT,
    base_qs=None,
    limit: int = 10,
    timeout_ms: int = 3000,
) -> RetrievalResponse:
    """Topic search across active public faculty respecting TopicMatchBasis & completeness."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return RetrievalResponse("FacultyProfile", [], ObservationStatus.EMPTY, None, 0)

    qs_root = base_qs if base_qs is not None else get_active_public_faculty_queryset()
    variants = expand_cs_query_variants(cleaned)

    with read_only_timeout_block(timeout_ms):
        total_faculty = qs_root.count()
        missing_interests = qs_root.filter(
            Q(research_interests__isnull=True) | Q(research_interests__exact="") | Q(research_interests__regex=r"^\s+$")
        ).count()
        completeness = {
            "total_faculty": total_faculty,
            "missing_research_interests": missing_interests,
            "basis": basis.value,
        }

        matched_ids: dict[str, dict[str, Any]] = {}

        def _collect_profile(var: str, *, relaxed: bool = False) -> None:
            sv = _build_faculty_search_vector()
            sq = SearchQuery(var, config=FTS_CONFIG, search_type="websearch")
            for prof in qs_root.annotate(_qa3_sv=sv, _qa3_rank=SearchRank(sv, sq)).filter(_qa3_sv=sq).order_by("-_qa3_rank", "full_name", "id")[:50]:
                fid = str(prof.id)
                entry = matched_ids.get(fid)
                sc = round(float(prof._qa3_rank or 0.0), 4)
                if entry is None:
                    matched_ids[fid] = {
                        "faculty": prof,
                        "id": fid,
                        "score": sc,
                        "matched_basis": ["PROFILE_INTERESTS"],
                        "match_quality": MatchQuality.PARTIAL_LEXICAL.value if relaxed else MatchQuality.STRONG_LEXICAL.value,
                    }
                else:
                    entry["score"] = max(entry["score"], sc)
                    if "PROFILE_INTERESTS" not in entry["matched_basis"]:
                        entry["matched_basis"].append("PROFILE_INTERESTS")

        def _collect_publication_content(var: str, *, relaxed: bool = False) -> None:
            pub_sq = SearchQuery(var, config=FTS_CONFIG, search_type="websearch")
            pub_sv = _build_publication_search_vector()
            pub_ids = list(
                get_public_publications_queryset()
                .annotate(_qa3_sv=pub_sv)
                .filter(_qa3_sv=pub_sq)
                .values_list("id", flat=True)
            )
            if not pub_ids:
                return
            fac_qs = qs_root.filter(
                publication_links__publication_id__in=pub_ids,
                publication_links__approval_status=ApprovalStatus.APPROVED,
                publication_links__is_removed=False,
            ).distinct()
            for prof in fac_qs.order_by("full_name", "id")[:50]:
                fid = str(prof.id)
                entry = matched_ids.get(fid)
                if entry is None:
                    matched_ids[fid] = {
                        "faculty": prof,
                        "id": fid,
                        "score": 0.5 if relaxed else 1.0,
                        "matched_basis": ["PUBLICATION_CONTENT"],
                        "match_quality": MatchQuality.PARTIAL_LEXICAL.value if relaxed else MatchQuality.STRONG_LEXICAL.value,
                    }
                else:
                    if "PUBLICATION_CONTENT" not in entry["matched_basis"]:
                        entry["matched_basis"].append("PUBLICATION_CONTENT")

        for var in variants:
            if basis in {TopicMatchBasis.PROFILE_INTERESTS, TopicMatchBasis.BOTH_EXPLICIT}:
                _collect_profile(var, relaxed=False)
            if basis in {TopicMatchBasis.PUBLICATION_CONTENT, TopicMatchBasis.BOTH_EXPLICIT}:
                _collect_publication_content(var, relaxed=False)

        mq = MatchQuality.STRONG_LEXICAL
        notes: list[str] = []
        if not matched_ids:
            or_expr = _build_relaxed_or_websearch(cleaned)
            if or_expr:
                if basis in {TopicMatchBasis.PROFILE_INTERESTS, TopicMatchBasis.BOTH_EXPLICIT}:
                    _collect_profile(or_expr, relaxed=True)
                if basis in {TopicMatchBasis.PUBLICATION_CONTENT, TopicMatchBasis.BOTH_EXPLICIT}:
                    _collect_publication_content(or_expr, relaxed=True)
                if matched_ids:
                    mq = MatchQuality.PARTIAL_LEXICAL
                    notes.append("relaxed_or_fallback_used")

        if missing_interests > 0 and basis in {TopicMatchBasis.PROFILE_INTERESTS, TopicMatchBasis.BOTH_EXPLICIT}:
            notes.append(
                f"{missing_interests} of {total_faculty} active public faculty lack research_interests; "
                "missing profile interests must not be interpreted as lack of expertise."
            )

        ordered = sorted(
            matched_ids.values(),
            key=lambda x: (-x["score"], x["faculty"].full_name, x["id"]),
        )
        total = len(ordered)
        sliced = ordered[:limit]
        status = ObservationStatus.OK if sliced else ObservationStatus.EMPTY
        if missing_interests > 0 and basis == TopicMatchBasis.PROFILE_INTERESTS:
            status = ObservationStatus.PARTIAL_DATA

        return RetrievalResponse(
            entity_name="FacultyProfile",
            items=sliced,
            status=status,
            match_quality=mq if sliced else None,
            total_count=total,
            truncated=total > len(sliced),
            notes=tuple(notes),
            completeness=completeness,
        )


def search_faculty_vector_qa3(
    query: str,
    *,
    context: ExecutionContext,
    base_qs=None,
    limit: int = 10,
) -> RetrievalResponse:
    """Vector suggestion search for faculty with injectable threshold and deterministic tie-break."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return RetrievalResponse("FacultyProfile", [], ObservationStatus.EMPTY, MatchQuality.SEMANTIC_SUGGESTION, 0)

    # STRICTLY outside read_only_timeout_block / transaction.atomic()!
    query_vector, model_name = _embed_query_outside_tx(cleaned)
    threshold = context.faculty_vector_min_similarity
    notes: list[str] = []

    qs_root = base_qs if base_qs is not None else get_active_public_faculty_queryset()
    with read_only_timeout_block(context.db_statement_timeout_ms):
        vqs = (
            qs_root.filter(embedding__isnull=False, embedding__model_name=model_name)
            .annotate(distance=CosineDistance("embedding__embedding", query_vector))
        )
        if threshold is None:
            notes.append("threshold_uncalibrated")
        else:
            vqs = vqs.filter(distance__lte=1.0 - float(threshold))
            notes.append(f"faculty_min_similarity={threshold}")

        vqs = vqs.order_by("distance", "id")
        total = vqs.count()
        rows = list(vqs[:limit])

    items = [
        {
            "faculty": prof,
            "id": str(prof.id),
            "distance": round(float(prof.distance), 4),
            "similarity": _distance_to_similarity(prof.distance),
            "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value,
        }
        for prof in rows
    ]
    return RetrievalResponse(
        entity_name="FacultyProfile",
        items=items,
        status=ObservationStatus.OK if items else ObservationStatus.EMPTY,
        match_quality=MatchQuality.SEMANTIC_SUGGESTION,
        total_count=total,
        truncated=total > len(items),
        notes=tuple(notes),
    )


def _normalize_topic_token(raw: str) -> str:
    cleaned = " ".join(re.sub(r"[^\w\s+#/-]", " ", raw.strip().lower()).split())
    return cleaned


def compute_topic_frequencies(
    *,
    source: str,
    context: ExecutionContext | None = None,
    publication_qs=None,
    faculty_qs=None,
    top_k: int = 25,
) -> dict[str, Any]:
    """Standalone read-only normalized topic frequency helper.

    Counts distinct source records per normalized token (deduplicated within each record)
    and reports missing/empty records separately. Keeps `keywords` and `research_interests`
    non-aggregatable (`aggregatable=False`) in FIELD_REGISTRY.
    """
    ctx = context or ExecutionContext()
    counter: Counter[str] = Counter()
    missing_count = 0
    total_records = 0

    with read_only_timeout_block(ctx.db_statement_timeout_ms):
        if source == "keywords":
            qs = publication_qs if publication_qs is not None else get_public_publications_queryset()
            for row_keywords in qs.values_list("keywords", flat=True):
                total_records += 1
                if not isinstance(row_keywords, list) or not row_keywords:
                    missing_count += 1
                    continue
                seen_tokens: set[str] = set()
                for item in row_keywords:
                    if isinstance(item, str):
                        tok = _normalize_topic_token(item)
                        if tok:
                            seen_tokens.add(tok)
                if not seen_tokens:
                    missing_count += 1
                    continue
                for tok in seen_tokens:
                    counter[tok] += 1
        elif source == "research_interests":
            qs = faculty_qs if faculty_qs is not None else get_active_public_faculty_queryset()
            for raw_text in qs.values_list("research_interests", flat=True):
                total_records += 1
                if not isinstance(raw_text, str) or not raw_text.strip():
                    missing_count += 1
                    continue
                seen_tokens = set()
                for part in re.split(r"[,;\n|]+", raw_text):
                    tok = _normalize_topic_token(part)
                    if tok:
                        seen_tokens.add(tok)
                if not seen_tokens:
                    missing_count += 1
                    continue
                for tok in seen_tokens:
                    counter[tok] += 1
        else:
            raise ValueError(f"Unsupported topic frequency source: {source!r} (expected 'keywords' or 'research_interests').")

    ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    sliced = ordered[:top_k]
    return {
        "source": source,
        "metric_unit": "UNIQUE_PUBLICATIONS" if source == "keywords" else "FACULTY_MEMBERS",
        "total_records": total_records,
        "records_with_topics": total_records - missing_count,
        "records_missing_topics": missing_count,
        "items": [{"topic": tok, "count": cnt} for tok, cnt in sliced],
        "truncated": len(ordered) > len(sliced),
    }
