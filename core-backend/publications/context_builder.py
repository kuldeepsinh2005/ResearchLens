"""Read-only retrieval orchestration and bounded context preparation (Step 6).

Reuses existing Step 4/5/5A retrieval services and public visibility querysets.
Never exposes raw embedding vectors, private emails, or unapproved associations.
"""

from __future__ import annotations

from typing import Any

from django.db.models import Count
from rest_framework.exceptions import ValidationError

from .embedding_client import EmbeddingClientError
from .models import ApprovalStatus
from .query_planner import (
    INTENT_ANALYTICS,
    INTENT_COMBINED_DISCOVERY,
    INTENT_FACULTY_DISCOVERY,
    INTENT_PUBLICATION_COMPARE,
    INTENT_PUBLICATION_DISCOVERY,
    INTENT_PUBLICATION_EXPLAIN,
    INTENT_UNSUPPORTED,
)
from .relationships import (
    find_coauthors_for_faculty,
    get_publications_for_faculty,
    get_shared_publications_between,
    resolve_active_faculty_by_name,
)
from .retrieval import (
    count_faculty_fts,
    count_publications_fts,
    get_active_public_faculty_queryset,
    search_faculty_hybrid,
    search_publications_hybrid,
)
from .services import get_public_publications_queryset

DEFAULT_MAX_PUBLICATIONS = 8
MAX_CONTEXT_PUBLICATIONS = 20
DEFAULT_MAX_FACULTY = 5
MAX_CONTEXT_FACULTY = 10


def validate_context_limits(raw_max_pubs: Any = None, raw_max_faculty: Any = None) -> tuple[int, int]:
    """Validate bounded context limits."""
    def _parse(val: Any, name: str, default: int, maximum: int) -> int:
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValidationError({name: f"{name} must be an integer between 1 and {maximum}."})
        if val < 1 or val > maximum:
            raise ValidationError({name: f"{name} must be between 1 and {maximum}."})
        return val

    return (
        _parse(raw_max_pubs, "max_publications", DEFAULT_MAX_PUBLICATIONS, MAX_CONTEXT_PUBLICATIONS),
        _parse(raw_max_faculty, "max_faculty", DEFAULT_MAX_FACULTY, MAX_CONTEXT_FACULTY),
    )


def _evidence_strength_from_item(item: dict[str, Any] | None, *, exact_lookup: bool = False) -> str:
    if exact_lookup:
        return "exact_id"
    if not item:
        return "unknown"
    sources = item.get("sources") or []
    if "fts" in sources and "vector" in sources:
        return "strong"
    if "fts" in sources:
        return "lexical"
    if "vector" in sources:
        return "semantic_only"
    return "unknown"


def _normalize_publication(pub, *, retrieval_meta: dict[str, Any] | None = None, exact_lookup: bool = False) -> tuple[dict[str, Any], list[str]]:
    missing: list[str] = []
    abstract = (pub.abstract or "").strip() or None
    if abstract is None:
        missing.append(f"publication:{pub.id}:abstract")

    authors_sorted = sorted(pub.authors.all(), key=lambda a: a.author_position)
    authors = [
        {"author_name": a.author_name, "author_position": a.author_position}
        for a in authors_sorted
    ]
    approved_faculty = [
        {
            "faculty_id": str(a.faculty_id),
            "full_name": a.faculty.full_name,
            "department_code": a.faculty.department.code,
        }
        for a in authors_sorted
        if (
            a.approval_status == ApprovalStatus.APPROVED
            and not a.is_removed
            and a.faculty_id is not None
            and a.faculty.is_active
            and a.faculty.user.is_active
            and a.faculty.department.is_active
        )
    ]

    keywords = list(pub.keywords) if isinstance(pub.keywords, list) else []
    if not keywords:
        missing.append(f"publication:{pub.id}:keywords")

    retrieval = None
    if retrieval_meta is not None:
        retrieval = {
            "rank": retrieval_meta.get("rank"),
            "rrf_score": retrieval_meta.get("rrf_score"),
            "sources": retrieval_meta.get("sources"),
            "source_ranks": retrieval_meta.get("source_ranks"),
            "fts_score": retrieval_meta.get("fts_score"),
            "vector_similarity": retrieval_meta.get("vector_similarity"),
            "vector_distance": retrieval_meta.get("vector_distance"),
            "evidence_strength": _evidence_strength_from_item(retrieval_meta),
        }
    elif exact_lookup:
        retrieval = {"evidence_strength": "exact_id"}

    return (
        {
            "id": str(pub.id),
            "title": pub.title,
            "publication_year": pub.publication_year,
            "venue_name": pub.venue_name,
            "doi": pub.doi,
            "source_url": pub.source_url,
            "abstract": abstract,
            "abstract_available": abstract is not None,
            "keywords": keywords,
            "authors": authors,
            "approved_faculty": approved_faculty,
            "retrieval": retrieval,
        },
        missing,
    )


def _normalize_faculty(profile, *, retrieval_meta: dict[str, Any] | None = None, associated_pubs: list[dict[str, Any]] | None = None) -> tuple[dict[str, Any], list[str]]:
    missing: list[str] = []
    interests = (profile.research_interests or "").strip() or None
    if interests is None:
        missing.append(f"faculty:{profile.id}:research_interests")

    retrieval = None
    if retrieval_meta is not None:
        retrieval = {
            "rank": retrieval_meta.get("rank"),
            "rrf_score": retrieval_meta.get("rrf_score"),
            "sources": retrieval_meta.get("sources"),
            "source_ranks": retrieval_meta.get("source_ranks"),
            "fts_score": retrieval_meta.get("fts_score"),
            "vector_similarity": retrieval_meta.get("vector_similarity"),
            "vector_distance": retrieval_meta.get("vector_distance"),
            "evidence_strength": _evidence_strength_from_item(retrieval_meta),
        }

    return (
        {
            "id": str(profile.id),
            "full_name": profile.full_name,
            "designation": profile.designation,
            "qualifications": profile.qualifications,
            "research_interests": interests,
            "research_interests_available": interests is not None,
            "department": {
                "code": profile.department.code,
                "name": profile.department.name,
            },
            "associated_publications": associated_pubs or [],
            "retrieval": retrieval,
        },
        missing,
    )


def _execute_analytics(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Execute deterministic, allowlisted, public-visibility-safe ORM aggregations."""
    filters = plan.get("filters") or {}
    metric = filters.get("metric")
    warnings: list[str] = []
    public_qs = get_public_publications_queryset()

    def _apply_year_filters(qs):
        applied_years: dict[str, Any] = {}
        if "year" in filters:
            qs = qs.filter(publication_year=filters["year"])
            applied_years["year"] = filters["year"]
        if "year_from" in filters:
            qs = qs.filter(publication_year__gte=filters["year_from"])
            applied_years["year_from"] = filters["year_from"]
        if "year_to" in filters:
            qs = qs.filter(publication_year__lte=filters["year_to"])
            applied_years["year_to"] = filters["year_to"]
        return qs, applied_years

    if not metric:
        warnings.append("No analytics metric specified.")
        return [], warnings

    if metric == "total_publications":
        count = public_qs.count()
        return (
            [{"metric": "total_publications", "value": count, "filters": {}, "note": "Distinct publicly visible canonical publications."}],
            warnings,
        )

    if metric == "total_faculty":
        count = get_active_public_faculty_queryset().distinct().count()
        return (
            [{"metric": "total_faculty", "value": count, "filters": {}, "note": "Distinct active publicly visible faculty profiles."}],
            warnings,
        )

    if metric == "faculty_by_topic":
        topic = (plan.get("search_query") or "").strip()
        if not topic:
            warnings.append("No topic provided for faculty topic count.")
            return [], warnings
        count = count_faculty_fts(topic)
        return (
            [
                {
                    "metric": "faculty_by_topic",
                    "value": count,
                    "filters": {"topic": topic, "method": "fts"},
                    "note": "Exact DB count of distinct active public faculty matching topic via PostgreSQL FTS.",
                }
            ],
            warnings,
        )

    if metric == "publications_by_year":
        filtered_qs, applied = _apply_year_filters(public_qs)
        rows = (
            filtered_qs.order_by()
            .values("publication_year")
            .annotate(count=Count("id", distinct=True))
            .order_by("-publication_year")
        )
        breakdown = [
            {"year": r["publication_year"], "count": r["count"]}
            for r in rows
        ]
        return (
            [{"metric": "publications_by_year", "value": breakdown, "filters": applied, "note": "Distinct publicly visible publications grouped by year."}],
            warnings,
        )

    if metric == "publications_in_year":
        qs, applied = _apply_year_filters(public_qs)
        return (
            [{"metric": "publications_in_year", "value": qs.count(), "filters": applied, "note": "Distinct publicly visible canonical publications."}],
            warnings,
        )

    if metric == "faculty_publication_count":
        faculty_name = (plan.get("entities") or {}).get("faculty_name") or plan.get("search_query") or ""
        if not faculty_name:
            warnings.append("No faculty name provided for publication count.")
            return [], warnings

        matched = list(
            get_active_public_faculty_queryset().filter(full_name__icontains=faculty_name)[:2]
        )
        if not matched:
            warnings.append(f"No active public faculty profile matched '{faculty_name}'.")
            return [], warnings
        if len(matched) > 1:
            warnings.append(
                f"Multiple active faculty profiles matched '{faculty_name}'; please specify full name."
            )
            return [], warnings

        profile = matched[0]
        qs = public_qs.filter(
            authors__faculty=profile,
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
        )
        qs, applied_years = _apply_year_filters(qs)
        applied = {"faculty_id": str(profile.id), "faculty_name": profile.full_name, **applied_years}
        count = qs.distinct().count()
        return (
            [
                {
                    "metric": "faculty_publication_count",
                    "value": count,
                    "filters": applied,
                    "note": "Distinct APPROVED, non-removed public publications for this faculty member.",
                }
            ],
            warnings,
        )

    if metric == "shared_publications_count":
        names = (plan.get("entities") or {}).get("faculty_names") or []
        if len(names) != 2:
            warnings.append("Two faculty names are required for shared publication count.")
            return [], warnings
        fac_a, err_a = resolve_active_faculty_by_name(names[0])
        fac_b, err_b = resolve_active_faculty_by_name(names[1])
        if err_a:
            warnings.append(err_a)
        if err_b:
            warnings.append(err_b)
        if fac_a is None or fac_b is None:
            return [], warnings
        year_filters = {k: filters[k] for k in ("year", "year_from", "year_to") if k in filters}
        shared = get_shared_publications_between(fac_a, fac_b, year_filters=year_filters)
        titles_detail = [
            {
                "id": str(e["publication"].id),
                "title": e["publication"].title,
                "publication_year": e["publication"].publication_year,
                "match_type": e["match_type"],
            }
            for e in shared["shared_entries"]
        ]
        return (
            [
                {
                    "metric": "shared_publications_count",
                    "value": shared["raw_shared_count"],
                    "approved_shared_count": shared["approved_shared_count"],
                    "raw_shared_count": shared["raw_shared_count"],
                    "shared_publications": titles_detail,
                    "filters": {
                        "faculty_a": fac_a.full_name,
                        "faculty_b": fac_b.full_name,
                        **year_filters,
                    },
                    "note": (
                        "Exact DB intersection of distinct publicly visible publications. "
                        "'raw_shared_count' counts matching ordered author metadata; "
                        "'approved_shared_count' counts only APPROVED, non-removed associations for both faculty."
                    ),
                }
            ],
            warnings,
        )

    if metric == "faculty_coauthors":
        target_name = (plan.get("entities") or {}).get("faculty_name") or plan.get("search_query") or ""
        target_fac, err = resolve_active_faculty_by_name(target_name)
        if err or target_fac is None:
            warnings.append(err or "Could not resolve target faculty profile.")
            return [], warnings
        min_shared = int(filters.get("min_shared", 1) or 1)
        year_filters = {k: filters[k] for k in ("year", "year_from", "year_to") if k in filters}
        coauth = find_coauthors_for_faculty(
            target_fac, min_shared=min_shared, year_filters=year_filters
        )
        summary = [
            {
                "faculty_id": str(c["faculty"].id),
                "full_name": c["faculty"].full_name,
                "raw_shared_count": c["raw_shared_count"],
                "approved_shared_count": c["approved_shared_count"],
                "shared_titles": [
                    {
                        "id": str(sp["publication"].id),
                        "title": sp["publication"].title,
                        "publication_year": sp["publication"].publication_year,
                        "approved_for_both": sp["approved_for_both"],
                        "raw_author_for_both": sp["raw_author_for_both"],
                    }
                    for sp in c["shared_publications"].values()
                ],
            }
            for c in coauth["coauthors"]
        ]
        return (
            [
                {
                    "metric": "faculty_coauthors",
                    "value": summary,
                    "filters": {
                        "faculty_name": target_fac.full_name,
                        "min_shared": min_shared,
                        **year_filters,
                    },
                    "note": (
                        "Exact DB co-author relationships across publicly visible publications. "
                        "Distinguishes raw author metadata matches from APPROVED faculty associations."
                    ),
                }
            ],
            warnings,
        )

    if metric == "publications_by_topic":
        topic = (plan.get("search_query") or "").strip()
        if not topic:
            warnings.append("No topic provided for topic count.")
            return [], warnings
        exact_count = count_publications_fts(
            topic,
            year=filters.get("year"),
            year_from=filters.get("year_from"),
            year_to=filters.get("year_to"),
        )
        applied = {"topic": topic, "method": "fts"}
        for key in ("year", "year_from", "year_to"):
            if key in filters:
                applied[key] = filters[key]
        return (
            [
                {
                    "metric": "publications_by_topic",
                    "value": exact_count,
                    "filters": applied,
                    "note": "Exact DB count of distinct publicly visible publications matching topic via PostgreSQL FTS.",
                }
            ],
            warnings,
        )

    warnings.append(f"Unsupported analytics metric: {metric}.")
    return [], warnings


def execute_plan_and_build_context(
    plan: dict[str, Any],
    *,
    max_publications: int = DEFAULT_MAX_PUBLICATIONS,
    max_faculty: int = DEFAULT_MAX_FACULTY,
) -> dict[str, Any]:
    """Execute a validated read-only plan and return normalized, bounded evidence context."""
    intent = plan["intent"]
    search_query = (plan.get("search_query") or "").strip()
    entities = plan.get("entities") or {}
    pub_ids = entities.get("publication_ids") or []
    fac_ids = entities.get("faculty_ids") or []

    publications_out: list[dict[str, Any]] = []
    seen_pub_ids: set[str] = set()
    faculty_out: list[dict[str, Any]] = []
    seen_fac_ids: set[str] = set()
    analytics_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    missing_data: list[str] = []
    retrieval_methods: list[str] = []
    requires_clarification = bool(plan.get("requires_clarification"))

    def _add_pub(pub, meta=None, exact=False):
        pid = str(pub.id)
        if pid in seen_pub_ids or len(publications_out) >= max_publications:
            return
        seen_pub_ids.add(pid)
        norm, miss = _normalize_publication(pub, retrieval_meta=meta, exact_lookup=exact)
        publications_out.append(norm)
        missing_data.extend(miss)

    if intent == INTENT_PUBLICATION_DISCOVERY and fac_ids:
        # Resolve validated faculty references strictly through active public faculty queryset.
        retrieval_methods.append("faculty_reference_publications")
        active_faculty = list(
            get_active_public_faculty_queryset().filter(id__in=fac_ids)
        )
        active_map = {str(p.id): p for p in active_faculty}
        valid_profiles = []
        for fid in fac_ids:
            if fid in active_map:
                valid_profiles.append(active_map[fid])
            else:
                warnings.append(f"Faculty reference {fid} was not found or is not publicly active.")
        if valid_profiles:
            filters = plan.get("filters") or {}
            year_filters = {k: filters[k] for k in ("year", "year_from", "year_to") if k in filters}
            rel_entries = get_publications_for_faculty(
                valid_profiles, year_filters=year_filters, limit=max_publications
            )
            for entry in rel_entries:
                _add_pub(entry["publication"], exact=True)
                if publications_out and publications_out[-1]["id"] == str(entry["publication"].id):
                    publications_out[-1]["association_match_type"] = entry["match_type"]
            for prof in valid_profiles[:max_faculty]:
                norm, miss = _normalize_faculty(prof)
                faculty_out.append(norm)
                missing_data.extend(miss)
        else:
            requires_clarification = True
            warnings.append(
                "None of the referenced faculty profiles could be resolved or are publicly available."
            )

    elif intent == INTENT_PUBLICATION_DISCOVERY and search_query:
        try:
            hybrid = search_publications_hybrid(search_query, limit=max_publications)
            retrieval_methods.append("publication_hybrid")
            warnings.extend(hybrid["warnings"])
            for item in hybrid["results"]:
                _add_pub(item["publication"], meta=item)
        except EmbeddingClientError as exc:
            warnings.append(f"Publication retrieval failed ({exc.code}).")
        except Exception:
            warnings.append("Publication retrieval encountered an unexpected error.")

    elif intent in {INTENT_PUBLICATION_EXPLAIN, INTENT_PUBLICATION_COMPARE}:
        if pub_ids:
            retrieval_methods.append("exact_publication_id")
            pubs = list(get_public_publications_queryset().filter(id__in=pub_ids))
            pub_map = {str(p.id): p for p in pubs}
            for pid in pub_ids:
                if pid in pub_map:
                    _add_pub(pub_map[pid], exact=True)
                else:
                    warnings.append(f"Publication {pid} was not found or is not publicly visible.")
            if intent == INTENT_PUBLICATION_COMPARE and len(publications_out) < 2:
                requires_clarification = True
                warnings.append("Two publicly visible publications are required for comparison.")
        elif search_query:
            requires_clarification = True
            warnings.append("No publication UUID was specified; returning candidate matches for clarification.")
            try:
                hybrid = search_publications_hybrid(
                    search_query, limit=2 if intent == INTENT_PUBLICATION_COMPARE else 1
                )
                retrieval_methods.append("publication_hybrid")
                warnings.extend(hybrid["warnings"])
                for item in hybrid["results"]:
                    _add_pub(item["publication"], meta=item)
            except Exception:
                warnings.append("Could not retrieve candidate publications.")

    elif intent == INTENT_FACULTY_DISCOVERY and search_query:
        try:
            hybrid = search_faculty_hybrid(search_query, limit=max_faculty)
            retrieval_methods.append("faculty_hybrid")
            warnings.extend(hybrid["warnings"])
            for item in hybrid["results"]:
                prof = item["faculty"]
                fid = str(prof.id)
                if fid in seen_fac_ids or len(faculty_out) >= max_faculty:
                    continue
                seen_fac_ids.add(fid)
                norm, miss = _normalize_faculty(prof, retrieval_meta=item)
                faculty_out.append(norm)
                missing_data.extend(miss)
        except Exception:
            warnings.append("Faculty retrieval encountered an unexpected error.")

    elif intent == INTENT_COMBINED_DISCOVERY and search_query:
        # Execute branches independently so failure in one preserves evidence from the other.
        try:
            fac_hybrid = search_faculty_hybrid(search_query, limit=max_faculty)
            retrieval_methods.append("faculty_hybrid")
            warnings.extend(fac_hybrid["warnings"])
            for item in fac_hybrid["results"]:
                prof = item["faculty"]
                fid = str(prof.id)
                if fid in seen_fac_ids or len(faculty_out) >= max_faculty:
                    continue
                seen_fac_ids.add(fid)
                # Fetch approved, non-removed public publications directly for this faculty member.
                fac_pubs = list(
                    get_public_publications_queryset()
                    .filter(
                        authors__faculty=prof,
                        authors__approval_status=ApprovalStatus.APPROVED,
                        authors__is_removed=False,
                    )
                    .distinct()[:3]
                )
                assoc_refs = [
                    {
                        "id": str(fp.id),
                        "title": fp.title,
                        "publication_year": fp.publication_year,
                    }
                    for fp in fac_pubs
                ]
                for fp in fac_pubs:
                    _add_pub(fp, exact=False)
                norm, miss = _normalize_faculty(
                    prof, retrieval_meta=item, associated_pubs=assoc_refs
                )
                faculty_out.append(norm)
                missing_data.extend(miss)
        except Exception:
            warnings.append("Faculty retrieval branch failed in combined query.")

        try:
            pub_hybrid = search_publications_hybrid(search_query, limit=max_publications)
            retrieval_methods.append("publication_hybrid")
            warnings.extend(pub_hybrid["warnings"])
            for item in pub_hybrid["results"]:
                _add_pub(item["publication"], meta=item)
        except Exception:
            warnings.append("Publication retrieval branch failed in combined query.")

    elif intent == INTENT_ANALYTICS:
        retrieval_methods.append("orm_analytics")
        analytics_out, a_warnings = _execute_analytics(plan)
        warnings.extend(a_warnings)
        # Hydrate referenced publications & faculty so follow-ups can resolve UUIDs cleanly.
        for item in analytics_out:
            if item["metric"] == "shared_publications_count":
                shared_ids = [sp["id"] for sp in (item.get("shared_publications") or [])]
                if shared_ids:
                    pub_map = {str(p.id): p for p in get_public_publications_queryset().filter(id__in=shared_ids)}
                    for sp in item.get("shared_publications") or []:
                        if sp["id"] in pub_map:
                            _add_pub(pub_map[sp["id"]], exact=True)
                            if publications_out and publications_out[-1]["id"] == sp["id"]:
                                publications_out[-1]["association_match_type"] = sp["match_type"]
            elif item["metric"] == "faculty_coauthors":
                # Place identified co-authors first so follow-up "that co-author" resolves deterministically.
                coauthor_ids = [c["faculty_id"] for c in (item.get("value") or [])]
                if coauthor_ids:
                    fac_map = {str(p.id): p for p in get_active_public_faculty_queryset().filter(id__in=coauthor_ids)}
                    for fid in coauthor_ids[:max_faculty]:
                        if fid in fac_map and fid not in seen_fac_ids:
                            seen_fac_ids.add(fid)
                            norm, miss = _normalize_faculty(fac_map[fid])
                            faculty_out.append(norm)
                            missing_data.extend(miss)
                shared_ids = []
                for c in item.get("value") or []:
                    for st in c.get("shared_titles") or []:
                        if st["id"] not in shared_ids:
                            shared_ids.append(st["id"])
                if shared_ids:
                    pub_map = {str(p.id): p for p in get_public_publications_queryset().filter(id__in=shared_ids)}
                    for sid in shared_ids[:max_publications]:
                        if sid in pub_map:
                            _add_pub(pub_map[sid], exact=True)

    elif intent == INTENT_UNSUPPORTED:
        pass

    evidence_count = len(publications_out) + len(faculty_out) + len(analytics_out)
    if intent == INTENT_PUBLICATION_COMPARE:
        evidence_sufficient = len(publications_out) >= 2
    elif intent == INTENT_PUBLICATION_EXPLAIN:
        evidence_sufficient = len(publications_out) >= 1 and not requires_clarification
    elif intent == INTENT_UNSUPPORTED:
        evidence_sufficient = False
    else:
        evidence_sufficient = evidence_count > 0

    return {
        "question": plan["original_question"],
        "intent": intent,
        "retrieval_methods": retrieval_methods,
        "warnings": warnings,
        "publications": publications_out,
        "faculty": faculty_out,
        "analytics": analytics_out,
        "evidence_ids": {
            "publications": [p["id"] for p in publications_out],
            "faculty": [f["id"] for f in faculty_out],
        },
        "evidence_count": evidence_count,
        "evidence_sufficient": evidence_sufficient,
        "missing_data": missing_data,
        "requires_clarification": requires_clarification,
    }
