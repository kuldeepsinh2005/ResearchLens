"""On-demand missing metadata enrichment service for existing canonical Publications.

Reuses Crossref/OpenAlex clients (`providers.py`), query builders & field extraction
(`discovery.py`), duplicate/confidence evaluation (`duplicate_engine.py`), and safe
missing-only metadata filling (`ingestion.py`).

Never performs external HTTP requests inside open DB transactions, never overwrites
non-empty existing metadata, preserves `metadata_source` provenance, and triggers
existing post-commit embedding synchronization automatically via `Publication.save()`.
"""

from __future__ import annotations

import logging
from typing import Any

from django.db import transaction
from rest_framework.exceptions import NotFound, PermissionDenied, ValidationError

from accounts.models import UserRole

from .discovery import (
    _build_enrichment_query,
    _build_fallback_title_query,
    _build_provider_queries,
    _derive_provider_results_fallback,
    _extract_fillable_fields,
)
from .duplicate_engine import evaluate_record_pair
from .embedding_sync import PUBLICATION_EMBEDDING_FIELDS
from .ingestion import _fill_missing_publication_metadata
from .models import MetadataSource, Publication, VenueType
from .providers import (
    SUPPORTED_ENRICHMENT_PROVIDERS,
    enrichment_http_client,
    search_enrichment_candidates,
)
from .services import (
    _lock_publication_for_admin,
    _lock_publication_for_faculty,
    assert_admin_can_manage_publication,
    get_canonical_publications_queryset,
    normalize_abstract_text,
    normalize_doi,
    normalize_title,
)

logger = logging.getLogger(__name__)

ENRICHABLE_PUBLICATION_FIELDS = (
    "abstract",
    "doi",
    "keywords",
    "venue_name",
    "venue_type",
    "publisher",
    "publication_date",
    "paper_url",
    "source_url",
)

_SAFE_AUTO_FILL_TIERS = frozenset({"EXACT_DOI_MATCH", "STRONG_BIBLIOGRAPHIC_MATCH"})
MAX_REVIEW_CANDIDATES = 5


def _build_review_candidates(
    *,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    missing_fields: list[str],
) -> list[dict[str, Any]]:
    """Serialize public-safe candidate suggestions that have fillable missing fields."""
    tier_rank = {
        "EXACT_DOI_MATCH": 0,
        "STRONG_BIBLIOGRAPHIC_MATCH": 1,
        "FUZZY_DUPLICATE_CANDIDATE": 2,
    }
    review_items: list[dict[str, Any]] = []
    for cand, pair_eval in pairs:
        fillable = _extract_fillable_fields(missing_fields, cand)
        if not fillable:
            continue
        evidence = pair_eval.get("evidence") or {}
        prov = cand.get("metadata_source") or "UNKNOWN"
        review_items.append(
            {
                "provider": prov,
                "match_tier": pair_eval.get("tier"),
                "requires_review": bool(pair_eval.get("requires_review", True)),
                "summary": pair_eval.get("summary") or "",
                "discrepancies": list(evidence.get("metadata_discrepancies") or []),
                "venue_match": evidence.get("venue_match"),
                "year_diff": evidence.get("year_diff"),
                "candidate": {
                    "title": cand.get("title"),
                    "doi": cand.get("doi"),
                    "publication_year": cand.get("publication_year"),
                    "venue_name": cand.get("venue_name"),
                    "publisher": cand.get("publisher"),
                    "paper_url": cand.get("paper_url"),
                    "source_url": cand.get("source_url"),
                    "metadata_source": prov,
                },
                "fillable_fields": fillable,
                "fields_to_fill": sorted(fillable.keys()),
            }
        )

    review_items.sort(
        key=lambda item: (
            tier_rank.get(item.get("match_tier"), 3),
            -len(item.get("fillable_fields") or {}),
            0 if item.get("provider") == MetadataSource.CROSSREF else 1,
        )
    )
    return review_items[:MAX_REVIEW_CANDIDATES]


def _build_record_from_publication(publication: Publication) -> dict[str, Any]:
    authors = [
        {
            "author_name": a.author_name,
            "name": a.author_name,
            "author_position": a.author_position,
        }
        for a in sorted(publication.authors.all(), key=lambda row: row.author_position)
    ]
    return {
        "title": publication.title,
        "normalized_title": publication.normalized_title,
        "doi": publication.doi,
        "normalized_doi": publication.normalized_doi,
        "abstract": publication.abstract,
        "publication_year": publication.publication_year,
        "publication_date": (
            publication.publication_date.isoformat()
            if publication.publication_date is not None
            else None
        ),
        "venue_name": publication.venue_name,
        "venue_type": publication.venue_type,
        "publisher": publication.publisher,
        "keywords": list(publication.keywords) if isinstance(publication.keywords, list) else [],
        "paper_url": publication.paper_url,
        "source_url": publication.source_url,
        "metadata_source": publication.metadata_source,
        "authors": authors,
    }


def _is_field_populated(publication: Publication, field_name: str) -> bool:
    val = getattr(publication, field_name, None)
    if field_name == "abstract":
        return normalize_abstract_text(val) is not None
    if field_name == "doi":
        return normalize_doi(val) is not None
    if field_name == "keywords":
        return isinstance(val, list) and any(isinstance(k, str) and k.strip() for k in val)
    if field_name == "venue_type":
        return isinstance(val, str) and val in VenueType.values
    if field_name == "publication_date":
        return val is not None
    if isinstance(val, str):
        return bool(val.strip())
    return val is not None


def _assert_actor_can_enrich(publication: Publication, actor_user) -> None:
    role = getattr(actor_user, "role", None)
    if role == UserRole.FACULTY:
        if not getattr(actor_user, "is_active", False):
            raise PermissionDenied("Active faculty privileges are required.")
        profile = getattr(actor_user, "faculty_profile", None)
        if profile is None or not profile.is_active:
            raise PermissionDenied("An active faculty profile is required.")
        if not any(a.faculty_id == profile.id for a in publication.authors.all()):
            raise PermissionDenied(
                "You must be associated with this publication to enrich its metadata."
            )
        return
    assert_admin_can_manage_publication(actor_user, list(publication.authors.all()))


def _lock_publication_for_actor(publication_id, actor_user):
    if getattr(actor_user, "role", None) == UserRole.FACULTY:
        return _lock_publication_for_faculty(publication_id, actor_user)
    return _lock_publication_for_admin(publication_id, actor_user)


def _candidate_work_key(cand: dict[str, Any]) -> tuple[Any, ...]:
    norm_doi = normalize_doi(cand.get("doi"))
    if norm_doi:
        return ("doi", norm_doi)
    return (
        "title_year",
        normalize_title(cand.get("title")) or "",
        cand.get("publication_year") if isinstance(cand.get("publication_year"), int) else None,
    )


def _evaluate_and_select_candidates(
    *,
    record: dict[str, Any],
    raw_candidates: list[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], int]:
    """Return (confident_pairs, low_confidence_pairs, evaluated_count).

    Confident pairs are strictly EXACT_DOI_MATCH or STRONG_BIBLIOGRAPHIC_MATCH with
    `requires_review == False`. Fuzzy or discrepant candidates are never auto-applied.
    """
    confident: list[tuple[dict[str, Any], dict[str, Any]]] = []
    low_confidence: list[dict[str, Any]] = []
    for cand in raw_candidates:
        if not isinstance(cand, dict):
            continue
        pair_eval = evaluate_record_pair(record, cand)
        tier = pair_eval.get("tier")
        if tier in _SAFE_AUTO_FILL_TIERS and not pair_eval.get("requires_review"):
            confident.append((cand, pair_eval))
        elif tier in _SAFE_AUTO_FILL_TIERS or tier == "FUZZY_DUPLICATE_CANDIDATE":
            low_confidence.append({"candidate": cand, "eval": pair_eval})

    # Prefer EXACT_DOI_MATCH over STRONG_BIBLIOGRAPHIC_MATCH, then Crossref before OpenAlex.
    confident.sort(
        key=lambda pair: (
            0 if pair[1].get("tier") == "EXACT_DOI_MATCH" else 1,
            0 if pair[0].get("metadata_source") == MetadataSource.CROSSREF else 1,
        )
    )
    return confident, low_confidence, len(raw_candidates)


def _fetch_provider_candidates(
    record: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Run Crossref & OpenAlex search outside any DB transaction with bounded fallback."""
    lookup_doi = normalize_doi(record.get("doi"))
    lookup_query = None if lookup_doi else _build_enrichment_query(record)
    search_mode = "doi" if lookup_doi else "query"

    if not lookup_doi and not lookup_query:
        return [], [], [], search_mode

    with enrichment_http_client():
        provider_queries = None if lookup_doi else _build_provider_queries(record)
        provider_res = search_enrichment_candidates(
            doi=lookup_doi,
            query=lookup_query,
            provider_queries=provider_queries,
        )
        raw_candidates = list(provider_res.get("candidates") or [])
        warnings = list(provider_res.get("warnings") or [])
        provider_results = provider_res.get("provider_results")
        if not isinstance(provider_results, list) or not provider_results:
            provider_results = _derive_provider_results_fallback(
                providers=SUPPORTED_ENRICHMENT_PROVIDERS,
                warnings=warnings,
                raw_candidates=raw_candidates,
            )

        # If title query missed on a healthy provider, run one bounded title-only fallback.
        if not lookup_doi:
            fallback_query = _build_fallback_title_query(record)
            primary_queries = _build_provider_queries(record)
            confident_now, _, _ = _evaluate_and_select_candidates(
                record=record, raw_candidates=raw_candidates
            )
            providers_matched = {
                c.get("metadata_source") for c, _ in confident_now
            }
            for pr in provider_results:
                fb_prov = pr.get("provider")
                if (
                    pr.get("outcome") not in {"SUCCESS", "EMPTY"}
                    or fb_prov in providers_matched
                    or not fallback_query
                    or fallback_query.lower() == (primary_queries.get(fb_prov) or "").lower()
                ):
                    continue
                fb_res = search_enrichment_candidates(
                    doi=None, query=fallback_query, providers=[fb_prov]
                )
                raw_candidates.extend(fb_res.get("candidates") or [])
                for fb_w in (fb_res.get("warnings") or []):
                    if isinstance(fb_w, dict) and fb_w not in warnings:
                        warnings.append(fb_w)
                fb_pr_list = [
                    entry
                    for entry in (fb_res.get("provider_results") or [])
                    if isinstance(entry, dict) and entry.get("provider") == fb_prov
                ]
                if fb_pr_list and fb_pr_list[0].get("outcome") in {"SUCCESS", "EMPTY"}:
                    provider_results = [
                        fb_pr_list[0] if existing.get("provider") == fb_prov else existing
                        for existing in provider_results
                    ]

    return raw_candidates, warnings, provider_results, search_mode


def enrich_existing_publication_metadata(
    *,
    publication_id,
    actor_user,
    target_fields: tuple[str, ...] | list[str] | None = None,
    require_auth_check: bool = True,
) -> dict[str, Any]:
    """Discover and safely fill missing metadata fields on an existing canonical Publication.

    Returns a structured summary suitable for API responses and frontend rendering.
    """
    pub = get_canonical_publications_queryset().filter(pk=publication_id).first()
    if pub is None:
        raise NotFound("Publication not found.")

    if require_auth_check:
        _assert_actor_can_enrich(pub, actor_user)

    allowed_fields = (
        tuple(f for f in target_fields if f in ENRICHABLE_PUBLICATION_FIELDS)
        if target_fields is not None
        else ENRICHABLE_PUBLICATION_FIELDS
    )
    missing_fields = [f for f in allowed_fields if not _is_field_populated(pub, f)]
    preserved_fields = [f for f in allowed_fields if _is_field_populated(pub, f)]

    base_summary: dict[str, Any] = {
        "status": "NO_MISSING_FIELDS",
        "search_mode": None,
        "updated_fields": [],
        "field_sources": {},
        "preserved_fields": preserved_fields,
        "not_found_fields": [],
        "skipped_ambiguous_fields": [],
        "review_candidates": [],
        "unavailable_providers": [],
        "provider_results": [],
        "warnings": [],
        "match_info": None,
        "embedding_sync_triggered": False,
        "publication_id": str(pub.pk),
    }

    if not missing_fields:
        return base_summary

    record = _build_record_from_publication(pub)
    raw_candidates, warnings, provider_results, search_mode = _fetch_provider_candidates(record)

    unavailable_providers = [
        {
            "provider": pr.get("provider"),
            "outcome": pr.get("outcome"),
            "message": pr.get("message")
            or f"{pr.get('provider')} failed ({pr.get('outcome')}).",
        }
        for pr in provider_results
        if isinstance(pr, dict) and pr.get("outcome") not in {"SUCCESS", "EMPTY", None}
    ]
    failed_provider_names = {entry["provider"] for entry in unavailable_providers}
    all_providers_failed = (
        MetadataSource.CROSSREF in failed_provider_names
        and MetadataSource.OPENALEX in failed_provider_names
    )

    confident_pairs, low_confidence_pairs, evaluated_count = _evaluate_and_select_candidates(
        record=record,
        raw_candidates=raw_candidates,
    )

    base_summary.update(
        {
            "search_mode": search_mode,
            "warnings": warnings,
            "provider_results": provider_results,
            "unavailable_providers": unavailable_providers,
        }
    )

    if not confident_pairs:
        if low_confidence_pairs:
            low_pair_tuples = [
                (entry["candidate"], entry["eval"]) for entry in low_confidence_pairs
            ]
            review_candidates = _build_review_candidates(
                pairs=low_pair_tuples,
                missing_fields=missing_fields,
            )
            if review_candidates:
                status_val = "AMBIGUOUS"
                skipped_ambiguous = list(
                    sorted(
                        {
                            f
                            for rc in review_candidates
                            for f in (rc.get("fields_to_fill") or [])
                        }
                    )
                )
                not_found = [f for f in missing_fields if f not in skipped_ambiguous]
                top_low = low_confidence_pairs[0]["eval"]
                match_info = {
                    "tier": top_low.get("tier"),
                    "summary": top_low.get("summary") or "Candidate match requires manual review.",
                    "candidates_evaluated": evaluated_count,
                    "candidates_accepted": 0,
                }
            else:
                status_val = "PARTIAL_ERROR" if unavailable_providers else "NO_NEW_FIELDS_FOUND"
                skipped_ambiguous = []
                not_found = list(missing_fields)
                top_low = low_confidence_pairs[0]["eval"]
                match_info = {
                    "tier": top_low.get("tier"),
                    "summary": top_low.get("summary") or "Candidate match has no new missing fields.",
                    "candidates_evaluated": evaluated_count,
                    "candidates_accepted": 0,
                }
        elif all_providers_failed:
            review_candidates = []
            status_val = "PROVIDER_ERROR"
            skipped_ambiguous = []
            not_found = list(missing_fields)
            match_info = None
        elif unavailable_providers:
            review_candidates = []
            status_val = "PARTIAL_ERROR"
            skipped_ambiguous = []
            not_found = list(missing_fields)
            match_info = None
        else:
            review_candidates = []
            status_val = "NO_MATCH"
            skipped_ambiguous = []
            not_found = list(missing_fields)
            match_info = {
                "tier": None,
                "summary": "No high-confidence Crossref or OpenAlex match found.",
                "candidates_evaluated": evaluated_count,
                "candidates_accepted": 0,
            }

        base_summary.update(
            {
                "status": status_val,
                "not_found_fields": not_found,
                "skipped_ambiguous_fields": skipped_ambiguous,
                "review_candidates": review_candidates,
                "match_info": match_info,
            }
        )
        return base_summary

    # Guard against multiple distinct high-confidence works.
    distinct_work_keys = {_candidate_work_key(cand) for cand, _ in confident_pairs}
    if len(distinct_work_keys) > 1:
        review_candidates = _build_review_candidates(
            pairs=confident_pairs,
            missing_fields=missing_fields,
        )
        skipped_ambiguous = (
            list(
                sorted(
                    {
                        f
                        for rc in review_candidates
                        for f in (rc.get("fields_to_fill") or [])
                    }
                )
            )
            if review_candidates
            else list(missing_fields)
        )
        base_summary.update(
            {
                "status": "AMBIGUOUS",
                "skipped_ambiguous_fields": skipped_ambiguous,
                "not_found_fields": [
                    f for f in missing_fields if f not in skipped_ambiguous
                ],
                "review_candidates": review_candidates,
                "match_info": {
                    "tier": confident_pairs[0][1].get("tier"),
                    "summary": (
                        f"Found {len(distinct_work_keys)} distinct matching works; "
                        "review and approve the correct candidate's fields manually."
                    ),
                    "candidates_evaluated": evaluated_count,
                    "candidates_accepted": 0,
                },
            }
        )
        return base_summary

    # Safely merge complementary missing fields across accepted providers for the SAME work.
    merge_payload: dict[str, Any] = {}
    proposed_sources: dict[str, str] = {}
    for cand, _pair_eval in confident_pairs:
        prov = cand.get("metadata_source") or "UNKNOWN"
        fillable = _extract_fillable_fields(missing_fields, cand)
        for field_name, val in fillable.items():
            if field_name not in merge_payload:
                merge_payload[field_name] = val
                proposed_sources[field_name] = prov

    top_eval = confident_pairs[0][1]
    match_info = {
        "tier": top_eval.get("tier"),
        "summary": top_eval.get("summary") or "",
        "candidates_evaluated": evaluated_count,
        "candidates_accepted": len(confident_pairs),
    }

    if not merge_payload:
        status_val = "PARTIAL_ERROR" if unavailable_providers else "NO_NEW_FIELDS_FOUND"
        base_summary.update(
            {
                "status": status_val,
                "not_found_fields": list(missing_fields),
                "match_info": match_info,
            }
        )
        return base_summary

    # Re-lock inside a short transaction so concurrent manual edits are never overwritten.
    with transaction.atomic():
        if require_auth_check:
            locked_pub, _ = _lock_publication_for_actor(pub.pk, actor_user)
        else:
            locked_pub = Publication.objects.select_for_update().filter(pk=pub.pk).first()
            if locked_pub is None:
                raise NotFound("Publication not found.")

        raw_updated = _fill_missing_publication_metadata(
            publication=locked_pub,
            candidate=merge_payload,
            actor_user=actor_user,
        )

    # Strip internal audit/derived fields from user-facing field summary.
    updated_fields = [
        f for f in allowed_fields if f in raw_updated
    ]
    field_sources = {f: proposed_sources[f] for f in updated_fields if f in proposed_sources}
    not_found_fields = [f for f in missing_fields if f not in updated_fields]
    # Recompute preserved fields in case a concurrent edit filled something while providers ran.
    fresh_pub = get_canonical_publications_queryset().get(pk=pub.pk)
    preserved_after = [
        f for f in allowed_fields if f not in updated_fields and _is_field_populated(fresh_pub, f)
    ]
    not_found_fields = [f for f in not_found_fields if f not in preserved_after]

    if updated_fields:
        status_val = "UPDATED"
    elif unavailable_providers:
        status_val = "PARTIAL_ERROR"
    else:
        status_val = "NO_NEW_FIELDS_FOUND"

    embedding_sync_triggered = bool(set(updated_fields) & PUBLICATION_EMBEDDING_FIELDS)
    base_summary.update(
        {
            "status": status_val,
            "updated_fields": updated_fields,
            "field_sources": field_sources,
            "preserved_fields": preserved_after,
            "not_found_fields": not_found_fields,
            "match_info": match_info,
            "embedding_sync_triggered": embedding_sync_triggered,
        }
    )
    return base_summary


def apply_approved_publication_metadata(
    *,
    publication_id,
    actor_user,
    approved_fields: Any,
    provider: str | None = None,
) -> dict[str, Any]:
    """Safely apply user-approved candidate fields strictly into still-missing slots.

    Never overwrites existing non-empty values (including concurrent edits), preserves
    original `metadata_source` provenance, enforces duplicate DOI checks, and triggers
    existing post-commit embedding synchronization when embedding-relevant fields change.
    """
    if not isinstance(approved_fields, dict) or not approved_fields:
        raise ValidationError(
            {"approved_fields": "Provide at least one approved missing metadata field to apply."}
        )

    disallowed = sorted(set(approved_fields.keys()) - set(ENRICHABLE_PUBLICATION_FIELDS))
    if disallowed:
        raise ValidationError(
            {
                field: "This field cannot be applied via metadata enrichment approval."
                for field in disallowed
            }
        )

    requested_fields = [f for f in ENRICHABLE_PUBLICATION_FIELDS if f in approved_fields]
    cleaned = _extract_fillable_fields(requested_fields, approved_fields)
    if not cleaned:
        raise ValidationError(
            {"approved_fields": "No valid metadata values were provided for the selected fields."}
        )

    clean_provider = (
        provider.strip().upper()
        if isinstance(provider, str) and provider.strip().upper() in {MetadataSource.CROSSREF, MetadataSource.OPENALEX}
        else "USER_APPROVED"
    )

    with transaction.atomic():
        locked_pub, _ = _lock_publication_for_actor(publication_id, actor_user)
        raw_updated = _fill_missing_publication_metadata(
            publication=locked_pub,
            candidate=cleaned,
            actor_user=actor_user,
        )

    updated_fields = [f for f in ENRICHABLE_PUBLICATION_FIELDS if f in raw_updated]
    fresh_pub = get_canonical_publications_queryset().get(pk=publication_id)
    preserved_fields = [
        f for f in ENRICHABLE_PUBLICATION_FIELDS if f not in updated_fields and _is_field_populated(fresh_pub, f)
    ]
    skipped_already_present = [f for f in cleaned.keys() if f not in updated_fields]
    embedding_sync_triggered = bool(set(updated_fields) & PUBLICATION_EMBEDDING_FIELDS)

    return {
        "status": "UPDATED" if updated_fields else "NO_NEW_FIELDS_FOUND",
        "search_mode": "manual_approval",
        "updated_fields": updated_fields,
        "field_sources": {f: clean_provider for f in updated_fields},
        "preserved_fields": preserved_fields,
        "not_found_fields": [],
        "skipped_ambiguous_fields": [],
        "review_candidates": [],
        "unavailable_providers": [],
        "provider_results": [],
        "warnings": [],
        "match_info": {
            "tier": "USER_APPROVED",
            "summary": (
                f"Applied {len(updated_fields)} user-approved field(s) from {clean_provider}."
                if updated_fields
                else (
                    "Selected field(s) were already present or skipped due to DOI conflict: "
                    f"{', '.join(skipped_already_present)}."
                )
            ),
            "candidates_evaluated": 1,
            "candidates_accepted": 1 if updated_fields else 0,
        },
        "embedding_sync_triggered": embedding_sync_triggered,
        "publication_id": str(publication_id),
    }
