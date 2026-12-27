"""Deterministic relational authorship & co-author queries (Step 7 correction).

Strictly distinguishes:
  - Approved faculty-publication associations (APPROVED, is_removed=False, active faculty/user/dept)
  - Raw listed authorship metadata (ordered PublicationAuthor.author_name matched conservatively)

Never promotes raw authorship into an approved faculty association.
"""

from __future__ import annotations

import re
from typing import Any

from .author_matching import author_names_match_for_slot, normalize_person_name
from .models import ApprovalStatus
from .retrieval import get_active_public_faculty_queryset
from .services import get_public_publications_queryset

_HONORIFIC_PREFIX_RE = re.compile(r"^(?:dr\.?|prof\.?|mr\.?|ms\.?|mrs\.?)\s+", re.IGNORECASE)
_HONORIFIC_SUFFIX_RE = re.compile(r"\b(?:sir|ma'?am|madam)\s*$", re.IGNORECASE)


def clean_faculty_query_name(raw_name: str | None) -> str:
    """Strip conversational suffixes/prefixes like 'Dr.'/'Prof.'/'Sir'/'Ma'am'."""
    if not isinstance(raw_name, str):
        return ""
    cleaned = " ".join(raw_name.split()).strip(" ?.,!;:")
    cleaned = _HONORIFIC_PREFIX_RE.sub("", cleaned).strip(" ?.,!;:")
    cleaned = _HONORIFIC_SUFFIX_RE.sub("", cleaned).strip(" ?.,!;:")
    return cleaned


def resolve_active_faculty_by_name(raw_name: str | None) -> tuple[Any | None, str | None]:
    """Resolve an active public faculty profile unambiguously by name.

    Matches exact normalized name, slot-normalized name, or unique token match
    (e.g., 'Brijesh' -> 'Brijesh S. Bhatt' only when unique).
    """
    cleaned = clean_faculty_query_name(raw_name)
    norm_query = normalize_person_name(cleaned)
    if not norm_query:
        return None, "No faculty name was provided."

    active_profiles = list(get_active_public_faculty_queryset())

    # 1. Exact normalized match
    exact = [p for p in active_profiles if normalize_person_name(p.full_name) == norm_query]
    if len(exact) == 1:
        return exact[0], None
    if len(exact) > 1:
        return None, f"Multiple active faculty profiles matched '{cleaned}'; please specify full name."

    # 2. Slot-normalized match (handles optional middle initial, e.g. 'Brijesh Bhatt' <-> 'Brijesh S. Bhatt')
    slot_matches = [p for p in active_profiles if author_names_match_for_slot(cleaned, p.full_name)]
    if len(slot_matches) == 1:
        return slot_matches[0], None
    if len(slot_matches) > 1:
        return None, f"Multiple active faculty profiles matched '{cleaned}'; please specify full name."

    # 3. Unambiguous given-name / substring token match (e.g. 'Brijesh Sir' -> 'Brijesh S. Bhatt')
    q_tokens = set(norm_query.split())
    token_matches = [
        p
        for p in active_profiles
        if q_tokens.issubset(set(normalize_person_name(p.full_name).split()))
    ]
    if len(token_matches) == 1:
        return token_matches[0], None
    if len(token_matches) > 1:
        return None, f"Multiple active faculty profiles matched '{cleaned}'; please specify full name."

    return None, f"No active public faculty profile matched '{cleaned}'."


def _publication_matches_faculty(pub, profile) -> tuple[bool, bool]:
    """Return (is_approved_match, is_raw_author_match) for a public publication and faculty profile."""
    approved = False
    raw = False
    for author in pub.authors.all():
        if (
            author.faculty_id == profile.id
            and author.approval_status == ApprovalStatus.APPROVED
            and not author.is_removed
        ):
            approved = True
        if author_names_match_for_slot(author.author_name, profile.full_name):
            raw = True
    return approved, raw


def _apply_year_filters(qs, year_filters: dict[str, int] | None):
    if not year_filters:
        return qs
    if "year" in year_filters:
        qs = qs.filter(publication_year=year_filters["year"])
    if "year_from" in year_filters:
        qs = qs.filter(publication_year__gte=year_filters["year_from"])
    if "year_to" in year_filters:
        qs = qs.filter(publication_year__lte=year_filters["year_to"])
    return qs


def get_shared_publications_between(
    faculty_a,
    faculty_b,
    *,
    year_filters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute exact intersection of public publications for two active faculty members.

    Returns separate lists and counts for:
      - approved_shared: both faculty hold APPROVED, non-removed associations.
      - raw_shared: both faculty match ordered PublicationAuthor.author_name metadata.
    """
    qs = _apply_year_filters(get_public_publications_queryset(), year_filters)
    approved_shared: list[Any] = []
    raw_shared: list[Any] = []
    union_map: dict[str, dict[str, Any]] = {}

    for pub in qs:
        a_app, a_raw = _publication_matches_faculty(pub, faculty_a)
        b_app, b_raw = _publication_matches_faculty(pub, faculty_b)

        is_app_shared = a_app and b_app
        is_raw_shared = a_raw and b_raw
        if not is_app_shared and not is_raw_shared:
            continue

        if is_app_shared:
            approved_shared.append(pub)
        if is_raw_shared:
            raw_shared.append(pub)

        pid = str(pub.id)
        if is_app_shared and is_raw_shared:
            match_type = "approved_and_raw"
        elif is_app_shared:
            match_type = "approved_only"
        else:
            match_type = "raw_only"

        union_map[pid] = {
            "publication": pub,
            "match_type": match_type,
            "approved_for_both": is_app_shared,
            "raw_author_for_both": is_raw_shared,
        }

    # Deterministic order: newest year, title, ID
    ordered = sorted(
        union_map.values(),
        key=lambda e: (-e["publication"].publication_year, e["publication"].title, str(e["publication"].id)),
    )
    return {
        "faculty_a": faculty_a,
        "faculty_b": faculty_b,
        "approved_shared_count": len(approved_shared),
        "raw_shared_count": len(raw_shared),
        "approved_shared_ids": [str(p.id) for p in approved_shared],
        "raw_shared_ids": [str(p.id) for p in raw_shared],
        "shared_entries": ordered,
    }


def find_coauthors_for_faculty(
    target_faculty,
    *,
    min_shared: int = 1,
    year_filters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Find active public faculty co-authors of target_faculty using exact relational matching."""
    active_faculty = [
        p for p in get_active_public_faculty_queryset() if p.id != target_faculty.id
    ]
    pubs = list(_apply_year_filters(get_public_publications_queryset(), year_filters))

    coauthor_stats: dict[str, dict[str, Any]] = {}
    for pub in pubs:
        t_app, t_raw = _publication_matches_faculty(pub, target_faculty)
        if not (t_app or t_raw):
            continue

        for other in active_faculty:
            o_app, o_raw = _publication_matches_faculty(pub, other)
            is_app_shared = t_app and o_app
            is_raw_shared = t_raw and o_raw
            if not (is_app_shared or is_raw_shared):
                continue

            oid = str(other.id)
            entry = coauthor_stats.get(oid)
            if entry is None:
                entry = {
                    "faculty": other,
                    "approved_shared_count": 0,
                    "raw_shared_count": 0,
                    "shared_publications": {},
                }
                coauthor_stats[oid] = entry

            pid = str(pub.id)
            if pid not in entry["shared_publications"]:
                if is_app_shared:
                    entry["approved_shared_count"] += 1
                if is_raw_shared:
                    entry["raw_shared_count"] += 1
                entry["shared_publications"][pid] = {
                    "publication": pub,
                    "approved_for_both": is_app_shared,
                    "raw_author_for_both": is_raw_shared,
                }

    qualifying = [
        e
        for e in coauthor_stats.values()
        if max(e["raw_shared_count"], e["approved_shared_count"]) >= min_shared
    ]
    qualifying.sort(
        key=lambda e: (
            -max(e["raw_shared_count"], e["approved_shared_count"]),
            -e["approved_shared_count"],
            e["faculty"].full_name,
            str(e["faculty"].id),
        )
    )
    return {
        "target_faculty": target_faculty,
        "min_shared": min_shared,
        "coauthors": qualifying,
    }


def get_publications_for_faculty(
    profiles: list[Any],
    *,
    year_filters: dict[str, int] | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Return public publications associated with profiles via approved or raw authorship.

    Preserves explicit per-publication distinction ('approved' vs 'raw_only').
    """
    qs = _apply_year_filters(get_public_publications_queryset(), year_filters)
    results: list[dict[str, Any]] = []
    for pub in qs:
        approved_for: list[str] = []
        raw_only_for: list[str] = []
        for prof in profiles:
            is_app, is_raw = _publication_matches_faculty(pub, prof)
            if is_app:
                approved_for.append(prof.full_name)
            elif is_raw:
                raw_only_for.append(prof.full_name)
        if approved_for or raw_only_for:
            results.append(
                {
                    "publication": pub,
                    "approved_for": approved_for,
                    "raw_only_for": raw_only_for,
                    "match_type": "approved" if approved_for else "raw_only",
                }
            )
    results.sort(
        key=lambda e: (
            0 if e["match_type"] == "approved" else 1,
            -e["publication"].publication_year,
            e["publication"].title,
            str(e["publication"].id),
        )
    )
    return results[:limit]


def count_publications_with_multiple_faculty(
    *,
    min_faculty: int = 2,
    year_filters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Count public publications co-authored by >= min_faculty active public faculty.

    Returns separate authoritative counts:
      - approved_count: calculated via DB ORM aggregation over APPROVED, non-removed
        associations belonging to active faculty/user/department.
      - raw_count: distinct public publications where >= min_faculty active public
        faculty match ordered PublicationAuthor.author_name metadata.
    """
    from django.db.models import Count, Q

    qs = _apply_year_filters(get_public_publications_queryset(), year_filters)
    approved_count = (
        qs.annotate(
            approved_fac_cnt=Count(
                "authors__faculty",
                filter=Q(
                    authors__approval_status=ApprovalStatus.APPROVED,
                    authors__is_removed=False,
                    authors__faculty__is_active=True,
                    authors__faculty__user__is_active=True,
                    authors__faculty__department__is_active=True,
                ),
                distinct=True,
            )
        )
        .filter(approved_fac_cnt__gte=min_faculty)
        .distinct()
        .count()
    )

    active_faculty = list(get_active_public_faculty_queryset())
    raw_count = 0
    for pub in qs:
        matched_ids = set()
        for author in pub.authors.all():
            for prof in active_faculty:
                if prof.id in matched_ids:
                    continue
                if author_names_match_for_slot(author.author_name, prof.full_name):
                    matched_ids.add(prof.id)
        if len(matched_ids) >= min_faculty:
            raw_count += 1

    return {
        "min_faculty": min_faculty,
        "approved_count": approved_count,
        "raw_count": raw_count,
    }
