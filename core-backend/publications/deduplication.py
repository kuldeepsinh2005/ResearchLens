"""Phase 6 four-tier publication deduplication classifier and transactional safe merge."""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from typing import Any

from django.db import transaction
from rest_framework.exceptions import NotFound, ValidationError

from .author_matching import normalize_person_name
from .models import Publication, PublicationAuthor
from .services import normalize_doi, normalize_title


def _extract_surname_counts(author_names: list[str]) -> tuple[Counter[str], int]:
    """Return a multiset of normalized surnames and total valid author count."""
    surnames: Counter[str] = Counter()
    total = 0
    for name in author_names:
        norm = normalize_person_name(name)
        if norm:
            surnames[norm.split()[-1]] += 1
            total += 1
    return surnames, total


def _serialize_dedup_candidate(pub: Publication) -> dict[str, Any]:
    return {
        "id": str(pub.id),
        "title": pub.title,
        "doi": pub.doi,
        "normalized_doi": pub.normalized_doi,
        "publication_year": pub.publication_year,
        "venue_name": pub.venue_name,
        "venue_type": pub.venue_type,
        "source_url": pub.source_url,
        "metadata_source": pub.metadata_source,
        "authors": [
            {
                "author_name": author.author_name,
                "author_position": author.author_position,
                "faculty_profile_id": str(author.faculty_id) if author.faculty_id else None,
            }
            for author in sorted(pub.authors.all(), key=lambda a: a.author_position)
        ],
    }


def classify_publication_candidate(
    candidate: dict[str, Any],
    *,
    existing_publications: list[Publication] | None = None,
) -> dict[str, Any]:
    """Classify a normalized publication candidate against canonical publications (read-only)."""
    norm_doi = normalize_doi(candidate.get("doi"))
    norm_title = normalize_title(candidate.get("title"))
    pub_year = candidate.get("publication_year")
    if not isinstance(pub_year, int) or isinstance(pub_year, bool):
        pub_year = None

    cand_author_names = [
        (a.get("name") or a.get("author_name") or "").strip()
        for a in (candidate.get("authors") or [])
        if isinstance(a, dict)
    ]
    cand_surnames, cand_total = _extract_surname_counts([n for n in cand_author_names if n])

    pubs = (
        existing_publications
        if existing_publications is not None
        else list(
            Publication.objects.prefetch_related("authors").order_by("created_at", "id")
        )
    )

    # Tier 1: Exact normalized DOI match
    if norm_doi:
        for pub in pubs:
            if pub.normalized_doi and pub.normalized_doi == norm_doi:
                return {
                    "classification": "EXACT_DOI_MATCH",
                    "matching_publication_id": str(pub.id),
                    "candidate_publication_ids": [str(pub.id)],
                    "candidates": [_serialize_dedup_candidate(pub)],
                    "safe_to_reuse": True,
                    "requires_review": False,
                    "reason": f"Exact normalized DOI match ({norm_doi}).",
                }

    # Tier 2: Unambiguous strong bibliographic match
    strong_matches: list[Publication] = []
    if norm_title and pub_year is not None and cand_total > 0:
        for pub in pubs:
            # Two different non-null DOIs are a hard conflict
            if norm_doi and pub.normalized_doi and norm_doi != pub.normalized_doi:
                continue
            if pub.normalized_title != norm_title or pub.publication_year != pub_year:
                continue
            pub_surnames, pub_total = _extract_surname_counts(
                [a.author_name for a in pub.authors.all()]
            )
            if pub_total == 0:
                continue
            matched_count = sum((cand_surnames & pub_surnames).values())
            overlap = matched_count / max(cand_total, pub_total)
            if overlap >= 0.5:
                strong_matches.append(pub)

    if len(strong_matches) == 1:
        matched = strong_matches[0]
        return {
            "classification": "STRONG_BIBLIOGRAPHIC_MATCH",
            "matching_publication_id": str(matched.id),
            "candidate_publication_ids": [str(matched.id)],
            "candidates": [_serialize_dedup_candidate(matched)],
            "safe_to_reuse": True,
            "requires_review": False,
            "reason": (
                "Exact normalized title, matching publication year, no DOI conflict, "
                "and >=50% author surname overlap."
            ),
        }
    if len(strong_matches) > 1:
        return {
            "classification": "FUZZY_DUPLICATE_CANDIDATE",
            "matching_publication_id": None,
            "candidate_publication_ids": [str(p.id) for p in strong_matches],
            "candidates": [_serialize_dedup_candidate(p) for p in strong_matches],
            "safe_to_reuse": False,
            "requires_review": True,
            "reason": (
                "Multiple canonical publications satisfy strong bibliographic criteria; "
                "human review required."
            ),
        }

    # Tier 3: Fuzzy duplicate candidate (never auto-merged or auto-reused)
    fuzzy_matches: list[Publication] = []
    if norm_title:
        for pub in pubs:
            if not pub.normalized_title:
                continue
            exact_title = pub.normalized_title == norm_title
            if exact_title:
                fuzzy_matches.append(pub)
                continue
            if pub_year is not None and abs(pub.publication_year - pub_year) <= 1:
                if SequenceMatcher(None, norm_title, pub.normalized_title).ratio() >= 0.85:
                    fuzzy_matches.append(pub)

    if fuzzy_matches:
        return {
            "classification": "FUZZY_DUPLICATE_CANDIDATE",
            "matching_publication_id": None,
            "candidate_publication_ids": [str(p.id) for p in fuzzy_matches],
            "candidates": [_serialize_dedup_candidate(p) for p in fuzzy_matches],
            "safe_to_reuse": False,
            "requires_review": True,
            "reason": (
                "Potential duplicate detected by title similarity or conflicting DOI/year; "
                "human review required."
            ),
        }

    # Tier 4: New publication
    return {
        "classification": "NEW",
        "matching_publication_id": None,
        "candidate_publication_ids": [],
        "candidates": [],
        "safe_to_reuse": False,
        "requires_review": False,
        "reason": "No matching canonical publication found.",
    }


def _next_available_position(preferred: int, used_positions: set[int]) -> int:
    pos = max(1, preferred)
    while pos in used_positions:
        pos += 1
    return pos


@transaction.atomic
def merge_publications(
    *,
    source_publication_id,
    target_publication_id,
    user,
) -> dict[str, Any]:
    """Safely merge a confirmed duplicate source publication into target_publication."""
    if str(source_publication_id) == str(target_publication_id):
        raise ValidationError(
            {"target_publication_id": "Source and target publications must be different."}
        )

    ordered_ids = sorted([str(source_publication_id), str(target_publication_id)])
    locked_pubs = {
        str(pub.id): pub
        for pub in Publication.objects.select_for_update().filter(id__in=ordered_ids)
    }
    source_pub = locked_pubs.get(str(source_publication_id))
    target_pub = locked_pubs.get(str(target_publication_id))
    if source_pub is None:
        raise NotFound("Source publication not found.")
    if target_pub is None:
        raise NotFound("Target publication not found.")

    if (
        source_pub.normalized_doi
        and target_pub.normalized_doi
        and source_pub.normalized_doi != target_pub.normalized_doi
    ):
        raise ValidationError(
            {"doi": "Cannot merge publications with conflicting non-null normalized DOIs."}
        )

    # Reconcile missing target metadata without overwriting existing non-empty target fields
    update_fields: list[str] = ["last_updated_by", "updated_at"]
    if not target_pub.doi and source_pub.doi:
        # Clear source DOI first so partial unique uq_publication_normalized_doi is preserved
        copied_doi = source_pub.doi
        source_pub.doi = None
        source_pub.normalized_doi = None
        source_pub.save(update_fields=["doi", "normalized_doi", "updated_at"])
        target_pub.doi = copied_doi
        update_fields.extend(["doi", "normalized_doi"])

    for field_name in (
        "abstract",
        "publication_date",
        "venue_name",
        "venue_type",
        "publisher",
        "paper_url",
        "source_url",
    ):
        target_val = getattr(target_pub, field_name)
        source_val = getattr(source_pub, field_name)
        if not target_val and source_val:
            setattr(target_pub, field_name, source_val)
            update_fields.append(field_name)

    if not target_pub.keywords and source_pub.keywords:
        target_pub.keywords = list(source_pub.keywords)
        update_fields.append("keywords")

    target_pub.last_updated_by = user
    target_pub.save(update_fields=list(dict.fromkeys(update_fields)))

    # Lock and reconcile all PublicationAuthor rows for both publications
    locked_authors = list(
        PublicationAuthor.objects.select_for_update()
        .filter(publication_id__in=[source_pub.id, target_pub.id])
        .order_by("author_position", "created_at", "id")
    )
    target_authors = [a for a in locked_authors if a.publication_id == target_pub.id]
    source_authors = [a for a in locked_authors if a.publication_id == source_pub.id]

    target_faculty_ids = {a.faculty_id for a in target_authors if a.faculty_id is not None}
    target_norm_names = {
        normalize_person_name(a.author_name)
        for a in target_authors
        if normalize_person_name(a.author_name)
    }
    used_positions = {a.author_position for a in target_authors}

    preserved_faculty_count = 0
    transferred_faculty_count = 0
    transferred_external_count = 0
    removed_duplicate_author_count = 0

    for src_author in source_authors:
        if src_author.faculty_id is not None:
            if src_author.faculty_id in target_faculty_ids:
                # Case A: Keep target association and its exact approval_status/is_removed
                src_author.delete()
                preserved_faculty_count += 1
                removed_duplicate_author_count += 1
            else:
                # Case B: Transfer source-only faculty association preserving exact state.
                # If target already has a unique unlinked external slot with the same
                # normalized full name, replace that slot instead of creating a duplicate.
                src_norm_name = normalize_person_name(src_author.author_name)
                matching_ext_slots = (
                    [
                        a
                        for a in target_authors
                        if a.faculty_id is None
                        and normalize_person_name(a.author_name) == src_norm_name
                    ]
                    if src_norm_name
                    else []
                )
                if len(matching_ext_slots) > 1:
                    raise ValidationError(
                        {
                            "authors": (
                                f"Multiple unlinked external author slots on target match "
                                f"'{src_author.author_name}'; resolve ambiguity before merging."
                            )
                        }
                    )
                if len(matching_ext_slots) == 1:
                    ext_slot = matching_ext_slots[0]
                    new_pos = ext_slot.author_position
                    target_authors.remove(ext_slot)
                    ext_slot.delete()
                    removed_duplicate_author_count += 1
                else:
                    new_pos = _next_available_position(src_author.author_position, used_positions)
                    used_positions.add(new_pos)
                target_faculty_ids.add(src_author.faculty_id)
                if src_norm_name:
                    target_norm_names.add(src_norm_name)
                src_author.publication = target_pub
                src_author.author_position = new_pos
                src_author.save(update_fields=["publication", "author_position", "updated_at"])
                transferred_faculty_count += 1
        else:
            # Case C: External author reconciliation
            norm_name = normalize_person_name(src_author.author_name)
            if norm_name and norm_name in target_norm_names:
                src_author.delete()
                removed_duplicate_author_count += 1
            else:
                new_pos = _next_available_position(src_author.author_position, used_positions)
                used_positions.add(new_pos)
                if norm_name:
                    target_norm_names.add(norm_name)
                src_author.publication = target_pub
                src_author.author_position = new_pos
                src_author.save(update_fields=["publication", "author_position", "updated_at"])
                transferred_external_count += 1

    # Delete source publication only after all PROTECT-ed authors are reconciled
    source_id_str = str(source_pub.id)
    source_pub.delete()

    return {
        "merged_source_publication_id": source_id_str,
        "target_publication_id": str(target_pub.id),
        "preserved_target_faculty_count": preserved_faculty_count,
        "transferred_faculty_count": transferred_faculty_count,
        "transferred_external_count": transferred_external_count,
        "removed_duplicate_author_count": removed_duplicate_author_count,
    }
