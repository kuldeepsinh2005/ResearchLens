"""Phase 6 four-tier publication deduplication classifier and transactional safe merge."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from django.db import connection, transaction
from django.db.models import Q
from rest_framework.exceptions import NotFound, ValidationError

from .author_matching import normalize_person_name
from .models import DuplicateDecision, Publication, PublicationAuthor, PublicationDuplicateDecision
from .services import normalize_doi, normalize_title


def _normalize_author_list(author_names: list[str]) -> list[str]:
    """Normalize non-empty author names while preserving order and multiplicity."""
    normalized: list[str] = []
    for name in author_names:
        norm = normalize_person_name(name)
        if norm:
            normalized.append(norm)
    return normalized


def _is_defensible_author_variant(norm_a: str, norm_b: str) -> bool:
    """Match exact full names or defensible first/middle initial variants (never surname-only)."""
    if norm_a == norm_b:
        return True
    a_tokens = norm_a.split()
    b_tokens = norm_b.split()
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    # Require identical surname
    if a_tokens[-1] != b_tokens[-1]:
        return False

    # First name must either match exactly or be a defensible initial match
    first_a, first_b = a_tokens[0], b_tokens[0]
    first_ok = first_a == first_b or (
        (len(first_a) == 1 or len(first_b) == 1) and first_a[0] == first_b[0]
    )
    if not first_ok:
        return False

    # Check middle tokens/initials when both names include middle components
    mid_a, mid_b = a_tokens[1:-1], b_tokens[1:-1]
    if mid_a and mid_b:
        if len(mid_a) != len(mid_b):
            return False
        for ma, mb in zip(mid_a, mid_b):
            if ma != mb and not ((len(ma) == 1 or len(mb) == 1) and ma[0] == mb[0]):
                return False
    return True


def _count_compatible_authors(cand_names: list[str], pub_names: list[str]) -> tuple[int, int]:
    """One-to-one conservative author matching returning (exact_matches, initial_variant_matches)."""
    if not cand_names or not pub_names:
        return 0, 0
    remaining_pub = list(range(len(pub_names)))
    exact_matched = 0
    variant_matched = 0
    unmatched_cand: list[int] = []

    # Pass 1: exact normalized full-name matches
    for c_idx, c_norm in enumerate(cand_names):
        found_pos = None
        for pos, p_idx in enumerate(remaining_pub):
            if c_norm == pub_names[p_idx]:
                found_pos = pos
                break
        if found_pos is not None:
            remaining_pub.pop(found_pos)
            exact_matched += 1
        else:
            unmatched_cand.append(c_idx)

    # Pass 2: defensible initial/middle-name variants (cannot independently establish safe reuse)
    for c_idx in unmatched_cand:
        c_norm = cand_names[c_idx]
        found_pos = None
        for pos, p_idx in enumerate(remaining_pub):
            if _is_defensible_author_variant(c_norm, pub_names[p_idx]):
                found_pos = pos
                break
        if found_pos is not None:
            remaining_pub.pop(found_pos)
            variant_matched += 1

    return exact_matched, variant_matched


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
    cand_norm_authors = _normalize_author_list(cand_author_names)
    cand_total = len(cand_norm_authors)
    norm_cand_venue = normalize_title(candidate.get("venue_name"))

    if existing_publications is not None:
        pubs = existing_publications
    else:
        # Exact DB-side prefilter preserving 100% classification parity:
        # - Tier 1 checks exact normalized_doi (handled via direct indexed lookup below).
        # - Tier 2 requires exact normalized_title and publication_year.
        # - Tier 3 checks exact normalized_title (any year) OR |publication_year - pub_year| <= 1.
        if norm_doi:
            exact_doi_pub = (
                Publication.objects.prefetch_related("authors")
                .filter(normalized_doi=norm_doi)
                .order_by("created_at", "id")
                .first()
            )
            if exact_doi_pub is not None:
                return {
                    "classification": "EXACT_DOI_MATCH",
                    "matching_publication_id": str(exact_doi_pub.id),
                    "candidate_publication_ids": [str(exact_doi_pub.id)],
                    "candidates": [_serialize_dedup_candidate(exact_doi_pub)],
                    "safe_to_reuse": True,
                    "requires_review": False,
                    "reason": f"Exact normalized DOI match ({norm_doi}).",
                }
        if not norm_title:
            return {
                "classification": "NEW",
                "matching_publication_id": None,
                "candidate_publication_ids": [],
                "candidates": [],
                "safe_to_reuse": False,
                "requires_review": False,
                "reason": "No matching canonical publication found.",
            }
        cand_filter = Q(normalized_title=norm_title)
        if pub_year is not None:
            cand_filter |= Q(publication_year__in=[pub_year - 1, pub_year, pub_year + 1])
        pubs = list(
            Publication.objects.prefetch_related("authors")
            .filter(cand_filter)
            .order_by("created_at", "id")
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
            norm_pub_venue = normalize_title(pub.venue_name)
            if norm_cand_venue and norm_pub_venue:
                if norm_cand_venue != norm_pub_venue:
                    # Clearly conflicting venues prevent strong automatic reuse
                    continue
                required_author_overlap = 0.5
            else:
                # Missing venue data is never treated as proof of compatibility;
                # require complete (100%) compatible author match.
                required_author_overlap = 1.0

            pub_norm_authors = _normalize_author_list(
                [a.author_name for a in sorted(pub.authors.all(), key=lambda a: a.author_position)]
            )
            pub_total = len(pub_norm_authors)
            if pub_total == 0:
                continue
            exact_matched, _variant_matched = _count_compatible_authors(
                cand_norm_authors, pub_norm_authors
            )
            exact_overlap = exact_matched / max(cand_total, pub_total)
            if exact_overlap >= required_author_overlap:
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
                "Exact normalized title, matching publication year, no DOI or venue conflict, "
                "and sufficient exact normalized full-name author match."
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


class _RetryMergeWithExpandedLocks(Exception):
    """Internal control-flow exception to exit an atomic block cleanly before retrying."""


def merge_publications(
    *,
    source_publication_id,
    target_publication_id,
    user,
    notes: str = "",
) -> dict[str, Any]:
    """Safely merge a confirmed duplicate source publication into target_publication.

    Transaction boundary requirement:
      Call this function outside any existing `transaction.atomic()` block so each
      expand-and-retry attempt runs as an outermost transaction and releases all row
      locks before retrying. If invoked inside an outer atomic block and lock expansion
      is required, a RuntimeError is raised instead of silently retrying.

    Enforces strict global lock ordering using fixed-point expand-and-retry:
      1. Publication rows ordered by id.
      2. PublicationDuplicateDecision rows ordered by id.
      3. PublicationAuthor rows ordered by (author_position, created_at, id).
    """
    from .duplicate_decisions import (
        MAX_CANONICAL_CHAIN_DEPTH,
        MAX_LOCK_ATTEMPTS,
        canonicalize_pair_uuids,
        record_merge_decision_in_tx,
        reevaluate_target_decisions_in_tx,
        resolve_canonical_chain,
        supersede_source_decisions_in_tx,
    )

    source_id_str = str(source_publication_id)
    target_id_str = str(target_publication_id)
    if source_id_str == target_id_str:
        raise ValidationError(
            {"target_publication_id": "Source and target publications must be different."}
        )

    lock_pub_ids: set[str] = {source_id_str, target_id_str}
    # Optional unlocked pre-seed so the common case completes in 1 attempt.
    for a_uuid, b_uuid in (
        PublicationDuplicateDecision.objects.filter(
            decision__in=(
                DuplicateDecision.NEEDS_REVIEW,
                DuplicateDecision.REOPENED,
                DuplicateDecision.DEFERRED,
            )
        )
        .filter(Q(publication_a_uuid=source_id_str) | Q(publication_b_uuid=source_id_str))
        .values_list("publication_a_uuid", "publication_b_uuid")
    ):
        partner = str(b_uuid) if str(a_uuid) == source_id_str else str(a_uuid)
        if partner != target_id_str:
            lock_pub_ids.add(partner)

    in_outer_atomic = connection.in_atomic_block
    for _attempt in range(MAX_LOCK_ATTEMPTS):
        try:
            with transaction.atomic():
                # Level 1: Lock Publication rows ordered explicitly by id
                locked_pubs = {
                    str(pub.id): pub
                    for pub in Publication.objects.select_for_update()
                    .prefetch_related("authors__faculty")
                    .filter(id__in=sorted(lock_pub_ids))
                    .order_by("id")
                }
                source_pub = locked_pubs.get(source_id_str)
                target_pub = locked_pubs.get(target_id_str)
                if source_pub is None:
                    raise NotFound("Source publication not found.")
                if target_pub is None:
                    raise NotFound("Target publication not found.")

                # Level 2: Lock all PublicationDuplicateDecision rows involving source/target ordered by id
                locked_decisions = list(
                    PublicationDuplicateDecision.objects.select_for_update()
                    .filter(
                        Q(publication_a_uuid__in=[source_id_str, target_id_str])
                        | Q(publication_b_uuid__in=[source_id_str, target_id_str])
                    )
                    .order_by("id")
                )

                # Discover & revalidate partner publications from unresolved source rows
                missing_ids: set[str] = set()
                orphaned_partner_ids: set[str] = set()
                resolved_partner_map: dict[str, str | None] = {}

                for row in locked_decisions:
                    a_str = str(row.publication_a_uuid)
                    b_str = str(row.publication_b_uuid)
                    if source_id_str not in (a_str, b_str):
                        continue
                    if row.decision not in (
                        DuplicateDecision.NEEDS_REVIEW,
                        DuplicateDecision.REOPENED,
                        DuplicateDecision.DEFERRED,
                    ):
                        continue
                    partner_id = b_str if a_str == source_id_str else a_str
                    if partner_id == target_id_str:
                        continue

                    status, survivor_id = resolve_canonical_chain(partner_id)
                    if status == "CYCLE":
                        raise ValidationError(
                            {
                                "duplicate_decisions": (
                                    f"Canonical publication chain cycle detected while resolving "
                                    f"partner {partner_id}. Merge aborted; no changes were written."
                                )
                            }
                        )
                    if status == "DEPTH_LIMIT":
                        raise ValidationError(
                            {
                                "duplicate_decisions": (
                                    f"Canonical publication chain exceeded maximum depth "
                                    f"({MAX_CANONICAL_CHAIN_DEPTH}) while resolving partner {partner_id}. "
                                    "Merge aborted; no changes were written."
                                )
                            }
                        )
                    if status == "ORPHANED":
                        orphaned_partner_ids.add(partner_id)
                        continue

                    if partner_id in locked_pubs:
                        if status == "NO_MAPPING":
                            resolved_partner_map[partner_id] = partner_id
                        elif survivor_id == target_id_str:
                            resolved_partner_map[partner_id] = None
                        elif survivor_id in locked_pubs:
                            resolved_partner_map[partner_id] = survivor_id
                        else:
                            missing_ids.add(survivor_id)
                    else:
                        if status == "SURVIVOR":
                            if survivor_id == target_id_str:
                                resolved_partner_map[partner_id] = None
                            elif survivor_id in locked_pubs:
                                resolved_partner_map[partner_id] = survivor_id
                            else:
                                missing_ids.add(survivor_id)
                        else:  # NO_MAPPING
                            if Publication.objects.filter(pk=partner_id).exists():
                                missing_ids.add(partner_id)
                            else:
                                orphaned_partner_ids.add(partner_id)

                if missing_ids:
                    if in_outer_atomic:
                        raise RuntimeError(
                            "merge_publications() cannot expand and retry locks while "
                            "called inside an existing transaction.atomic() block."
                        )
                    lock_pub_ids |= missing_ids
                    raise _RetryMergeWithExpandedLocks()

                if (
                    source_pub.normalized_doi
                    and target_pub.normalized_doi
                    and source_pub.normalized_doi != target_pub.normalized_doi
                ):
                    raise ValidationError(
                        {"doi": "Cannot merge publications with conflicting non-null normalized DOIs."}
                    )

                decisions_by_pair = {
                    (str(d.publication_a_uuid), str(d.publication_b_uuid)): d
                    for d in locked_decisions
                }
                low_uuid, high_uuid = canonicalize_pair_uuids(source_pub.id, target_pub.id)
                ab_existing = decisions_by_pair.get((str(low_uuid), str(high_uuid)))

                # Validate & record A–B decision BEFORE mutating metadata or deleting source_pub
                ab_decision = record_merge_decision_in_tx(
                    source_pub=source_pub,
                    target_pub=target_pub,
                    existing_decision=ab_existing,
                    actor_user=user,
                    notes=notes,
                )
                decisions_by_pair[(str(low_uuid), str(high_uuid))] = ab_decision

                # Supersede unresolved A–C rows before deleting source_pub
                superseded_ids, reeval_targets = supersede_source_decisions_in_tx(
                    source_id_str=source_id_str,
                    target_id_str=target_id_str,
                    locked_decisions=locked_decisions,
                    resolved_partner_map=resolved_partner_map,
                    orphaned_partner_ids=orphaned_partner_ids,
                    actor_user=user,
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

                # Level 3: Lock and reconcile all PublicationAuthor rows ordered deterministically
                locked_authors = list(
                    PublicationAuthor.objects.select_for_update()
                    .filter(publication_id__in=[source_pub.id, target_pub.id])
                    .order_by("author_position", "created_at", "id")
                )
                target_authors = [a for a in locked_authors if a.publication_id == target_pub.id]
                source_authors = [a for a in locked_authors if a.publication_id == source_pub.id]

                target_faculty_map = {a.faculty_id: a for a in target_authors if a.faculty_id is not None}
                target_faculty_ids = set(target_faculty_map.keys())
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
                            # Case A: Keep target association and its exact approval_status/is_removed.
                            # Also remove any unique duplicate unlinked external slot on target with the
                            # same normalized full name.
                            target_linked = target_faculty_map[src_author.faculty_id]
                            candidate_names = {
                                n
                                for n in (
                                    normalize_person_name(target_linked.author_name),
                                    normalize_person_name(src_author.author_name),
                                )
                                if n
                            }
                            dup_ext_slots = [
                                a
                                for a in target_authors
                                if a.faculty_id is None
                                and normalize_person_name(a.author_name) in candidate_names
                            ]
                            if len(dup_ext_slots) > 1:
                                raise ValidationError(
                                    {
                                        "authors": (
                                            f"Multiple unlinked external author slots on target match "
                                            f"'{target_linked.author_name}'; resolve ambiguity before merging."
                                        )
                                    }
                                )
                            if len(dup_ext_slots) == 1:
                                dup_slot = dup_ext_slots[0]
                                target_authors.remove(dup_slot)
                                dup_slot.delete()
                                removed_duplicate_author_count += 1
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
                                new_pos = _next_available_position(
                                    src_author.author_position, used_positions
                                )
                                used_positions.add(new_pos)
                            target_faculty_ids.add(src_author.faculty_id)
                            if src_norm_name:
                                target_norm_names.add(src_norm_name)
                            src_author.publication = target_pub
                            src_author.author_position = new_pos
                            src_author.save(
                                update_fields=["publication", "author_position", "updated_at"]
                            )
                            transferred_faculty_count += 1
                    else:
                        # Case C: External author reconciliation
                        norm_name = normalize_person_name(src_author.author_name)
                        if norm_name and norm_name in target_norm_names:
                            src_author.delete()
                            removed_duplicate_author_count += 1
                        else:
                            new_pos = _next_available_position(
                                src_author.author_position, used_positions
                            )
                            used_positions.add(new_pos)
                            if norm_name:
                                target_norm_names.add(norm_name)
                            src_author.publication = target_pub
                            src_author.author_position = new_pos
                            src_author.save(
                                update_fields=["publication", "author_position", "updated_at"]
                            )
                            transferred_external_count += 1

                # Re-evaluate (target_pub, C) after target metadata & authors are reconciled
                reevaluated_ids = reevaluate_target_decisions_in_tx(
                    target_pub=target_pub,
                    reeval_targets=reeval_targets,
                    locked_pubs=locked_pubs,
                    decisions_by_pair=decisions_by_pair,
                    actor_user=user,
                )

                # Delete source publication only after all PROTECT-ed authors are reconciled
                source_pub.delete()

                return {
                    "merged_source_publication_id": source_id_str,
                    "target_publication_id": str(target_pub.id),
                    "preserved_target_faculty_count": preserved_faculty_count,
                    "transferred_faculty_count": transferred_faculty_count,
                    "transferred_external_count": transferred_external_count,
                    "removed_duplicate_author_count": removed_duplicate_author_count,
                    "decision_id": str(ab_decision.id),
                    "superseded_decision_ids": superseded_ids,
                    "reevaluated_decision_ids": reevaluated_ids,
                }
        except _RetryMergeWithExpandedLocks:
            continue

    raise ValidationError(
        {
            "duplicate_decisions": (
                "Could not acquire consistent merge locks after multiple concurrent changes. "
                "Please retry the merge."
            )
        }
    )
