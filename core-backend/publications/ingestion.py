"""Phase 7 unified publication ingestion and independent association orchestrator."""

from __future__ import annotations

import uuid
from typing import Any

from django.db import IntegrityError, transaction
from rest_framework.exceptions import NotFound, ValidationError

from faculty.models import FacultyProfile

from .author_matching import author_names_match_for_slot, get_active_faculty_profiles, match_authors_to_faculty
from .deduplication import classify_publication_candidate
from .duplicate_engine import classify_candidate
from .models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor
from .services import (
    _get_constraint_name,
    is_faculty_suppressed_on_slot,
    normalize_abstract_text,
    normalize_doi,
    remove_faculty_suppression,
)


def _validate_and_normalize_authors(
    *,
    raw_authors: Any,
    actor_faculty: FacultyProfile,
    actor_author_position: int | None,
    ingestion_mode: str,
) -> list[dict[str, Any]]:
    """Validate ordered authors, non-boolean sequential 1..N positions, and importer identity."""
    if not isinstance(raw_authors, list) or not raw_authors:
        raise ValidationError({"authors": "At least one author is required."})

    if actor_author_position is not None:
        if (
            isinstance(actor_author_position, bool)
            or not isinstance(actor_author_position, int)
            or actor_author_position < 1
            or actor_author_position > len(raw_authors)
        ):
            raise ValidationError(
                {
                    "author_position": (
                        f"Selected author_position {actor_author_position} must be an integer between 1 and {len(raw_authors)}."
                    )
                }
            )

    normalized: list[dict[str, Any]] = []
    seen_positions: set[int] = set()
    seen_faculty_ids: set[str] = set()
    actor_positions_in_list: list[int] = []

    for idx, entry in enumerate(raw_authors, start=1):
        if not isinstance(entry, dict):
            raise ValidationError({"authors": f"Author entry #{idx} must be an object."})

        name = (entry.get("author_name") or entry.get("name") or "").strip()
        if not name:
            raise ValidationError({"authors": f"Author name at position {idx} cannot be blank."})
        if len(name) > 200:
            raise ValidationError({"authors": f"Author name at position {idx} exceeds 200 characters."})

        pos = entry.get("author_position", idx)
        if isinstance(pos, bool) or not isinstance(pos, int) or pos < 1:
            raise ValidationError({"authors": f"author_position at index {idx} must be an integer >= 1."})
        if pos in seen_positions:
            raise ValidationError({"authors": f"Duplicate author_position {pos} in author list."})
        seen_positions.add(pos)

        raw_fid = entry.get("faculty_profile_id")
        norm_fid: str | None = None
        if raw_fid is not None:
            try:
                norm_fid = str(uuid.UUID(str(raw_fid).strip()))
            except (ValueError, AttributeError) as exc:
                raise ValidationError(
                    {"authors": f"Invalid UUID for faculty_profile_id at position {pos}."}
                ) from exc
            if norm_fid in seen_faculty_ids:
                raise ValidationError({"authors": f"Duplicate faculty_profile_id '{norm_fid}' in author list."})
            seen_faculty_ids.add(norm_fid)
            if norm_fid == str(actor_faculty.id):
                actor_positions_in_list.append(pos)

        normalized.append(
            {
                **entry,
                "name": name,
                "author_name": name,
                "author_position": pos,
                "faculty_profile_id": norm_fid,
            }
        )

    if sorted(seen_positions) != list(range(1, len(normalized) + 1)):
        raise ValidationError({"authors": "Author positions must be sequential starting from 1."})

    if len(actor_positions_in_list) > 1:
        raise ValidationError({"authors": "Importing faculty member cannot be linked to multiple author positions."})

    normalized.sort(key=lambda a: a["author_position"])

    if actor_author_position is not None:
        entry_at_pos = normalized[actor_author_position - 1]
        entry_fid = entry_at_pos.get("faculty_profile_id")
        if entry_fid is not None and entry_fid != str(actor_faculty.id):
            raise ValidationError(
                {"authors": "Conflicting faculty_profile_id at your confirmed author position."}
            )
        if actor_positions_in_list and actor_positions_in_list[0] != actor_author_position:
            raise ValidationError(
                {"authors": "Conflicting author_position confirmations for importing faculty member."}
            )
    elif ingestion_mode == "MANUAL_CREATE" and not actor_positions_in_list:
        raise ValidationError(
            {"authors": "Submitting faculty member must be linked to an author position."}
        )

    return normalized


def _fill_missing_publication_metadata(
    *,
    publication: Publication,
    candidate: dict[str, Any],
    actor_user,
) -> list[str]:
    """Fill only genuinely blank metadata fields on an existing canonical publication."""
    updated_fields: list[str] = []

    raw_doi = (candidate.get("doi") or "").strip() or None
    if not publication.doi and raw_doi:
        norm_doi_val = normalize_doi(raw_doi)
        if (
            norm_doi_val
            and not Publication.objects.filter(normalized_doi=norm_doi_val)
            .exclude(pk=publication.pk)
            .exists()
        ):
            publication.doi = raw_doi
            publication.normalized_doi = norm_doi_val
            updated_fields.extend(["doi", "normalized_doi"])

    for field_name in (
        "abstract",
        "publication_date",
        "venue_name",
        "venue_type",
        "publisher",
        "paper_url",
        "source_url",
    ):
        existing_val = getattr(publication, field_name)
        incoming_val = candidate.get(field_name)
        if field_name == "abstract":
            existing_blank = normalize_abstract_text(existing_val) is None
            incoming_val = normalize_abstract_text(incoming_val)
        else:
            if isinstance(incoming_val, str):
                incoming_val = incoming_val.strip() or None
            existing_blank = (
                not existing_val.strip()
                if isinstance(existing_val, str)
                else not existing_val
            )
        if existing_blank and incoming_val:
            setattr(publication, field_name, incoming_val)
            updated_fields.append(field_name)

    if not publication.keywords and candidate.get("keywords"):
        cleaned_keywords = [
            str(k).strip()
            for k in candidate["keywords"]
            if isinstance(k, str) and k.strip()
        ]
        if cleaned_keywords:
            publication.keywords = cleaned_keywords
            updated_fields.append("keywords")

    if updated_fields:
        publication.last_updated_by = actor_user
        updated_fields.extend(["last_updated_by", "updated_at"])
        publication.save(update_fields=list(dict.fromkeys(updated_fields)))

    return updated_fields


def _link_or_preserve_faculty_on_reused_pub(
    *,
    publication: Publication,
    faculty_profile: FacultyProfile,
    author_position: int | None,
    new_approval_status: str,
    expected_author_name: str | None = None,
    actor_user=None,
    allow_explicit_reclaim: bool = False,
) -> tuple[PublicationAuthor | None, bool]:
    """Preserve an existing (publication, faculty) row or link an unlinked slot without resetting state."""
    existing = (
        PublicationAuthor.objects.select_for_update()
        .filter(publication=publication, faculty=faculty_profile)
        .first()
    )
    if existing is not None:
        return existing, False

    if author_position is None:
        return None, False

    pos_row = (
        PublicationAuthor.objects.select_for_update()
        .filter(publication=publication, author_position=author_position)
        .first()
    )
    if pos_row is None:
        raise ValidationError(
            {
                "author_position": (
                    f"Selected author_position {author_position} does not exist on publication {publication.id}."
                )
            }
        )
    if pos_row.faculty_id == faculty_profile.id:
        return pos_row, False
    if pos_row.faculty_id is not None:
        raise ValidationError(
            {
                "author_position": (
                    f"Author position {author_position} on publication {publication.id} "
                    "is already linked to another faculty member."
                )
            }
        )

    if expected_author_name is not None:
        if not author_names_match_for_slot(expected_author_name, pos_row.author_name):
            raise ValidationError(
                {
                    "author_position": (
                        f"Candidate author '{expected_author_name}' does not match canonical author "
                        f"'{pos_row.author_name}' at position {author_position}."
                    )
                }
            )

    if is_faculty_suppressed_on_slot(pos_row, faculty_profile.id):
        if not allow_explicit_reclaim:
            return None, False
        remove_faculty_suppression(pos_row, faculty_profile.id)

    pos_row.faculty = faculty_profile
    pos_row.approval_status = new_approval_status
    pos_row.is_removed = False
    pos_row.updated_by = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)
    pos_row.save(
        update_fields=[
            "faculty",
            "approval_status",
            "is_removed",
            "unclaimed_faculty_ids",
            "updated_by",
            "updated_at",
        ]
    )
    return pos_row, True


def _reconcile_coauthors_on_reused_pub(
    *,
    publication: Publication,
    authors: list[dict[str, Any]],
    actor_faculty: FacultyProfile,
    verified_orcids: set[str] | None,
    verified_openalex_ids: set[str] | None,
    actor_user=None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Link confidently matched co-authors onto matching unlinked slots without altering existing states."""
    active_profiles = get_active_faculty_profiles()
    profile_by_id = {str(p.id): p for p in active_profiles}

    existing_rows = list(
        PublicationAuthor.objects.select_for_update()
        .filter(publication=publication)
        .order_by("author_position")
    )
    row_by_pos = {r.author_position: r for r in existing_rows}
    used_faculty_ids = {str(r.faculty_id) for r in existing_rows if r.faculty_id is not None}

    match_results = match_authors_to_faculty(
        authors,
        faculty_profiles=active_profiles,
        verified_orcids=verified_orcids,
        verified_openalex_ids=verified_openalex_ids,
    )

    created_ids: list[str] = []
    preserved_ids: list[str] = []
    ambiguous_authors: list[dict[str, Any]] = []

    for entry, match_res in zip(authors, match_results):
        pos = entry["author_position"]
        explicit_fid = entry.get("faculty_profile_id")
        target_fid: str | None = None

        if explicit_fid and explicit_fid != str(actor_faculty.id):
            target_fid = explicit_fid
        elif match_res["outcome"] == "CONFIDENT_MATCH":
            target_fid = match_res["matched_faculty_profile_id"]
        elif match_res["outcome"] == "AMBIGUOUS_MATCH":
            ambiguous_authors.append(match_res)

        if not target_fid or target_fid == str(actor_faculty.id):
            continue

        if target_fid in used_faculty_ids:
            existing_co = next((r for r in existing_rows if str(r.faculty_id) == target_fid), None)
            if existing_co is not None:
                preserved_ids.append(str(existing_co.id))
            continue

        pos_row = row_by_pos.get(pos)
        if pos_row is None or pos_row.faculty_id is not None:
            continue

        if not author_names_match_for_slot(pos_row.author_name, entry["author_name"]):
            continue

        if is_faculty_suppressed_on_slot(pos_row, target_fid):
            continue

        fac_obj = profile_by_id.get(target_fid)
        if fac_obj is None:
            fac_obj = FacultyProfile.objects.filter(pk=target_fid).first()
        if fac_obj is None:
            continue

        pos_row.faculty = fac_obj
        pos_row.approval_status = ApprovalStatus.PENDING
        pos_row.is_removed = False
        pos_row.updated_by = actor_user
        pos_row.save(update_fields=["faculty", "approval_status", "is_removed", "updated_by", "updated_at"])
        used_faculty_ids.add(target_fid)
        created_ids.append(str(pos_row.id))

    return created_ids, preserved_ids, ambiguous_authors


def _resolve_author_links_for_new_publication(
    *,
    authors: list[dict[str, Any]],
    actor_faculty: FacultyProfile,
    actor_author_position: int | None,
    actor_approval_status: str,
    verified_orcids: set[str] | None,
    verified_openalex_ids: set[str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Combine explicit faculty links with Phase 5 cross-department author matching."""
    active_profiles = get_active_faculty_profiles()
    profile_by_id = {str(p.id): p for p in active_profiles}

    explicit_ids = {
        str(a["faculty_profile_id"])
        for a in authors
        if a.get("faculty_profile_id") is not None
    }
    missing_from_active = explicit_ids - set(profile_by_id.keys())
    if missing_from_active:
        for fp in FacultyProfile.objects.filter(id__in=missing_from_active).select_related("department"):
            profile_by_id[str(fp.id)] = fp
        missing_still = explicit_ids - set(profile_by_id.keys())
        if missing_still:
            raise ValidationError(
                {"authors": "One or more referenced faculty_profile_id values do not exist."}
            )

    match_results = match_authors_to_faculty(
        authors,
        faculty_profiles=active_profiles,
        verified_orcids=verified_orcids,
        verified_openalex_ids=verified_openalex_ids,
    )

    resolved_rows: list[dict[str, Any]] = []
    ambiguous_authors: list[dict[str, Any]] = []
    used_faculty_ids: set[str] = set()

    for entry in authors:
        pos = entry["author_position"]
        explicit_fid = entry.get("faculty_profile_id")
        if actor_author_position is not None and pos == actor_author_position:
            used_faculty_ids.add(str(actor_faculty.id))
        elif explicit_fid is not None:
            used_faculty_ids.add(str(explicit_fid))

    for entry, match_res in zip(authors, match_results):
        pos = entry["author_position"]
        name = entry["author_name"]
        explicit_fid = entry.get("faculty_profile_id")

        if actor_author_position is not None and pos == actor_author_position:
            resolved_rows.append(
                {
                    "faculty": actor_faculty,
                    "author_name": name,
                    "author_position": pos,
                    "approval_status": actor_approval_status,
                }
            )
            continue

        if explicit_fid is not None:
            fac_obj = profile_by_id[str(explicit_fid)]
            status_val = (
                actor_approval_status
                if fac_obj.id == actor_faculty.id
                else ApprovalStatus.PENDING
            )
            resolved_rows.append(
                {
                    "faculty": fac_obj,
                    "author_name": name,
                    "author_position": pos,
                    "approval_status": status_val,
                }
            )
            continue

        if match_res["outcome"] == "CONFIDENT_MATCH":
            matched_id = match_res["matched_faculty_profile_id"]
            if matched_id and matched_id not in used_faculty_ids and matched_id in profile_by_id:
                used_faculty_ids.add(matched_id)
                fac_obj = profile_by_id[matched_id]
                status_val = (
                    actor_approval_status
                    if fac_obj.id == actor_faculty.id
                    else ApprovalStatus.PENDING
                )
                resolved_rows.append(
                    {
                        "faculty": fac_obj,
                        "author_name": name,
                        "author_position": pos,
                        "approval_status": status_val,
                    }
                )
                continue

        if match_res["outcome"] == "AMBIGUOUS_MATCH":
            ambiguous_authors.append(match_res)

        resolved_rows.append(
            {
                "faculty": None,
                "author_name": name,
                "author_position": pos,
                "approval_status": None,
            }
        )

    return resolved_rows, ambiguous_authors


def ingest_publication_candidate(
    *,
    candidate: dict[str, Any],
    actor_faculty: FacultyProfile,
    actor_user,
    ingestion_mode: str = "DISCOVERY_IMPORT",
    confirmed_publication_id=None,
    allow_fuzzy_as_new: bool = False,
    actor_author_position: int | None = None,
    verified_orcids: set[str] | None = None,
    verified_openalex_ids: set[str] | None = None,
    fill_missing_metadata_on_reuse: bool = True,
    validate_position_against_canonical: bool = False,
    use_centralized_dedup: bool = False,
) -> dict[str, Any]:
    """Unified Phase 7 publication ingestion and independent association orchestrator."""
    title = (candidate.get("title") or "").strip()
    if not title:
        raise ValidationError({"title": "title is required."})
    pub_year = candidate.get("publication_year")
    if isinstance(pub_year, bool) or not isinstance(pub_year, int) or pub_year < 1:
        raise ValidationError({"publication_year": "publication_year must be an integer >= 1."})

    normalized_authors = _validate_and_normalize_authors(
        raw_authors=candidate.get("authors"),
        actor_faculty=actor_faculty,
        actor_author_position=(
            None
            if (confirmed_publication_id is not None and validate_position_against_canonical)
            else actor_author_position
        ),
        ingestion_mode=ingestion_mode,
    )

    actor_approval_status = (
        ApprovalStatus.APPROVED
        if ingestion_mode == "MANUAL_CREATE"
        else ApprovalStatus.PENDING
    )

    norm_doi_val = normalize_doi(candidate.get("doi"))
    dedup = (
        classify_candidate({**candidate, "authors": normalized_authors})
        if use_centralized_dedup
        else (
            None
            if confirmed_publication_id is not None
            else classify_publication_candidate(
                {**candidate, "authors": normalized_authors}
            )
        )
    )

    if use_centralized_dedup and confirmed_publication_id is not None and dedup is not None:
        is_discrepant_doi = (
            dedup["classification"] == "EXACT_DOI_MATCH" and bool(dedup.get("requires_review"))
        )
        if is_discrepant_doi or str(confirmed_publication_id) not in dedup["candidate_publication_ids"]:
            warning_msg = (
                dedup["reason"]
                if is_discrepant_doi
                else "Confirmed publication no longer matches this candidate against current repository state."
            )
            return {
                "action": "CONFIRMATION_REQUIRED",
                "classification": dedup["classification"],
                "publication_id": None,
                "safe_to_reuse": False,
                "requires_review": True,
                "requires_confirmation": True,
                "candidates": dedup["candidates"],
                "evidence": dedup.get("evidence"),
                "created_associations": [],
                "preserved_associations": [],
                "ambiguous_authors": [],
                "external_authors": [],
                "warnings": [warning_msg],
            }

    if confirmed_publication_id is None and dedup is not None and dedup.get("requires_review"):
        is_fuzzy_allowed_new = (
            dedup["classification"] == "FUZZY_DUPLICATE_CANDIDATE"
            and (ingestion_mode == "MANUAL_CREATE" or allow_fuzzy_as_new)
        )
        if not is_fuzzy_allowed_new:
            return {
                "action": "CONFIRMATION_REQUIRED",
                "classification": dedup["classification"],
                "publication_id": None,
                "safe_to_reuse": False,
                "requires_review": True,
                "requires_confirmation": True,
                "candidates": dedup["candidates"],
                "evidence": dedup.get("evidence"),
                "created_associations": [],
                "preserved_associations": [],
                "ambiguous_authors": [],
                "external_authors": [],
                "warnings": [dedup["reason"]],
            }

    # In MANUAL_CREATE mode, an EXACT_DOI_MATCH discovered at ingestion time must be
    # rejected BEFORE entering the reuse branch so no association side effects occur.
    if (
        ingestion_mode == "MANUAL_CREATE"
        and confirmed_publication_id is None
        and dedup is not None
        and dedup.get("classification") == "EXACT_DOI_MATCH"
    ):
        return {
            "action": "CONFIRMATION_REQUIRED",
            "classification": dedup["classification"],
            "publication_id": None,
            "safe_to_reuse": False,
            "requires_review": True,
            "requires_confirmation": True,
            "candidates": dedup["candidates"],
            "evidence": dedup.get("evidence"),
            "created_associations": [],
            "preserved_associations": [],
            "ambiguous_authors": [],
            "external_authors": [],
            "warnings": [dedup["reason"]],
        }

    # In MANUAL_CREATE mode, never silently auto-reuse EXACT_DOI_MATCH or
    # STRONG_BIBLIOGRAPHIC_MATCH: faculty must never get an unintended association
    # side effect or silent reuse on manual creation.
    allow_auto_reuse = not (
        ingestion_mode == "MANUAL_CREATE"
        and dedup is not None
        and dedup.get("classification")
        in ("EXACT_DOI_MATCH", "STRONG_BIBLIOGRAPHIC_MATCH")
    )
    reuse_pub_id = (
        str(confirmed_publication_id)
        if confirmed_publication_id is not None
        else (
            dedup["matching_publication_id"]
            if allow_auto_reuse and dedup and dedup["safe_to_reuse"] and not dedup.get("requires_review")
            else None
        )
    )
    classification_label = (
        "CONFIRMED_REUSE"
        if confirmed_publication_id is not None
        else (dedup["classification"] if dedup else "NEW")
    )

    if reuse_pub_id is not None:
        try:
            with transaction.atomic():
                pub = Publication.objects.select_for_update().filter(pk=reuse_pub_id).first()
                if pub is None:
                    raise NotFound("Confirmed canonical publication not found.")
                if norm_doi_val and pub.normalized_doi and norm_doi_val != pub.normalized_doi:
                    raise ValidationError(
                        {"doi": "Candidate DOI conflicts with the target canonical publication."}
                    )
                if use_centralized_dedup:
                    locked_dedup = classify_candidate(
                        {**candidate, "authors": normalized_authors}
                    )
                    is_discrepant_doi = (
                        locked_dedup["classification"] == "EXACT_DOI_MATCH"
                        and bool(locked_dedup.get("requires_review"))
                    )
                    target_still_matches = (
                        str(pub.id) in locked_dedup["candidate_publication_ids"]
                    )
                    unconfirmed_unsafe = (
                        confirmed_publication_id is None
                        and not (
                            locked_dedup["safe_to_reuse"]
                            and not locked_dedup.get("requires_review")
                        )
                    )
                    if is_discrepant_doi or not target_still_matches or unconfirmed_unsafe:
                        warning_msg = (
                            locked_dedup["reason"]
                            if (is_discrepant_doi or unconfirmed_unsafe)
                            else "Selected publication no longer matches this candidate under current repository state."
                        )
                        return {
                            "action": "CONFIRMATION_REQUIRED",
                            "classification": locked_dedup["classification"],
                            "publication_id": None,
                            "safe_to_reuse": False,
                            "requires_review": True,
                            "requires_confirmation": True,
                            "candidates": locked_dedup["candidates"],
                            "evidence": locked_dedup.get("evidence"),
                            "created_associations": [],
                            "preserved_associations": [],
                            "ambiguous_authors": [],
                            "external_authors": [],
                            "warnings": [warning_msg],
                        }
                    dedup = locked_dedup
                if fill_missing_metadata_on_reuse:
                    _fill_missing_publication_metadata(
                        publication=pub,
                        candidate=candidate,
                        actor_user=actor_user,
                    )
                expected_actor_name = (
                    actor_faculty.full_name
                    if (
                        confirmed_publication_id is not None
                        and validate_position_against_canonical
                        and actor_author_position is not None
                    )
                    else (
                        normalized_authors[actor_author_position - 1]["author_name"]
                        if actor_author_position is not None
                        else None
                    )
                )
                assoc, created = _link_or_preserve_faculty_on_reused_pub(
                    publication=pub,
                    faculty_profile=actor_faculty,
                    author_position=actor_author_position,
                    new_approval_status=actor_approval_status,
                    expected_author_name=expected_actor_name,
                    actor_user=actor_user,
                    allow_explicit_reclaim=False,
                )
                co_created, co_preserved, ambiguous_authors = _reconcile_coauthors_on_reused_pub(
                    publication=pub,
                    authors=normalized_authors,
                    actor_faculty=actor_faculty,
                    verified_orcids=verified_orcids,
                    verified_openalex_ids=verified_openalex_ids,
                    actor_user=actor_user,
                )
        except IntegrityError as exc:
            constraint = _get_constraint_name(exc)
            if constraint == "uq_pub_author_faculty":
                assoc = PublicationAuthor.objects.filter(
                    publication_id=reuse_pub_id,
                    faculty=actor_faculty,
                ).first()
                created = False
                co_created, co_preserved, ambiguous_authors = [], [], []
            elif constraint == "uq_pub_author_position":
                raise ValidationError(
                    {"author_position": "Selected author position is already taken."}
                ) from exc
            else:
                raise

        created_assocs = ([str(assoc.id)] if assoc is not None and created else []) + co_created
        preserved_assocs = ([str(assoc.id)] if assoc is not None and not created else []) + co_preserved
        return {
            "action": "REUSED",
            "classification": classification_label,
            "publication_id": str(pub.id),
            "safe_to_reuse": bool(dedup["safe_to_reuse"]) if dedup else True,
            "requires_review": bool(dedup.get("requires_review")) if dedup else False,
            "requires_confirmation": False,
            "evidence": dedup.get("evidence") if (use_centralized_dedup and dedup) else None,
            "created_associations": created_assocs,
            "preserved_associations": preserved_assocs,
            "ambiguous_authors": ambiguous_authors,
            "external_authors": [],
            "warnings": [],
        }

    # Create new canonical Publication + ordered PublicationAuthor rows
    resolved_rows, ambiguous_authors = _resolve_author_links_for_new_publication(
        authors=normalized_authors,
        actor_faculty=actor_faculty,
        actor_author_position=actor_author_position,
        actor_approval_status=actor_approval_status,
        verified_orcids=verified_orcids,
        verified_openalex_ids=verified_openalex_ids,
    )

    try:
        with transaction.atomic():
            pub = Publication.objects.create(
                title=title,
                doi=candidate.get("doi"),
                abstract=candidate.get("abstract"),
                publication_year=pub_year,
                publication_date=candidate.get("publication_date"),
                venue_name=candidate.get("venue_name"),
                venue_type=candidate.get("venue_type"),
                publisher=candidate.get("publisher"),
                keywords=candidate.get("keywords") or [],
                paper_url=candidate.get("paper_url"),
                source_url=candidate.get("source_url") or "",
                metadata_source=candidate.get("metadata_source") or MetadataSource.MANUAL,
                last_updated_by=actor_user,
            )
            created_assocs: list[str] = []
            external_authors: list[str] = []
            for row in resolved_rows:
                pa = PublicationAuthor.objects.create(
                    publication=pub,
                    faculty=row["faculty"],
                    author_name=row["author_name"],
                    author_position=row["author_position"],
                    approval_status=row["approval_status"],
                    is_removed=False,
                    updated_by=actor_user if row["faculty"] is not None else None,
                )
                if row["faculty"] is not None:
                    created_assocs.append(str(pa.id))
                else:
                    external_authors.append(row["author_name"])

        return {
            "action": "CREATED",
            "classification": "NEW",
            "publication_id": str(pub.id),
            "safe_to_reuse": False,
            "requires_review": False,
            "requires_confirmation": False,
            "evidence": dedup.get("evidence") if (use_centralized_dedup and dedup) else None,
            "created_associations": created_assocs,
            "preserved_associations": [],
            "ambiguous_authors": ambiguous_authors,
            "external_authors": external_authors,
            "warnings": [],
        }
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint == "uq_publication_normalized_doi":
            winning_pub = (
                Publication.objects.filter(normalized_doi=norm_doi_val).first()
                if norm_doi_val
                else None
            )
            if winning_pub is not None and ingestion_mode != "MANUAL_CREATE":
                if use_centralized_dedup:
                    race_dedup = classify_candidate({**candidate, "authors": normalized_authors})
                    if not (race_dedup["safe_to_reuse"] and not race_dedup.get("requires_review")):
                        return {
                            "action": "CONFIRMATION_REQUIRED",
                            "classification": race_dedup["classification"],
                            "publication_id": None,
                            "safe_to_reuse": False,
                            "requires_review": True,
                            "requires_confirmation": True,
                            "candidates": race_dedup["candidates"],
                            "evidence": race_dedup.get("evidence"),
                            "created_associations": [],
                            "preserved_associations": [],
                            "ambiguous_authors": [],
                            "external_authors": [],
                            "warnings": [race_dedup["reason"]],
                        }
                return ingest_publication_candidate(
                    candidate=candidate,
                    actor_faculty=actor_faculty,
                    actor_user=actor_user,
                    ingestion_mode=ingestion_mode,
                    confirmed_publication_id=winning_pub.id,
                    actor_author_position=actor_author_position,
                    verified_orcids=verified_orcids,
                    verified_openalex_ids=verified_openalex_ids,
                    fill_missing_metadata_on_reuse=fill_missing_metadata_on_reuse,
                    use_centralized_dedup=use_centralized_dedup,
                )
            detail = {"doi": "A canonical publication with this DOI already exists."}
            if winning_pub is not None:
                detail["existing_publication_id"] = str(winning_pub.id)
            raise ValidationError(detail) from exc
        if constraint == "uq_pub_author_faculty":
            raise ValidationError(
                {"authors": "Duplicate faculty member in author list."}
            ) from exc
        if constraint == "uq_pub_author_position":
            raise ValidationError(
                {"authors": "Duplicate author_position in author list."}
            ) from exc
        raise
