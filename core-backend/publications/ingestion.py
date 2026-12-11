"""Phase 7 unified publication ingestion and independent association orchestrator."""

from __future__ import annotations

from typing import Any

from django.db import IntegrityError, transaction
from rest_framework.exceptions import NotFound, ValidationError

from faculty.models import FacultyProfile

from .author_matching import get_active_faculty_profiles, match_authors_to_faculty
from .deduplication import classify_publication_candidate
from .models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor
from .services import _get_constraint_name, normalize_doi, normalize_title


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
        if norm_doi_val and not Publication.objects.filter(normalized_doi=norm_doi_val).exclude(pk=publication.pk).exists():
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
        if not existing_val and incoming_val:
            setattr(publication, field_name, incoming_val)
            updated_fields.append(field_name)

    if not publication.keywords and candidate.get("keywords"):
        publication.keywords = list(candidate["keywords"])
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

    pos_row.faculty = faculty_profile
    pos_row.approval_status = new_approval_status
    pos_row.is_removed = False
    pos_row.save(update_fields=["faculty", "approval_status", "is_removed", "updated_at"])
    return pos_row, True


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

    # Include inactive referenced profiles only if explicitly supplied & validated
    explicit_ids = {
        str(a["faculty_profile_id"])
        for a in authors
        if a.get("faculty_profile_id") is not None
    }
    missing_from_active = explicit_ids - set(profile_by_id.keys())
    if missing_from_active:
        for fp in FacultyProfile.objects.filter(id__in=missing_from_active).select_related("department"):
            profile_by_id[str(fp.id)] = fp
        if len(profile_by_id) < len(explicit_ids):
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

    # Reserve explicit faculty IDs first so confident auto-matches never collide with explicit slots
    for pos_idx, entry in enumerate(authors, start=1):
        pos = entry.get("author_position", pos_idx)
        explicit_fid = entry.get("faculty_profile_id")
        if actor_author_position is not None and pos == actor_author_position:
            used_faculty_ids.add(str(actor_faculty.id))
        elif explicit_fid is not None:
            used_faculty_ids.add(str(explicit_fid))

    for pos_idx, (entry, match_res) in enumerate(zip(authors, match_results), start=1):
        pos = entry.get("author_position", pos_idx)
        name = (entry.get("author_name") or entry.get("name") or "").strip()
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
    actor_author_position: int | None = None,
    verified_orcids: set[str] | None = None,
    verified_openalex_ids: set[str] | None = None,
    fill_missing_metadata_on_reuse: bool = True,
) -> dict[str, Any]:
    """Unified Phase 7 publication ingestion and independent association orchestrator."""
    title = (candidate.get("title") or "").strip()
    if not title:
        raise ValidationError({"title": "title is required."})
    pub_year = candidate.get("publication_year")
    if isinstance(pub_year, bool) or not isinstance(pub_year, int) or pub_year < 1:
        raise ValidationError({"publication_year": "publication_year must be an integer >= 1."})

    raw_authors = candidate.get("authors") or []
    if not raw_authors:
        raise ValidationError({"authors": "At least one author is required."})

    actor_approval_status = (
        ApprovalStatus.APPROVED
        if ingestion_mode == "MANUAL_CREATE"
        else ApprovalStatus.PENDING
    )

    norm_doi_val = normalize_doi(candidate.get("doi"))
    dedup = (
        None
        if confirmed_publication_id is not None
        else classify_publication_candidate(candidate)
    )

    if dedup is not None and dedup["classification"] == "FUZZY_DUPLICATE_CANDIDATE":
        if ingestion_mode != "MANUAL_CREATE":
            return {
                "action": "CONFIRMATION_REQUIRED",
                "classification": "FUZZY_DUPLICATE_CANDIDATE",
                "publication_id": None,
                "requires_confirmation": True,
                "candidates": dedup["candidates"],
                "created_associations": [],
                "preserved_associations": [],
                "ambiguous_authors": [],
                "external_authors": [],
                "warnings": [dedup["reason"]],
            }

    reuse_pub_id = (
        str(confirmed_publication_id)
        if confirmed_publication_id is not None
        else (dedup["matching_publication_id"] if dedup and dedup["safe_to_reuse"] else None)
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
                if fill_missing_metadata_on_reuse:
                    _fill_missing_publication_metadata(
                        publication=pub,
                        candidate=candidate,
                        actor_user=actor_user,
                    )
                assoc, created = _link_or_preserve_faculty_on_reused_pub(
                    publication=pub,
                    faculty_profile=actor_faculty,
                    author_position=actor_author_position,
                    new_approval_status=actor_approval_status,
                )
        except IntegrityError as exc:
            constraint = _get_constraint_name(exc)
            if constraint == "uq_pub_author_faculty":
                assoc = PublicationAuthor.objects.filter(
                    publication_id=reuse_pub_id,
                    faculty=actor_faculty,
                ).first()
                created = False
            elif constraint == "uq_pub_author_position":
                raise ValidationError(
                    {"author_position": "Selected author position is already taken."}
                ) from exc
            else:
                raise

        created_assocs = [str(assoc.id)] if assoc is not None and created else []
        preserved_assocs = [str(assoc.id)] if assoc is not None and not created else []
        return {
            "action": "REUSED",
            "classification": classification_label,
            "publication_id": str(pub.id),
            "requires_confirmation": False,
            "created_associations": created_assocs,
            "preserved_associations": preserved_assocs,
            "ambiguous_authors": [],
            "external_authors": [],
            "warnings": [],
        }

    # Create new canonical Publication + ordered PublicationAuthor rows
    resolved_rows, ambiguous_authors = _resolve_author_links_for_new_publication(
        authors=raw_authors,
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
                )
                if row["faculty"] is not None:
                    created_assocs.append(str(pa.id))
                else:
                    external_authors.append(row["author_name"])

        return {
            "action": "CREATED",
            "classification": "NEW",
            "publication_id": str(pub.id),
            "requires_confirmation": False,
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
