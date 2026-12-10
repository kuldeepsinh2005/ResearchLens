"""Publication normalization, visibility selectors, and association transition services."""

import re
import unicodedata
import uuid

from django.core.exceptions import ObjectDoesNotExist
from django.db import IntegrityError, transaction
from django.db.models import Max, Prefetch, Q
from rest_framework.exceptions import NotFound, ValidationError


def normalize_doi(doi: str | None) -> str | None:
    """Strip resolver URLs / prefixes, trim whitespace, and lowercase a DOI."""
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower()
    return cleaned or None


def normalize_title(title: str | None) -> str:
    """Unicode-normalize, lowercase, strip punctuation, and collapse whitespace."""
    if not title:
        return ""
    decomposed = unicodedata.normalize("NFKD", title)
    stripped_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    lowercased = stripped_marks.lower()
    no_punct = re.sub(r"[^\w\s]", " ", lowercased)
    no_underscores = no_punct.replace("_", " ")
    collapsed = re.sub(r"\s+", " ", no_underscores).strip()
    return collapsed[:512]


def get_public_publications_queryset():
    """Return canonical publications with ordered authors for repository list/detail."""
    from .models import Publication, PublicationAuthor

    return Publication.objects.prefetch_related(
        Prefetch("authors", queryset=PublicationAuthor.objects.order_by("author_position"))
    ).order_by("-publication_year", "-created_at")


def _parse_int_query_param(raw_value: str | None, field_name: str) -> int | None:
    if raw_value is None:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        val = int(cleaned)
    except ValueError as exc:
        raise ValidationError({field_name: f"{field_name} must be a valid integer."}) from exc
    if val < 1:
        raise ValidationError({field_name: f"{field_name} must be at least 1."})
    return val


def filter_public_publications_queryset(queryset, params):
    """Apply validated public search and filter parameters to a publication queryset."""
    from .models import ApprovalStatus, VenueType

    q = (params.get("q") or "").strip()
    if q:
        queryset = queryset.filter(
            Q(title__icontains=q)
            | Q(normalized_title__icontains=q)
            | Q(doi__icontains=q)
            | Q(normalized_doi__icontains=q)
            | Q(authors__author_name__icontains=q)
        ).distinct()

    year = _parse_int_query_param(params.get("year"), "year")
    year_from = _parse_int_query_param(params.get("year_from"), "year_from")
    year_to = _parse_int_query_param(params.get("year_to"), "year_to")

    if year is not None and (year_from is not None or year_to is not None):
        raise ValidationError(
            {"year": "Cannot combine 'year' with 'year_from' or 'year_to'."}
        )
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ValidationError(
            {"year_from": "'year_from' cannot be greater than 'year_to'."}
        )

    if year is not None:
        queryset = queryset.filter(publication_year=year)
    if year_from is not None:
        queryset = queryset.filter(publication_year__gte=year_from)
    if year_to is not None:
        queryset = queryset.filter(publication_year__lte=year_to)

    venue_type = (params.get("venue_type") or "").strip()
    if venue_type:
        if venue_type not in VenueType.values:
            raise ValidationError(
                {
                    "venue_type": (
                        f"Invalid venue_type. Allowed values: {', '.join(VenueType.values)}."
                    )
                }
            )
        queryset = queryset.filter(venue_type=venue_type)

    department = (params.get("department") or "").strip()
    if department:
        dept_filter = {
            "authors__approval_status": ApprovalStatus.APPROVED,
            "authors__is_removed": False,
            "authors__faculty__is_active": True,
            "authors__faculty__user__is_active": True,
            "authors__faculty__department__is_active": True,
        }
        try:
            dept_filter["authors__faculty__department_id"] = uuid.UUID(department)
        except ValueError:
            dept_filter["authors__faculty__department__code__iexact"] = department
        queryset = queryset.filter(**dept_filter).distinct()

    faculty = (params.get("faculty") or "").strip()
    if faculty:
        try:
            faculty_uuid = uuid.UUID(faculty)
        except ValueError as exc:
            raise ValidationError({"faculty": "faculty must be a valid UUID."}) from exc
        queryset = queryset.filter(
            authors__faculty_id=faculty_uuid,
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
            authors__faculty__is_active=True,
            authors__faculty__user__is_active=True,
            authors__faculty__department__is_active=True,
        ).distinct()

    return queryset


def get_visible_faculty_publications_queryset(faculty_profile):
    """Single source of truth for public profile visibility (APPROVED and is_removed=False)."""
    from .models import ApprovalStatus

    return (
        get_public_publications_queryset()
        .filter(
            authors__faculty=faculty_profile,
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
        )
        .distinct()
    )


def get_faculty_associations_queryset(faculty_profile):
    """Return all PublicationAuthor associations (PENDING/APPROVED/REJECTED) for a faculty member."""
    from .models import PublicationAuthor

    return (
        PublicationAuthor.objects.filter(faculty=faculty_profile)
        .select_related("publication")
        .prefetch_related(
            Prefetch("publication__authors", queryset=PublicationAuthor.objects.order_by("author_position"))
        )
        .order_by("-publication__publication_year", "-created_at")
    )


def _get_locked_association(publication, faculty_profile):
    from .models import PublicationAuthor

    try:
        return PublicationAuthor.objects.select_for_update().get(
            publication=publication,
            faculty=faculty_profile,
        )
    except ObjectDoesNotExist as exc:
        raise NotFound("No association found between your faculty profile and this publication.") from exc


@transaction.atomic
def approve_faculty_association(publication, faculty_profile):
    """Transition caller's association from PENDING or REJECTED to APPROVED."""
    from .models import ApprovalStatus

    link = _get_locked_association(publication, faculty_profile)
    if link.approval_status not in {ApprovalStatus.PENDING, ApprovalStatus.REJECTED}:
        raise ValidationError({"approval_status": "Only PENDING or REJECTED associations can be approved."})
    link.approval_status = ApprovalStatus.APPROVED
    link.save(update_fields=["approval_status", "updated_at"])
    return link


@transaction.atomic
def reject_faculty_association(publication, faculty_profile):
    """Transition caller's association from PENDING to REJECTED."""
    from .models import ApprovalStatus

    link = _get_locked_association(publication, faculty_profile)
    if link.approval_status != ApprovalStatus.PENDING:
        raise ValidationError({"approval_status": "Only PENDING associations can be rejected."})
    link.approval_status = ApprovalStatus.REJECTED
    link.save(update_fields=["approval_status", "updated_at"])
    return link


@transaction.atomic
def remove_faculty_association(publication, faculty_profile):
    """Soft-remove a publication from only the caller's profile (is_removed=True)."""
    link = _get_locked_association(publication, faculty_profile)
    if not link.is_removed:
        link.is_removed = True
        link.save(update_fields=["is_removed", "updated_at"])
    return link


@transaction.atomic
def restore_faculty_association(publication, faculty_profile):
    """Restore a previously removed publication on only the caller's profile (is_removed=False)."""
    link = _get_locked_association(publication, faculty_profile)
    if link.is_removed:
        link.is_removed = False
        link.save(update_fields=["is_removed", "updated_at"])
    return link


def _get_constraint_name(exc: IntegrityError) -> str:
    cause = getattr(exc, "__cause__", None)
    diag = getattr(cause, "diag", None)
    return getattr(diag, "constraint_name", "") or ""


def reuse_existing_publication_for_faculty(
    *,
    publication_id,
    faculty_profile,
    author_position: int | None = None,
    author_name: str | None = None,
):
    """Workflow A: Link caller to an existing canonical publication or return existing link."""
    from .models import ApprovalStatus, Publication, PublicationAuthor

    try:
        with transaction.atomic():
            publication = (
                Publication.objects.select_for_update()
                .filter(pk=publication_id)
                .first()
            )
            if publication is None:
                raise NotFound("Publication not found.")

            existing_for_faculty = (
                PublicationAuthor.objects.select_for_update()
                .filter(publication=publication, faculty=faculty_profile)
                .first()
            )
            if existing_for_faculty is not None:
                return existing_for_faculty

            if author_position is None:
                raise ValidationError(
                    {
                        "author_position": (
                            "author_position is required when linking to an existing publication."
                        )
                    }
                )

            pos_row = (
                PublicationAuthor.objects.select_for_update()
                .filter(publication=publication, author_position=author_position)
                .first()
            )
            if pos_row is not None:
                if pos_row.faculty_id is None:
                    pos_row.faculty = faculty_profile
                    pos_row.approval_status = ApprovalStatus.APPROVED
                    pos_row.is_removed = False
                    pos_row.save(
                        update_fields=[
                            "faculty",
                            "approval_status",
                            "is_removed",
                            "updated_at",
                        ]
                    )
                    return pos_row
                if pos_row.faculty_id == faculty_profile.id:
                    return pos_row
                raise ValidationError(
                    {
                        "author_position": (
                            "This author position is already linked to another faculty member."
                        )
                    }
                )

            max_pos = (
                PublicationAuthor.objects.select_for_update()
                .filter(publication=publication)
                .aggregate(max_p=Max("author_position"))["max_p"]
                or 0
            )
            if author_position != max_pos + 1:
                raise ValidationError(
                    {
                        "author_position": (
                            f"New author_position must equal the next sequential position ({max_pos + 1})."
                        )
                    }
                )

            cleaned_name = (author_name or "").strip()
            if not cleaned_name:
                raise ValidationError(
                    {
                        "author_name": (
                            "author_name is required when appending a new author position."
                        )
                    }
                )

            return PublicationAuthor.objects.create(
                publication=publication,
                faculty=faculty_profile,
                author_name=cleaned_name,
                author_position=author_position,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint == "uq_pub_author_faculty":
            existing = PublicationAuthor.objects.filter(
                publication_id=publication_id,
                faculty=faculty_profile,
            ).first()
            if existing is not None:
                return existing
            raise ValidationError(
                {"detail": "Faculty association already exists for this publication."}
            ) from exc
        if constraint == "uq_pub_author_position":
            raise ValidationError(
                {"author_position": "This author position is already taken."}
            ) from exc
        raise


def create_manual_publication(*, faculty_profile, user, validated_data: dict):
    """Workflow B: Create a new canonical publication and ordered author associations."""
    from faculty.models import FacultyProfile

    from .models import ApprovalStatus, Publication, PublicationAuthor

    data = dict(validated_data)
    authors_data = data.pop("authors")

    doi_val = normalize_doi(data.get("doi"))
    title_val = normalize_title(data.get("title"))
    pub_year = data["publication_year"]

    if doi_val:
        existing = Publication.objects.filter(normalized_doi=doi_val).first()
        if existing is not None:
            raise ValidationError(
                {
                    "doi": "A canonical publication with this DOI already exists.",
                    "existing_publication_id": str(existing.id),
                }
            )
    else:
        existing = Publication.objects.filter(
            normalized_title=title_val,
            publication_year=pub_year,
        ).first()
        if existing is not None:
            raise ValidationError(
                {
                    "title": (
                        "A canonical publication with this normalized title and year already exists."
                    ),
                    "existing_publication_id": str(existing.id),
                }
            )

    referenced_faculty_ids = {
        entry["faculty_profile_id"]
        for entry in authors_data
        if entry.get("faculty_profile_id") is not None
    }
    faculty_map = {
        fp.id: fp
        for fp in FacultyProfile.objects.filter(id__in=referenced_faculty_ids)
    }
    if len(faculty_map) != len(referenced_faculty_ids):
        raise ValidationError(
            {"authors": "One or more referenced faculty_profile_id values do not exist."}
        )

    try:
        with transaction.atomic():
            publication = Publication.objects.create(
                **data,
                last_updated_by=user,
            )
            for entry in authors_data:
                fac_id = entry.get("faculty_profile_id")
                if fac_id is None:
                    fac_obj = None
                    status = None
                elif fac_id == faculty_profile.id:
                    fac_obj = faculty_profile
                    status = ApprovalStatus.APPROVED
                else:
                    fac_obj = faculty_map[fac_id]
                    status = ApprovalStatus.PENDING

                PublicationAuthor.objects.create(
                    publication=publication,
                    faculty=fac_obj,
                    author_name=entry["author_name"],
                    author_position=entry["author_position"],
                    approval_status=status,
                    is_removed=False,
                )
            return publication
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint == "uq_publication_normalized_doi":
            existing = (
                Publication.objects.filter(normalized_doi=doi_val).first()
                if doi_val
                else None
            )
            detail = {"doi": "A canonical publication with this DOI already exists."}
            if existing is not None:
                detail["existing_publication_id"] = str(existing.id)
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


__all__ = [
    "approve_faculty_association",
    "create_manual_publication",
    "filter_public_publications_queryset",
    "get_faculty_associations_queryset",
    "get_public_publications_queryset",
    "get_visible_faculty_publications_queryset",
    "normalize_doi",
    "normalize_title",
    "reject_faculty_association",
    "remove_faculty_association",
    "restore_faculty_association",
    "reuse_existing_publication_for_faculty",
]
