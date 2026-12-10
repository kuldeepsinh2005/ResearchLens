"""Publication normalization, visibility selectors, and association transition services."""

import re
import unicodedata

from django.core.exceptions import ObjectDoesNotExist
from django.db import transaction
from django.db.models import Prefetch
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


__all__ = [
    "approve_faculty_association",
    "get_faculty_associations_queryset",
    "get_public_publications_queryset",
    "get_visible_faculty_publications_queryset",
    "normalize_doi",
    "normalize_title",
    "reject_faculty_association",
    "remove_faculty_association",
    "restore_faculty_association",
]
