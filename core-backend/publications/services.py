"""Publication normalization, visibility selectors, and association transition services."""

import html
import re
import unicodedata
import uuid

from django.core.exceptions import ObjectDoesNotExist
from django.db import IntegrityError, transaction
from django.db.models import Max, Prefetch, Q
from rest_framework import status as drf_status
from rest_framework.exceptions import APIException, NotFound, PermissionDenied, ValidationError


class ConflictError(APIException):
    """HTTP 409 Conflict exception for occupied or concurrently claimed author slots."""

    status_code = drf_status.HTTP_409_CONFLICT
    default_detail = "Conflict with current resource state."
    default_code = "conflict"


def normalize_doi(doi: str | None) -> str | None:
    """Strip resolver URLs / prefixes, trim whitespace, and lowercase a DOI."""
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower()
    return cleaned or None


def _unescape_text_entities(value: str) -> str:
    """Decode single/double-encoded HTML entities and LaTeX escaped ampersands safely."""
    current = value
    for _ in range(3):
        decoded = html.unescape(current)
        if decoded == current:
            break
        current = decoded
    return current.replace(r"\&", "&")


_ABSTRACT_TITLE_TAG_RE = re.compile(
    r"<\s*(?:jats:)?(?:title|h[1-6])\b[^>]*>\s*abstract\s*[:\-–—]?\s*<\s*/\s*(?:jats:)?(?:title|h[1-6])\s*>",
    flags=re.IGNORECASE,
)
_SCRIPT_STYLE_RE = re.compile(
    r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_XML_HTML_TAG_RE = re.compile(r"<[^>]+>")
_UNCLOSED_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:_-]*(?:\s[^<>]*)?$")
_ABSTRACT_PREFIX_RE = re.compile(r"^\s*abstract\s*[:\-–—]\s*", flags=re.IGNORECASE)
_HAS_ALNUM_RE = re.compile(r"[^\W_]", flags=re.UNICODE)


def normalize_abstract_text(value: str | None) -> str | None:
    """Normalize JATS/XML/HTML-encoded abstract text into clean, readable plain text.

    Returns None for missing, non-string, empty, markup-only, or unusable values.
    """
    if not isinstance(value, str):
        return None
    text = value.replace("\u00a0", " ")
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _ABSTRACT_TITLE_TAG_RE.sub(" ", text)
    text = _XML_HTML_TAG_RE.sub(" ", text)
    text = _unescape_text_entities(text)
    # Re-run after entity decoding to strip escaped tags like &lt;jats:p&gt;...&lt;/jats:p&gt;.
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _ABSTRACT_TITLE_TAG_RE.sub(" ", text)
    text = _XML_HTML_TAG_RE.sub(" ", text)
    text = _UNCLOSED_TAG_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _ABSTRACT_PREFIX_RE.sub("", text).strip()
    if not text or not _HAS_ALNUM_RE.search(text):
        return None
    return text


def normalize_title(title: str | None) -> str:
    """Decode entities, unicode-normalize, lowercase, strip punctuation, and collapse whitespace."""
    if not title:
        return ""
    unescaped = _unescape_text_entities(title)
    decomposed = unicodedata.normalize("NFKD", unescaped)
    stripped_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    lowercased = stripped_marks.lower()
    no_punct = re.sub(r"[^\w\s]", " ", lowercased)
    no_underscores = no_punct.replace("_", " ")
    collapsed = re.sub(r"\s+", " ", no_underscores).strip()
    return collapsed


def get_canonical_publications_queryset():
    """Return all canonical publications with ordered authors (for internal/authorized workflows)."""
    from .models import Publication, PublicationAuthor

    return Publication.objects.prefetch_related(
        Prefetch(
            "authors",
            queryset=PublicationAuthor.objects.select_related(
                "faculty", "faculty__user", "faculty__department"
            ).order_by("author_position"),
        )
    ).order_by("-publication_year", "-created_at")


def get_public_publications_queryset():
    """Return publicly visible canonical publications with at least one active APPROVED association."""
    from .models import ApprovalStatus

    return (
        get_canonical_publications_queryset()
        .filter(
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
            authors__faculty__is_active=True,
            authors__faculty__user__is_active=True,
            authors__faculty__department__is_active=True,
        )
        .distinct()
    )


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


def filter_public_publications_queryset(queryset, params, *, enforce_public_visibility: bool = True):
    """Apply validated search and filter parameters to a publication queryset."""
    from .models import ApprovalStatus, VenueType

    q = (params.get("q") or "").strip()
    if q:
        q_filter = (
            Q(title__icontains=q)
            | Q(doi__icontains=q)
            | Q(authors__author_name__icontains=q)
        )
        norm_q_title = normalize_title(q)
        if norm_q_title:
            q_filter |= Q(normalized_title__icontains=norm_q_title)
        norm_q_doi = normalize_doi(q)
        if norm_q_doi:
            q_filter |= Q(normalized_doi__icontains=norm_q_doi)
        queryset = queryset.filter(q_filter).distinct()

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
    faculty = (params.get("faculty") or "").strip()
    if department or faculty:
        author_filter: dict = {}
        if enforce_public_visibility:
            author_filter.update(
                {
                    "authors__approval_status": ApprovalStatus.APPROVED,
                    "authors__is_removed": False,
                    "authors__faculty__is_active": True,
                    "authors__faculty__user__is_active": True,
                    "authors__faculty__department__is_active": True,
                }
            )
        if department:
            try:
                author_filter["authors__faculty__department_id"] = uuid.UUID(department)
            except ValueError:
                author_filter["authors__faculty__department__code__iexact"] = department
        if faculty:
            try:
                author_filter["authors__faculty_id"] = uuid.UUID(faculty)
            except ValueError as exc:
                raise ValidationError({"faculty": "faculty must be a valid UUID."}) from exc
        queryset = queryset.filter(**author_filter).distinct()

    if not enforce_public_visibility:
        visibility = (params.get("visibility") or "").strip().upper()
        if visibility:
            public_pub_q = Q(
                authors__approval_status=ApprovalStatus.APPROVED,
                authors__is_removed=False,
                authors__faculty__is_active=True,
                authors__faculty__user__is_active=True,
                authors__faculty__department__is_active=True,
            )
            if visibility == "PUBLIC":
                queryset = queryset.filter(public_pub_q).distinct()
            elif visibility == "NON_PUBLIC":
                queryset = queryset.exclude(public_pub_q).distinct()
            else:
                raise ValidationError({"visibility": "Invalid visibility. Allowed values: PUBLIC, NON_PUBLIC."})

        assoc_status = (params.get("approval_status") or "").strip().upper()
        if assoc_status:
            if assoc_status == "UNCLAIMED":
                queryset = queryset.filter(authors__faculty__isnull=True).distinct()
            elif assoc_status in ApprovalStatus.values:
                queryset = queryset.filter(authors__approval_status=assoc_status).distinct()
            else:
                raise ValidationError(
                    {
                        "approval_status": (
                            f"Invalid approval_status. Allowed values: {', '.join(ApprovalStatus.values)}, UNCLAIMED."
                        )
                    }
                )

    return queryset


def get_visible_faculty_publications_queryset(faculty_profile):
    """Single source of truth for public profile visibility (APPROVED and is_removed=False)."""
    from .models import ApprovalStatus

    return (
        get_canonical_publications_queryset()
        .filter(
            authors__faculty=faculty_profile,
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
        )
        .distinct()
    )


def get_faculty_associations_queryset(faculty_profile, *, status: str | None = None):
    """Return PublicationAuthor associations for a faculty member, optionally filtered by status."""
    from .models import ApprovalStatus, PublicationAuthor

    qs = PublicationAuthor.objects.filter(faculty=faculty_profile)
    if status is not None:
        cleaned_status = status.strip().upper()
        if cleaned_status:
            if cleaned_status not in ApprovalStatus.values:
                raise ValidationError(
                    {
                        "status": (
                            f"Invalid status. Allowed values: {', '.join(ApprovalStatus.values)}."
                        )
                    }
                )
            qs = qs.filter(approval_status=cleaned_status)

    return (
        qs.select_related("publication")
        .prefetch_related(
            Prefetch("publication__authors", queryset=PublicationAuthor.objects.order_by("author_position"))
        )
        .order_by("-publication__publication_year", "-publication__created_at", "-publication_id")
    )


def _normalize_uuid_str(value) -> str | None:
    if value is None:
        return None
    try:
        return str(uuid.UUID(str(value).strip()))
    except (ValueError, TypeError, AttributeError):
        return None


SUPPRESSION_ACTIONS = {"REJECTED", "UNCLAIMED", "LEGACY_DISMISSED"}


def get_normalized_unclaimed_entries(author_row) -> list[dict[str, str]]:
    """Safely parse and deduplicate structured suppression entries from unclaimed_faculty_ids."""
    raw = getattr(author_row, "unclaimed_faculty_ids", None)
    if not isinstance(raw, list):
        return []
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, dict):
            norm = _normalize_uuid_str(item.get("faculty_id"))
            raw_action = item.get("action")
            action = raw_action if raw_action in SUPPRESSION_ACTIONS else "LEGACY_DISMISSED"
        elif isinstance(item, str):
            norm = _normalize_uuid_str(item)
            action = "LEGACY_DISMISSED"
        else:
            continue
        if norm and norm not in seen:
            seen.add(norm)
            result.append({"faculty_id": norm, "action": action})
    return result


def get_normalized_unclaimed_ids(author_row) -> list[str]:
    """Return deduplicated normalized UUID strings from unclaimed_faculty_ids."""
    return [entry["faculty_id"] for entry in get_normalized_unclaimed_entries(author_row)]


def get_faculty_suppression_action(author_row, faculty_id) -> str | None:
    """Return suppression action ('REJECTED' | 'UNCLAIMED' | 'LEGACY_DISMISSED') or None."""
    norm_fid = _normalize_uuid_str(faculty_id)
    if not norm_fid:
        return None
    for entry in get_normalized_unclaimed_entries(author_row):
        if entry["faculty_id"] == norm_fid:
            return entry["action"]
    return None


def is_faculty_suppressed_on_slot(author_row, faculty_id) -> bool:
    """Return True if faculty_id is recorded in this slot's unclaimed_faculty_ids."""
    return get_faculty_suppression_action(author_row, faculty_id) is not None


def add_faculty_suppression(author_row, faculty_id, *, action: str = "UNCLAIMED") -> bool:
    """Add or update normalized suppression entry for faculty_id on author_row."""
    norm_fid = _normalize_uuid_str(faculty_id)
    if not norm_fid:
        return False
    clean_action = action if action in SUPPRESSION_ACTIONS else "UNCLAIMED"
    current = get_normalized_unclaimed_entries(author_row)
    updated: list[dict[str, str]] = []
    found = False
    changed = False
    for entry in current:
        if entry["faculty_id"] == norm_fid:
            found = True
            if entry["action"] != clean_action:
                updated.append({"faculty_id": norm_fid, "action": clean_action})
                changed = True
            else:
                updated.append(entry)
        else:
            updated.append(entry)
    if not found:
        updated.append({"faculty_id": norm_fid, "action": clean_action})
        changed = True
    if changed or author_row.unclaimed_faculty_ids != updated:
        author_row.unclaimed_faculty_ids = updated
        return True
    return False


def remove_faculty_suppression(author_row, faculty_id) -> bool:
    """Remove normalized faculty_id from author_row.unclaimed_faculty_ids if present."""
    norm_fid = _normalize_uuid_str(faculty_id)
    if not norm_fid:
        return False
    current = get_normalized_unclaimed_entries(author_row)
    remaining = [entry for entry in current if entry["faculty_id"] != norm_fid]
    if len(remaining) == len(current):
        return False
    author_row.unclaimed_faculty_ids = remaining
    return True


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
def approve_faculty_association(publication, faculty_profile, *, actor_user=None):
    """Transition caller's association from PENDING or REJECTED to APPROVED."""
    from .models import ApprovalStatus

    link = _get_locked_association(publication, faculty_profile)
    if link.is_removed:
        raise ValidationError({"is_removed": "Removed associations must be restored before approval."})
    if link.approval_status not in {ApprovalStatus.PENDING, ApprovalStatus.REJECTED}:
        raise ValidationError({"approval_status": "Only PENDING or REJECTED associations can be approved."})
    link.approval_status = ApprovalStatus.APPROVED
    link.updated_by = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)
    link.save(update_fields=["approval_status", "updated_by", "updated_at"])
    return link


def _release_faculty_association_locked(
    *,
    publication,
    faculty_profile,
    actor_user=None,
    require_pending: bool = False,
    suppression_action: str = "UNCLAIMED",
):
    """Lock Publication then PublicationAuthor rows, suppress rediscovery, and release the slot."""
    from .models import ApprovalStatus, Publication, PublicationAuthor

    with transaction.atomic():
        locked_pub = Publication.objects.select_for_update().filter(pk=publication.pk).first()
        if locked_pub is None:
            raise NotFound("Publication not found.")

        locked_authors = list(
            PublicationAuthor.objects.select_for_update()
            .filter(publication=locked_pub)
            .order_by("id")
        )
        link = next((row for row in locked_authors if row.faculty_id == faculty_profile.id), None)
        if link is None:
            raise NotFound("No association found between your faculty profile and this publication.")

        if require_pending:
            if link.is_removed:
                raise ValidationError(
                    {"is_removed": "Removed associations must be restored before rejection."}
                )
            if link.approval_status != ApprovalStatus.PENDING:
                raise ValidationError(
                    {"approval_status": "Only PENDING associations can be rejected."}
                )

        add_faculty_suppression(link, faculty_profile.id, action=suppression_action)
        link.faculty = None
        link.approval_status = None
        link.is_removed = False
        link.updated_by = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)
        link.save(
            update_fields=[
                "faculty",
                "approval_status",
                "is_removed",
                "unclaimed_faculty_ids",
                "updated_by",
                "updated_at",
            ]
        )
        return link


def reject_faculty_association(publication, faculty_profile, *, actor_user=None):
    """Reject a PENDING attribution, release the author slot, and suppress rediscovery for caller."""
    link = _release_faculty_association_locked(
        publication=publication,
        faculty_profile=faculty_profile,
        actor_user=actor_user,
        require_pending=True,
        suppression_action="REJECTED",
    )
    return {
        "detail": "Pending attribution rejected and author position released.",
        "action": "REJECTED_AND_RELEASED",
        "publication_id": str(publication.pk),
        "association_id": str(link.id),
        "author_position": link.author_position,
        "author_name": link.author_name,
        "faculty_id": None,
        "approval_status": None,
        "is_removed": False,
    }


def unclaim_faculty_association(publication, faculty_profile, *, actor_user=None):
    """Explicitly unclaim an owned association, release the slot, and suppress rediscovery."""
    link = _release_faculty_association_locked(
        publication=publication,
        faculty_profile=faculty_profile,
        actor_user=actor_user,
        require_pending=False,
        suppression_action="UNCLAIMED",
    )
    return {
        "detail": "Association unclaimed and author position released.",
        "action": "UNCLAIMED",
        "publication_id": str(publication.pk),
        "association_id": str(link.id),
        "author_position": link.author_position,
        "author_name": link.author_name,
        "faculty_id": None,
        "approval_status": None,
        "is_removed": False,
    }


@transaction.atomic
def remove_faculty_association(publication, faculty_profile, *, actor_user=None):
    """Hide a genuine publication from only the caller's profile (is_removed=True), retaining ownership."""
    link = _get_locked_association(publication, faculty_profile)
    updated_fields = ["updated_by", "updated_at"]
    link.updated_by = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)
    if not link.is_removed:
        link.is_removed = True
        updated_fields.append("is_removed")
    link.save(update_fields=updated_fields)
    return link


@transaction.atomic
def restore_faculty_association(publication, faculty_profile, *, actor_user=None):
    """Restore a previously hidden publication on only the caller's profile (is_removed=False)."""
    link = _get_locked_association(publication, faculty_profile)
    updated_fields = ["updated_by", "updated_at"]
    link.updated_by = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)
    if link.is_removed:
        link.is_removed = False
        updated_fields.append("is_removed")
    link.save(update_fields=updated_fields)
    return link


def correct_faculty_author_position(publication, faculty_profile, target_position: int, *, actor_user=None):
    """Move a faculty member's association to an unclaimed canonical author slot."""
    from .models import Publication, PublicationAuthor

    if isinstance(target_position, bool) or not isinstance(target_position, int) or target_position < 1:
        raise ValidationError({"author_position": "author_position must be an integer >= 1."})

    try:
        with transaction.atomic():
            locked_pub = (
                Publication.objects.select_for_update()
                .filter(pk=publication.pk)
                .first()
            )
            if locked_pub is None:
                raise NotFound("Publication not found.")

            locked_authors = list(
                PublicationAuthor.objects.select_for_update()
                .filter(publication=locked_pub)
                .order_by("id")
            )

            current_row = next(
                (row for row in locked_authors if row.faculty_id == faculty_profile.id),
                None,
            )
            if current_row is None:
                raise NotFound("No association found between your faculty profile and this publication.")

            target_row = next(
                (row for row in locked_authors if row.author_position == target_position),
                None,
            )
            if target_row is None:
                raise ValidationError(
                    {"author_position": f"Author position {target_position} does not exist on this publication."}
                )

            if target_row.id == current_row.id:
                return current_row

            if target_row.faculty_id is not None:
                raise ConflictError(
                    {
                        "author_position": (
                            f"Author position {target_position} is occupied by another faculty member. "
                            "Administrator resolution is required."
                        )
                    }
                )

            saved_status = current_row.approval_status
            saved_removed = current_row.is_removed
            acting_user = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)

            # Clear old slot first so uq_pub_author_faculty and chk_pub_author_faculty_approval remain valid.
            current_row.faculty = None
            current_row.approval_status = None
            current_row.is_removed = False
            current_row.updated_by = acting_user
            current_row.save(update_fields=["faculty", "approval_status", "is_removed", "updated_by", "updated_at"])

            target_fields = ["faculty", "approval_status", "is_removed", "updated_by", "updated_at"]
            if remove_faculty_suppression(target_row, faculty_profile.id):
                target_fields.append("unclaimed_faculty_ids")
            target_row.faculty = faculty_profile
            target_row.approval_status = saved_status
            target_row.is_removed = saved_removed
            target_row.updated_by = acting_user
            target_row.save(update_fields=target_fields)
            return target_row
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint in {"uq_pub_author_faculty", "uq_pub_author_position"}:
            raise ConflictError(
                {
                    "author_position": (
                        "Concurrent update modified or claimed this author position. "
                        "Refresh and try again."
                    )
                }
            ) from exc
        raise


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
                from .author_matching import author_names_match_for_slot
                from .ingestion import _link_or_preserve_faculty_on_reused_pub

                cleaned_author_name = (author_name or "").strip()
                if cleaned_author_name and pos_row.faculty_id is None:
                    if not author_names_match_for_slot(cleaned_author_name, pos_row.author_name):
                        raise ValidationError(
                            {
                                "author_position": (
                                    f"Submitted author_name '{cleaned_author_name}' does not match canonical author "
                                    f"'{pos_row.author_name}' at position {author_position}."
                                )
                            }
                        )

                linked, _ = _link_or_preserve_faculty_on_reused_pub(
                    publication=publication,
                    faculty_profile=faculty_profile,
                    author_position=author_position,
                    new_approval_status=ApprovalStatus.APPROVED,
                    expected_author_name=faculty_profile.full_name,
                    actor_user=getattr(faculty_profile, "user", None),
                    allow_explicit_reclaim=True,
                )
                return linked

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


def _serialize_safe_duplicate_candidate(pub_cand: dict) -> dict:
    """Strip internal faculty_profile_id values so duplicate preview responses stay public-safe."""
    safe_authors = [
        {
            "author_name": a.get("author_name") or "",
            "author_position": a.get("author_position"),
        }
        for a in (pub_cand.get("authors") or [])
        if isinstance(a, dict)
    ]
    return {
        "id": pub_cand.get("id"),
        "title": pub_cand.get("title"),
        "publication_year": pub_cand.get("publication_year"),
        "doi": pub_cand.get("doi"),
        "venue_name": pub_cand.get("venue_name"),
        "venue_type": pub_cand.get("venue_type"),
        "source_url": pub_cand.get("source_url"),
        "metadata_source": pub_cand.get("metadata_source"),
        "authors": safe_authors,
        "evidence": pub_cand.get("evidence"),
    }


def preview_manual_submit_duplicates(candidate: dict) -> dict:
    """Run centralized read-only duplicate detection for Manual Submit & Enrich."""
    from .duplicate_engine import classify_candidate

    result = classify_candidate(candidate)
    return {
        "classification": result["classification"],
        "safe_to_reuse": result["safe_to_reuse"],
        "requires_review": result["requires_review"],
        "reason": result["reason"],
        "evidence": result.get("evidence"),
        "candidates": [
            _serialize_safe_duplicate_candidate(c)
            for c in (result.get("candidates") or [])
        ],
    }


class DuplicateSubmissionError(Exception):
    """Structured duplicate-check rejection carrying native JSON-serializable payload."""

    def __init__(self, payload: dict):
        self.payload = payload
        super().__init__(payload.get("doi") or payload.get("title") or "Potential duplicate publication detected.")


def create_manual_publication(*, faculty_profile, user, validated_data: dict):
    """Workflow B: Create a new canonical publication via centralized duplicate check + Phase 7 ingestion."""
    from faculty.models import FacultyProfile

    from .duplicate_engine import classify_candidate
    from .ingestion import ingest_publication_candidate
    from .models import Publication

    data = dict(validated_data)
    authors_data = data.pop("authors")

    candidate = {
        **data,
        "authors": authors_data,
    }

    # Always revalidate duplicates against the live repository at submission time.
    # Policy: block EXACT_DOI_MATCH only; allow STRONG_BIBLIOGRAPHIC_MATCH,
    # FUZZY_DUPLICATE_CANDIDATE, and NEW to create a separate publication for later
    # Super Admin duplicate review via repository-wide scanning.
    dup = classify_candidate(candidate)
    dup_class = dup["classification"]
    if dup_class == "EXACT_DOI_MATCH":
        safe_candidates = [
            _serialize_safe_duplicate_candidate(c)
            for c in (dup.get("candidates") or [])
        ]
        detail = {
            "classification": dup_class,
            "safe_to_reuse": dup["safe_to_reuse"],
            "requires_review": dup["requires_review"],
            "evidence": dup.get("evidence"),
            "candidates": safe_candidates,
        }
        if safe_candidates:
            detail["existing_publication_id"] = safe_candidates[0]["id"]

        if dup["requires_review"]:
            detail["doi"] = (
                "A canonical publication with this DOI already exists, but metadata "
                "discrepancies were detected. Review carefully before linking."
            )
        else:
            detail["doi"] = (
                "A canonical publication with this DOI already exists. "
                "Link to the existing publication instead of creating a duplicate."
            )
        raise DuplicateSubmissionError(detail)

    referenced_faculty_ids = {
        entry["faculty_profile_id"]
        for entry in authors_data
        if entry.get("faculty_profile_id") is not None
    }
    if referenced_faculty_ids:
        found_count = FacultyProfile.objects.filter(id__in=referenced_faculty_ids).count()
        if found_count != len(referenced_faculty_ids):
            raise ValidationError(
                {"authors": "One or more referenced faculty_profile_id values do not exist."}
            )

    result = ingest_publication_candidate(
        candidate=candidate,
        actor_faculty=faculty_profile,
        actor_user=user,
        ingestion_mode="MANUAL_CREATE",
    )
    if result["action"] == "CONFIRMATION_REQUIRED":
        candidates = result.get("candidates") or []
        detail = {
            "title": (
                "A potential duplicate publication already exists in the repository; "
                "review and reuse the existing publication if it is the same work."
            ),
        }
        if candidates:
            detail["existing_publication_id"] = candidates[0]["id"]
        raise ValidationError(detail)

    if result["action"] == "REUSED" and result.get("publication_id"):
        raise ValidationError(
            {
                "doi": "A canonical publication with this DOI already exists.",
                "existing_publication_id": result["publication_id"],
            }
        )

    return Publication.objects.get(pk=result["publication_id"])


def get_faculty_dismissed_queryset(faculty_profile):
    """Return PublicationAuthor rows where faculty_profile is suppressed (rejected/unclaimed/legacy),
    excluding publications where the faculty member already holds an association."""
    from django.db.models import Exists, OuterRef

    from .models import PublicationAuthor

    fac_id_str = str(faculty_profile.id)
    already_associated = PublicationAuthor.objects.filter(
        publication_id=OuterRef("publication_id"),
        faculty_id=faculty_profile.id,
    )
    return (
        PublicationAuthor.objects.filter(
            Q(unclaimed_faculty_ids__contains=[{"faculty_id": fac_id_str}])
            | Q(unclaimed_faculty_ids__contains=[fac_id_str])
        )
        .exclude(Exists(already_associated))
        .select_related("publication")
        .order_by(
            "-publication__publication_year",
            "-publication__created_at",
            "-publication_id",
            "author_position",
        )
    )


def readd_dismissed_publication(
    publication,
    faculty_profile,
    *,
    actor_user=None,
):
    """Explicitly re-add a dismissed/unclaimed publication strictly to its original dismissed position."""
    from .models import ApprovalStatus, Publication, PublicationAuthor

    try:
        with transaction.atomic():
            locked_pub = Publication.objects.select_for_update().filter(pk=publication.pk).first()
            if locked_pub is None:
                raise NotFound("Publication not found.")

            locked_authors = list(
                PublicationAuthor.objects.select_for_update()
                .filter(publication=locked_pub)
                .order_by("id")
            )

            suppressed_rows = [
                row for row in locked_authors if is_faculty_suppressed_on_slot(row, faculty_profile.id)
            ]
            if not suppressed_rows:
                raise NotFound("No rejected or unclaimed record found for your profile on this publication.")

            existing_assoc = next(
                (row for row in locked_authors if row.faculty_id == faculty_profile.id),
                None,
            )
            if existing_assoc is not None:
                raise ConflictError(
                    {"detail": "You already have an active association on this publication."}
                )

            target_row = next(
                (row for row in suppressed_rows if row.faculty_id is None),
                suppressed_rows[0],
            )

            if target_row.faculty_id is not None:
                raise ConflictError(
                    {
                        "author_position": (
                            "Your original author position is currently occupied. "
                            "You can re-add this publication after the current faculty member unclaims that position."
                        )
                    }
                )

            acting_user = actor_user if actor_user is not None else getattr(faculty_profile, "user", None)

            remove_faculty_suppression(target_row, faculty_profile.id)
            target_row.faculty = faculty_profile
            target_row.approval_status = ApprovalStatus.APPROVED
            target_row.is_removed = False
            target_row.updated_by = acting_user
            target_row.save(
                update_fields=[
                    "faculty",
                    "approval_status",
                    "is_removed",
                    "unclaimed_faculty_ids",
                    "updated_by",
                    "updated_at",
                ]
            )
            return target_row
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint in {"uq_pub_author_faculty", "uq_pub_author_position"}:
            raise ConflictError(
                {
                    "author_position": (
                        "Concurrent update claimed this author position or created an association. "
                        "Refresh and try again."
                    )
                }
            ) from exc
        raise


def get_admin_publications_queryset(user):
    """Return canonical publications visible to SUPER_ADMIN or department-exclusive to DEPT_ADMIN."""
    from accounts.models import UserRole

    from .models import PublicationAuthor

    base_qs = get_canonical_publications_queryset()
    if user.role == UserRole.SUPER_ADMIN:
        return base_qs
    if user.role == UserRole.DEPT_ADMIN and user.department_id is not None:
        other_dept_pub_ids = (
            PublicationAuthor.objects.filter(faculty__isnull=False)
            .exclude(faculty__department_id=user.department_id)
            .values_list("publication_id", flat=True)
        )
        return (
            base_qs.filter(authors__faculty__department_id=user.department_id)
            .exclude(id__in=other_dept_pub_ids)
            .distinct()
        )
    return base_qs.none()


def assert_admin_can_manage_publication(user, locked_authors: list) -> None:
    """Enforce SUPER_ADMIN global scope or DEPT_ADMIN department-exclusive publication scope."""
    from accounts.models import UserRole
    from faculty.models import FacultyProfile

    if user.role == UserRole.SUPER_ADMIN:
        return
    if user.role != UserRole.DEPT_ADMIN or user.department_id is None:
        raise PermissionDenied("Administrator privileges are required.")

    faculty_ids = [row.faculty_id for row in locked_authors if row.faculty_id is not None]
    if not faculty_ids:
        raise PermissionDenied(
            "Department admins cannot manage publications with no associated faculty. Super Admin is required."
        )
    linked_dept_ids = set(
        FacultyProfile.objects.filter(id__in=faculty_ids).values_list("department_id", flat=True)
    )
    if linked_dept_ids != {user.department_id}:
        if user.department_id in linked_dept_ids:
            raise PermissionDenied(
                "This publication has co-authors outside your department. Super Admin is required."
            )
        raise PermissionDenied("You do not have permission to manage publications outside your department.")


def _lock_publication_for_faculty(publication_id, actor_user):
    """Lock Publication first, then ordered PublicationAuthor rows, and enforce faculty association."""
    from accounts.models import UserRole
    from .models import Publication, PublicationAuthor

    if getattr(actor_user, "role", None) != UserRole.FACULTY or not getattr(actor_user, "is_active", False):
        raise PermissionDenied("Active faculty privileges are required.")
    profile = getattr(actor_user, "faculty_profile", None)
    if profile is None or not profile.is_active:
        raise PermissionDenied("An active faculty profile is required.")

    locked_pub = Publication.objects.select_for_update().filter(pk=publication_id).first()
    if locked_pub is None:
        raise NotFound("Publication not found.")

    locked_authors = list(
        PublicationAuthor.objects.select_for_update()
        .filter(publication=locked_pub)
        .order_by("id")
    )
    if not any(row.faculty_id == profile.id for row in locked_authors):
        raise PermissionDenied("You must be associated with this publication to edit its metadata.")
    return locked_pub, locked_authors


def _lock_publication_for_admin(publication_id, actor_user):
    """Lock Publication first, then ordered PublicationAuthor rows, and enforce admin scope."""
    from .models import Publication, PublicationAuthor

    locked_pub = Publication.objects.select_for_update().filter(pk=publication_id).first()
    if locked_pub is None:
        raise NotFound("Publication not found.")

    locked_authors = list(
        PublicationAuthor.objects.select_for_update()
        .filter(publication=locked_pub)
        .order_by("id")
    )
    assert_admin_can_manage_publication(actor_user, locked_authors)
    return locked_pub, locked_authors


def _resequence_authors_locked(locked_pub, ordered_authors: list) -> None:
    """Atomically resequence ordered_authors to 1..N using temporary positive offsets."""
    from .models import PublicationAuthor

    if not ordered_authors:
        return
    max_existing = max(row.author_position for row in ordered_authors)
    offset = max(max_existing, len(ordered_authors)) + 10

    # Shift to non-conflicting positive positions first because uq_pub_author_position is IMMEDIATE.
    for idx, row in enumerate(ordered_authors, start=1):
        temp_pos = offset + idx
        if row.author_position != temp_pos:
            PublicationAuthor.objects.filter(pk=row.pk).update(author_position=temp_pos)

    for idx, row in enumerate(ordered_authors, start=1):
        PublicationAuthor.objects.filter(pk=row.pk).update(author_position=idx)
        row.author_position = idx


def admin_add_publication_author(*, publication_id, author_name: str, actor_user):
    """Add a new unclaimed canonical author position at the end of the publication's author list."""
    from .models import PublicationAuthor

    cleaned_name = (author_name or "").strip()
    if not cleaned_name:
        raise ValidationError({"author_name": "author_name cannot be blank."})
    if len(cleaned_name) > 200:
        raise ValidationError({"author_name": "author_name exceeds 200 characters."})

    try:
        with transaction.atomic():
            locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
            next_pos = max((row.author_position for row in locked_authors), default=0) + 1
            created = PublicationAuthor.objects.create(
                publication=locked_pub,
                faculty=None,
                author_name=cleaned_name,
                author_position=next_pos,
                approval_status=None,
                is_removed=False,
                updated_by=actor_user,
            )
            locked_pub.last_updated_by = actor_user
            locked_pub.save(update_fields=["last_updated_by", "updated_at"])
            return created
    except IntegrityError as exc:
        if _get_constraint_name(exc) == "uq_pub_author_position":
            raise ConflictError(
                {"author_position": "Concurrent update modified author positions. Refresh and try again."}
            ) from exc
        raise


def admin_edit_publication_author_name(*, publication_id, author_id, author_name: str, actor_user):
    """Update canonical author_name for a slot while preserving any faculty association."""
    cleaned_name = (author_name or "").strip()
    if not cleaned_name:
        raise ValidationError({"author_name": "author_name cannot be blank."})
    if len(cleaned_name) > 200:
        raise ValidationError({"author_name": "author_name exceeds 200 characters."})

    with transaction.atomic():
        locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
        target_row = next((row for row in locked_authors if str(row.id) == str(author_id)), None)
        if target_row is None:
            raise NotFound("Author position not found on this publication.")
        target_row.author_name = cleaned_name
        target_row.updated_by = actor_user
        target_row.save(update_fields=["author_name", "updated_by", "updated_at"])
        locked_pub.last_updated_by = actor_user
        locked_pub.save(update_fields=["last_updated_by", "updated_at"])
        return target_row


def admin_delete_unclaimed_author(*, publication_id, author_id, actor_user):
    """Delete an unclaimed author position and resequence remaining positions 1..N."""
    with transaction.atomic():
        locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
        target_row = next((row for row in locked_authors if str(row.id) == str(author_id)), None)
        if target_row is None:
            raise NotFound("Author position not found on this publication.")
        if target_row.faculty_id is not None:
            raise ConflictError(
                {
                    "author": (
                        "Cannot delete a claimed author position. Release or reassign the faculty association first."
                    )
                }
            )
        remaining = sorted(
            [row for row in locked_authors if row.id != target_row.id],
            key=lambda r: r.author_position,
        )
        if not remaining:
            raise ValidationError(
                {"author": "A canonical publication must retain at least one author position."}
            )
        target_row.delete()
        _resequence_authors_locked(locked_pub, remaining)
        locked_pub.last_updated_by = actor_user
        locked_pub.save(update_fields=["last_updated_by", "updated_at"])


def admin_reorder_publication_authors(*, publication_id, author_ids: list, actor_user):
    """Atomically reorder all existing author slots for a publication."""
    try:
        with transaction.atomic():
            locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
            row_by_id = {str(row.id): row for row in locked_authors}
            normalized_ids = [str(aid) for aid in author_ids]

            if len(normalized_ids) != len(set(normalized_ids)):
                raise ValidationError({"author_ids": "Duplicate author IDs are not permitted."})
            if set(normalized_ids) != set(row_by_id.keys()):
                raise ValidationError(
                    {"author_ids": "author_ids must be an exact permutation of all authors on this publication."}
                )

            ordered_rows = [row_by_id[aid] for aid in normalized_ids]
            _resequence_authors_locked(locked_pub, ordered_rows)
            for row in ordered_rows:
                row.updated_by = actor_user
                row.save(update_fields=["updated_by", "updated_at"])
            locked_pub.last_updated_by = actor_user
            locked_pub.save(update_fields=["last_updated_by", "updated_at"])
            return ordered_rows
    except IntegrityError as exc:
        if _get_constraint_name(exc) == "uq_pub_author_position":
            raise ConflictError(
                {"author_ids": "Concurrent update conflicted with author positions. Refresh and try again."}
            ) from exc
        raise


def admin_assign_faculty_to_author(*, publication_id, author_id, faculty_profile_id, actor_user):
    """Assign an active faculty profile to an unclaimed slot as APPROVED."""
    from accounts.models import UserRole
    from faculty.models import FacultyProfile

    from .models import ApprovalStatus

    try:
        with transaction.atomic():
            locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
            target_row = next((row for row in locked_authors if str(row.id) == str(author_id)), None)
            if target_row is None:
                raise NotFound("Author position not found on this publication.")

            faculty = (
                FacultyProfile.objects.select_related("department", "user")
                .filter(pk=faculty_profile_id)
                .first()
            )
            if faculty is None:
                raise NotFound("Faculty profile not found.")
            if not faculty.is_active or not faculty.user.is_active:
                raise ValidationError({"faculty_profile_id": "Cannot assign an inactive faculty profile."})
            if actor_user.role == UserRole.DEPT_ADMIN and faculty.department_id != actor_user.department_id:
                raise PermissionDenied("Department admins can only assign faculty from their own department.")

            if target_row.faculty_id is not None:
                raise ConflictError(
                    {"author": "This author position is already claimed. Release or swap it instead."}
                )

            existing_other = next(
                (row for row in locked_authors if row.faculty_id == faculty.id),
                None,
            )
            if existing_other is not None:
                raise ConflictError(
                    {"faculty_profile_id": "This faculty member is already associated with another position on this publication."}
                )

            remove_faculty_suppression(target_row, faculty.id)
            target_row.faculty = faculty
            target_row.approval_status = ApprovalStatus.APPROVED
            target_row.is_removed = False
            target_row.updated_by = actor_user
            target_row.save(
                update_fields=[
                    "faculty",
                    "approval_status",
                    "is_removed",
                    "unclaimed_faculty_ids",
                    "updated_by",
                    "updated_at",
                ]
            )
            locked_pub.last_updated_by = actor_user
            locked_pub.save(update_fields=["last_updated_by", "updated_at"])
            return target_row
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint in {"uq_pub_author_faculty", "uq_pub_author_position"}:
            raise ConflictError(
                {"author": "Concurrent update modified this association. Refresh and try again."}
            ) from exc
        raise


def admin_release_faculty_from_author(*, publication_id, author_id, actor_user):
    """Release a faculty association from a slot while preserving the canonical author slot."""
    with transaction.atomic():
        locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
        target_row = next((row for row in locked_authors if str(row.id) == str(author_id)), None)
        if target_row is None:
            raise NotFound("Author position not found on this publication.")
        if target_row.faculty_id is None:
            raise ValidationError({"author": "This author position is already unclaimed."})

        released_faculty_id = target_row.faculty_id
        add_faculty_suppression(target_row, released_faculty_id, action="UNCLAIMED")
        target_row.faculty = None
        target_row.approval_status = None
        target_row.is_removed = False
        target_row.updated_by = actor_user
        target_row.save(
            update_fields=[
                "faculty",
                "approval_status",
                "is_removed",
                "unclaimed_faculty_ids",
                "updated_by",
                "updated_at",
            ]
        )
        locked_pub.last_updated_by = actor_user
        locked_pub.save(update_fields=["last_updated_by", "updated_at"])
        return target_row


def admin_reassign_faculty_author(*, publication_id, source_author_id, target_author_id, actor_user):
    """Move an existing faculty association from source_author_id to an unclaimed target_author_id."""
    try:
        with transaction.atomic():
            locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
            source_row = next((row for row in locked_authors if str(row.id) == str(source_author_id)), None)
            target_row = next((row for row in locked_authors if str(row.id) == str(target_author_id)), None)
            if source_row is None or target_row is None:
                raise NotFound("Author position not found on this publication.")
            if source_row.id == target_row.id:
                return target_row
            if source_row.faculty_id is None:
                raise ValidationError({"source_author_id": "Source author position has no faculty association."})
            if target_row.faculty_id is not None:
                raise ConflictError({"target_author_id": "Target author position is already occupied."})

            moving_faculty = source_row.faculty
            saved_status = source_row.approval_status
            saved_removed = source_row.is_removed

            add_faculty_suppression(source_row, moving_faculty.id, action="UNCLAIMED")
            source_row.faculty = None
            source_row.approval_status = None
            source_row.is_removed = False
            source_row.updated_by = actor_user
            source_row.save(
                update_fields=[
                    "faculty",
                    "approval_status",
                    "is_removed",
                    "unclaimed_faculty_ids",
                    "updated_by",
                    "updated_at",
                ]
            )

            remove_faculty_suppression(target_row, moving_faculty.id)
            target_row.faculty = moving_faculty
            target_row.approval_status = saved_status
            target_row.is_removed = saved_removed
            target_row.updated_by = actor_user
            target_row.save(
                update_fields=[
                    "faculty",
                    "approval_status",
                    "is_removed",
                    "unclaimed_faculty_ids",
                    "updated_by",
                    "updated_at",
                ]
            )
            locked_pub.last_updated_by = actor_user
            locked_pub.save(update_fields=["last_updated_by", "updated_at"])
            return target_row
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint in {"uq_pub_author_faculty", "uq_pub_author_position"}:
            raise ConflictError(
                {"target_author_id": "Concurrent update modified this association. Refresh and try again."}
            ) from exc
        raise


def admin_swap_faculty_authors(*, publication_id, author_id_a, author_id_b, actor_user):
    """Atomically swap two claimed faculty associations between two slots on the same publication."""
    if str(author_id_a) == str(author_id_b):
        raise ValidationError({"author_id_b": "Select two distinct author positions to swap."})

    try:
        with transaction.atomic():
            locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
            row_a = next((row for row in locked_authors if str(row.id) == str(author_id_a)), None)
            row_b = next((row for row in locked_authors if str(row.id) == str(author_id_b)), None)
            if row_a is None or row_b is None:
                raise NotFound("Author position not found on this publication.")
            if row_a.faculty_id is None or row_b.faculty_id is None:
                raise ValidationError(
                    {"author_id_a": "Both author positions must be claimed to perform a swap."}
                )

            fac_a, status_a, rem_a = row_a.faculty, row_a.approval_status, row_a.is_removed
            fac_b, status_b, rem_b = row_b.faculty, row_b.approval_status, row_b.is_removed

            # Clear both rows first so uq_pub_author_faculty and chk_pub_author_faculty_approval stay valid.
            # Record suppression for each departing faculty on their source slot.
            add_faculty_suppression(row_a, fac_a.id, action="UNCLAIMED")
            add_faculty_suppression(row_b, fac_b.id, action="UNCLAIMED")
            for r in (row_a, row_b):
                r.faculty = None
                r.approval_status = None
                r.is_removed = False
                r.updated_by = actor_user
                r.save(
                    update_fields=[
                        "faculty",
                        "approval_status",
                        "is_removed",
                        "unclaimed_faculty_ids",
                        "updated_by",
                        "updated_at",
                    ]
                )

            remove_faculty_suppression(row_a, fac_b.id)
            row_a.faculty = fac_b
            row_a.approval_status = status_b
            row_a.is_removed = rem_b
            row_a.updated_by = actor_user
            row_a.save(
                update_fields=[
                    "faculty",
                    "approval_status",
                    "is_removed",
                    "unclaimed_faculty_ids",
                    "updated_by",
                    "updated_at",
                ]
            )

            remove_faculty_suppression(row_b, fac_a.id)
            row_b.faculty = fac_a
            row_b.approval_status = status_a
            row_b.is_removed = rem_a
            row_b.updated_by = actor_user
            row_b.save(
                update_fields=[
                    "faculty",
                    "approval_status",
                    "is_removed",
                    "unclaimed_faculty_ids",
                    "updated_by",
                    "updated_at",
                ]
            )
            locked_pub.last_updated_by = actor_user
            locked_pub.save(update_fields=["last_updated_by", "updated_at"])
            return row_a, row_b
    except IntegrityError as exc:
        constraint = _get_constraint_name(exc)
        if constraint in {"uq_pub_author_faculty", "uq_pub_author_position"}:
            raise ConflictError(
                {"author_id_a": "Concurrent update conflicted with this swap. Refresh and try again."}
            ) from exc
        raise


def admin_update_association_status(*, publication_id, author_id, action: str, actor_user):
    """Explicit admin approval/rejection/hide/restore on a claimed slot within admin scope."""
    from .models import ApprovalStatus

    clean_action = (action or "").strip().upper()
    if clean_action not in {"APPROVE", "REJECT", "HIDE", "RESTORE"}:
        raise ValidationError({"action": "action must be one of APPROVE, REJECT, HIDE, RESTORE."})

    with transaction.atomic():
        locked_pub, locked_authors = _lock_publication_for_admin(publication_id, actor_user)
        target_row = next((row for row in locked_authors if str(row.id) == str(author_id)), None)
        if target_row is None:
            raise NotFound("Author position not found on this publication.")
        if target_row.faculty_id is None:
            raise ValidationError({"author": "Cannot change association status on an unclaimed position."})

        if clean_action == "APPROVE":
            if target_row.is_removed:
                raise ValidationError({"is_removed": "Restore hidden association before approving."})
            target_row.approval_status = ApprovalStatus.APPROVED
        elif clean_action == "REJECT":
            if target_row.is_removed:
                raise ValidationError({"is_removed": "Restore hidden association before rejecting."})
            if target_row.approval_status != ApprovalStatus.PENDING:
                raise ValidationError({"approval_status": "Only PENDING associations can be rejected."})
            add_faculty_suppression(target_row, target_row.faculty_id, action="REJECTED")
            target_row.faculty = None
            target_row.approval_status = None
            target_row.is_removed = False
        elif clean_action == "HIDE":
            target_row.is_removed = True
        elif clean_action == "RESTORE":
            target_row.is_removed = False

        target_row.updated_by = actor_user
        target_row.save(
            update_fields=[
                "faculty",
                "approval_status",
                "is_removed",
                "unclaimed_faculty_ids",
                "updated_by",
                "updated_at",
            ]
        )
        locked_pub.last_updated_by = actor_user
        locked_pub.save(update_fields=["last_updated_by", "updated_at"])
        return target_row


__all__ = [
    "ConflictError",
    "_lock_publication_for_admin",
    "_lock_publication_for_faculty",
    "admin_add_publication_author",
    "admin_assign_faculty_to_author",
    "admin_delete_unclaimed_author",
    "admin_edit_publication_author_name",
    "admin_reassign_faculty_author",
    "admin_release_faculty_from_author",
    "admin_reorder_publication_authors",
    "admin_swap_faculty_authors",
    "admin_update_association_status",
    "approve_faculty_association",
    "assert_admin_can_manage_publication",
    "correct_faculty_author_position",
    "create_manual_publication",
    "filter_public_publications_queryset",
    "get_admin_publications_queryset",
    "get_canonical_publications_queryset",
    "get_faculty_associations_queryset",
    "get_faculty_dismissed_queryset",
    "get_faculty_suppression_action",
    "get_public_publications_queryset",
    "get_visible_faculty_publications_queryset",
    "normalize_abstract_text",
    "normalize_doi",
    "normalize_title",
    "readd_dismissed_publication",
    "reject_faculty_association",
    "remove_faculty_association",
    "restore_faculty_association",
    "reuse_existing_publication_for_faculty",
    "unclaim_faculty_association",
]
