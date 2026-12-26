"""Publication (table: publications) and PublicationAuthor (table: publication_authors) models."""

import uuid

from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVector
from django.db import models
from django.db.models import F, Q
from pgvector.django import VectorField

from .services import normalize_doi, normalize_title

EMBEDDING_DIMENSIONS = 384


class VenueType(models.TextChoices):
    JOURNAL = "JOURNAL", "Journal"
    CONFERENCE = "CONFERENCE", "Conference"
    BOOK_CHAPTER = "BOOK_CHAPTER", "Book Chapter"
    PATENT = "PATENT", "Patent"
    OTHER = "OTHER", "Other"


class MetadataSource(models.TextChoices):
    GOOGLE_SCHOLAR = "GOOGLE_SCHOLAR", "Google Scholar"
    OPENALEX = "OPENALEX", "OpenAlex"
    CROSSREF = "CROSSREF", "Crossref"
    MANUAL = "MANUAL", "Manual"


class PublicationQuerySet(models.QuerySet):
    """Ensure DOI and title normalization are applied on bulk and QuerySet updates."""

    def update(self, **kwargs):
        if "normalized_doi" in kwargs and "doi" not in kwargs:
            raise ValueError("normalized_doi is derived from doi and cannot be updated directly.")
        if "normalized_title" in kwargs and "title" not in kwargs:
            raise ValueError("normalized_title is derived from title and cannot be updated directly.")

        if "doi" in kwargs:
            raw_doi = kwargs["doi"]
            if raw_doi is None or isinstance(raw_doi, str):
                kwargs["doi"] = raw_doi.strip() or None if isinstance(raw_doi, str) else None
                kwargs["normalized_doi"] = normalize_doi(kwargs["doi"])
        if "title" in kwargs:
            raw_title = kwargs["title"]
            if raw_title is None or isinstance(raw_title, str):
                kwargs["normalized_title"] = normalize_title(raw_title)[:512]
        return super().update(**kwargs)

    def bulk_create(self, objs, *args, **kwargs):
        objs = list(objs)
        for obj in objs:
            obj.apply_normalization()
        return super().bulk_create(objs, *args, **kwargs)

    def bulk_update(self, objs, fields, *args, **kwargs):
        objs = list(objs)
        field_set = list(fields)
        for obj in objs:
            obj.apply_normalization()
        if "doi" in field_set and "normalized_doi" not in field_set:
            field_set.append("normalized_doi")
        if "title" in field_set and "normalized_title" not in field_set:
            field_set.append("normalized_title")
        return super().bulk_update(objs, field_set, *args, **kwargs)


class PublicationManager(models.Manager.from_queryset(PublicationQuerySet)):
    """Manager exposing bulk-safe PublicationQuerySet."""


class Publication(models.Model):
    """Central canonical publication metadata record."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    title = models.TextField()
    doi = models.CharField(max_length=255, null=True, blank=True)
    normalized_doi = models.CharField(max_length=255, null=True, blank=True)
    normalized_title = models.CharField(max_length=512)
    abstract = models.TextField(null=True, blank=True)
    publication_year = models.IntegerField(db_index=True)
    publication_date = models.DateField(null=True, blank=True)
    venue_name = models.CharField(max_length=350, null=True, blank=True)
    venue_type = models.CharField(max_length=30, choices=VenueType.choices, null=True, blank=True)
    publisher = models.CharField(max_length=200, null=True, blank=True)
    keywords = models.JSONField(default=list, blank=True)
    paper_url = models.URLField(max_length=1000, null=True, blank=True)
    source_url = models.CharField(max_length=1000, default="", blank=True)
    metadata_source = models.CharField(
        max_length=30,
        choices=MetadataSource.choices,
        default=MetadataSource.MANUAL,
    )
    last_updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="updated_publications",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = PublicationManager()

    class Meta:
        db_table = "publications"
        ordering = ["-publication_year", "title"]
        indexes = [
            models.Index(fields=["normalized_title", "publication_year"], name="pub_norm_title_year_idx"),
            GinIndex(
                SearchVector("normalized_title", config="simple"),
                name="idx_pub_norm_title_fts",
            ),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["normalized_doi"],
                condition=Q(normalized_doi__isnull=False),
                name="uq_publication_normalized_doi",
            ),
            models.CheckConstraint(
                condition=Q(venue_type__isnull=True) | Q(venue_type__in=VenueType.values),
                name="chk_pub_venue_type",
            ),
            models.CheckConstraint(
                condition=Q(metadata_source__in=MetadataSource.values),
                name="chk_pub_metadata_source",
            ),
        ]

    def apply_normalization(self) -> None:
        """Preserve original title and doi while populating normalized matching fields."""
        if self.doi is not None:
            self.doi = self.doi.strip() or None
        self.normalized_doi = normalize_doi(self.doi)
        self.normalized_title = normalize_title(self.title)[:512]

    def clean(self):
        self.apply_normalization()

    def save(self, *args, **kwargs):
        self.apply_normalization()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.title[:80]} ({self.publication_year})"


class ApprovalStatus(models.TextChoices):
    PENDING = "PENDING", "Pending"
    APPROVED = "APPROVED", "Approved"
    REJECTED = "REJECTED", "Rejected"


class PublicationAuthor(models.Model):
    """Per-author row and independent faculty approval/visibility state."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    publication = models.ForeignKey(
        Publication,
        on_delete=models.PROTECT,
        related_name="authors",
    )
    faculty = models.ForeignKey(
        "faculty.FacultyProfile",
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="publication_links",
    )
    author_name = models.CharField(max_length=200)
    author_position = models.IntegerField()
    approval_status = models.CharField(
        max_length=20,
        choices=ApprovalStatus.choices,
        null=True,
        blank=True,
    )
    is_removed = models.BooleanField(default=False)
    unclaimed_faculty_ids = models.JSONField(default=list, blank=True)
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="updated_publication_authors",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "publication_authors"
        ordering = ["author_position"]
        indexes = [
            models.Index(fields=["faculty", "approval_status", "is_removed"], name="pubauth_faculty_vis_idx"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["publication", "faculty"],
                condition=Q(faculty__isnull=False),
                name="uq_pub_author_faculty",
            ),
            models.UniqueConstraint(
                fields=["publication", "author_position"],
                name="uq_pub_author_position",
            ),
            models.CheckConstraint(
                condition=Q(author_position__gte=1),
                name="chk_pub_author_position_gte_1",
            ),
            models.CheckConstraint(
                condition=(
                    Q(faculty__isnull=True, approval_status__isnull=True)
                    | Q(
                        faculty__isnull=False,
                        approval_status__isnull=False,
                        approval_status__in=ApprovalStatus.values,
                    )
                ),
                name="chk_pub_author_faculty_approval",
            ),
        ]

    @property
    def is_publicly_visible(self) -> bool:
        return (
            self.faculty_id is not None
            and not self.is_removed
            and self.approval_status == ApprovalStatus.APPROVED
        )

    def __str__(self) -> str:
        return f"{self.author_name} (#{self.author_position})"


class DuplicateDecision(models.TextChoices):
    NEEDS_REVIEW = "NEEDS_REVIEW", "Needs Review"
    REOPENED = "REOPENED", "Reopened"
    DEFERRED = "DEFERRED", "Deferred"
    CONFIRMED_DISTINCT = "CONFIRMED_DISTINCT", "Confirmed Distinct"
    CONFIRMED_DUPLICATE = "CONFIRMED_DUPLICATE", "Confirmed Duplicate"
    SUPERSEDED = "SUPERSEDED", "Superseded"


class DuplicateWorkflowStatus(models.TextChoices):
    PENDING = "PENDING", "Pending"
    DEFERRED = "DEFERRED", "Deferred"
    RESOLVED = "RESOLVED", "Resolved"


class PublicationDuplicateDecision(models.Model):
    """Persistent, auditable duplicate-review record for an ordered pair of publication UUIDs."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    publication_a = models.ForeignKey(
        Publication,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="duplicate_decisions_as_a",
    )
    publication_b = models.ForeignKey(
        Publication,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="duplicate_decisions_as_b",
    )
    publication_a_uuid = models.UUIDField(db_index=True)
    publication_b_uuid = models.UUIDField(db_index=True)
    canonical_publication = models.ForeignKey(
        Publication,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="canonical_duplicate_decisions",
    )
    canonical_publication_uuid = models.UUIDField(null=True, blank=True)
    decision = models.CharField(
        max_length=32,
        choices=DuplicateDecision.choices,
        default=DuplicateDecision.NEEDS_REVIEW,
    )
    workflow_status = models.CharField(
        max_length=20,
        choices=DuplicateWorkflowStatus.choices,
        default=DuplicateWorkflowStatus.PENDING,
    )
    # Internal historical scoping snapshot (must not be exposed in API responses).
    department_ids = models.JSONField(default=list, blank=True)
    evidence_snapshot = models.JSONField(default=dict, blank=True)
    decision_history = models.JSONField(default=list, blank=True)
    notes = models.TextField(blank=True, default="")
    reported_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reported_duplicate_decisions",
    )
    decided_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="decided_duplicate_decisions",
    )
    reopened_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="reopened_duplicate_decisions",
    )
    decided_at = models.DateTimeField(null=True, blank=True)
    reopened_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "publication_duplicate_decisions"
        ordering = ["-updated_at", "id"]
        indexes = [
            models.Index(
                fields=["workflow_status", "decision", "updated_at"],
                name="pub_dup_status_dec_upd_idx",
            ),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["publication_a_uuid", "publication_b_uuid"],
                name="uq_pub_dup_decision_pair",
            ),
            models.CheckConstraint(
                condition=Q(publication_a_uuid__lt=F("publication_b_uuid")),
                name="chk_pub_dup_pair_ordered",
            ),
            models.CheckConstraint(
                condition=Q(publication_a__isnull=True)
                | Q(publication_a=F("publication_a_uuid")),
                name="chk_pub_dup_pub_a_fk_uuid",
            ),
            models.CheckConstraint(
                condition=Q(publication_b__isnull=True)
                | Q(publication_b=F("publication_b_uuid")),
                name="chk_pub_dup_pub_b_fk_uuid",
            ),
            models.CheckConstraint(
                condition=Q(decision__in=DuplicateDecision.values),
                name="chk_pub_dup_decision",
            ),
            models.CheckConstraint(
                condition=Q(workflow_status__in=DuplicateWorkflowStatus.values),
                name="chk_pub_dup_workflow_status",
            ),
            models.CheckConstraint(
                condition=(
                    Q(
                        decision__in=[
                            DuplicateDecision.NEEDS_REVIEW,
                            DuplicateDecision.REOPENED,
                        ],
                        workflow_status=DuplicateWorkflowStatus.PENDING,
                    )
                    | Q(
                        decision=DuplicateDecision.DEFERRED,
                        workflow_status=DuplicateWorkflowStatus.DEFERRED,
                    )
                    | Q(
                        decision__in=[
                            DuplicateDecision.CONFIRMED_DISTINCT,
                            DuplicateDecision.CONFIRMED_DUPLICATE,
                            DuplicateDecision.SUPERSEDED,
                        ],
                        workflow_status=DuplicateWorkflowStatus.RESOLVED,
                    )
                ),
                name="chk_pub_dup_decision_status_sync",
            ),
            models.CheckConstraint(
                condition=(
                    (
                        Q(decision=DuplicateDecision.CONFIRMED_DUPLICATE)
                        & Q(canonical_publication_uuid__isnull=False)
                        & (
                            Q(canonical_publication_uuid=F("publication_a_uuid"))
                            | Q(canonical_publication_uuid=F("publication_b_uuid"))
                        )
                    )
                    | (
                        ~Q(decision=DuplicateDecision.CONFIRMED_DUPLICATE)
                        & Q(canonical_publication_uuid__isnull=True)
                    )
                ),
                name="chk_pub_dup_canonical_uuid",
            ),
        ]

    def save(self, *args, **kwargs):
        if not isinstance(self.decision_history, list):
            raise ValueError("decision_history must be a list.")

        if (
            self.publication_a_id is not None
            and str(self.publication_a_id) != str(self.publication_a_uuid)
        ):
            raise ValueError("publication_a FK must match publication_a_uuid.")
        if (
            self.publication_b_id is not None
            and str(self.publication_b_id) != str(self.publication_b_uuid)
        ):
            raise ValueError("publication_b FK must match publication_b_uuid.")

        update_fields = kwargs.get("update_fields")
        if self.decision != DuplicateDecision.CONFIRMED_DUPLICATE:
            self.canonical_publication = None
            self.canonical_publication_uuid = None
            if update_fields is not None:
                uf_set = list(update_fields)
                if any(
                    f in uf_set
                    for f in (
                        "decision",
                        "canonical_publication",
                        "canonical_publication_id",
                        "canonical_publication_uuid",
                    )
                ):
                    for field_name in ("canonical_publication", "canonical_publication_uuid"):
                        if field_name not in uf_set:
                            uf_set.append(field_name)
                    kwargs["update_fields"] = uf_set
        else:
            if self.canonical_publication_uuid is None:
                raise ValueError(
                    "canonical_publication_uuid is required when decision is CONFIRMED_DUPLICATE."
                )
            pair_uuids = {str(self.publication_a_uuid), str(self.publication_b_uuid)}
            if str(self.canonical_publication_uuid) not in pair_uuids:
                raise ValueError(
                    "canonical_publication_uuid must match publication_a_uuid or publication_b_uuid."
                )
            if self.canonical_publication_id is None:
                if self._state.adding:
                    raise ValueError(
                        "canonical_publication FK is required when creating a CONFIRMED_DUPLICATE decision."
                    )
                if Publication.objects.filter(pk=self.canonical_publication_uuid).exists():
                    raise ValueError(
                        "canonical_publication FK cannot be NULL while the referenced publication still exists."
                    )
            elif str(self.canonical_publication_id) != str(self.canonical_publication_uuid):
                raise ValueError(
                    "canonical_publication FK must match canonical_publication_uuid."
                )

        if not self._state.adding and self.pk is not None:
            existing = (
                PublicationDuplicateDecision.objects.filter(pk=self.pk)
                .values("publication_a_uuid", "publication_b_uuid", "decision_history")
                .first()
            )
            if existing is not None:
                if (
                    str(self.publication_a_uuid) != str(existing["publication_a_uuid"])
                    or str(self.publication_b_uuid) != str(existing["publication_b_uuid"])
                ):
                    raise ValueError(
                        "publication_a_uuid and publication_b_uuid are immutable."
                    )
                old_history = existing["decision_history"] or []
                if (
                    len(self.decision_history) < len(old_history)
                    or self.decision_history[: len(old_history)] != old_history
                ):
                    raise ValueError(
                        "decision_history is append-only; existing entries cannot be removed, reordered, or modified."
                    )

        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"DuplicateDecision({self.publication_a_uuid}, {self.publication_b_uuid}: {self.decision})"


class EnrichmentRetryProvider(models.TextChoices):
    CROSSREF = "CROSSREF", "Crossref"
    OPENALEX = "OPENALEX", "OpenAlex"


class EnrichmentRetryState(models.Model):
    """Minimal persistent retry budget and cooldown state per (paper fingerprint, provider).

    Stores SHA-256 fingerprint only — never raw publication titles or personal data.
    """

    MAX_RETRY_ATTEMPTS = 5

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    record_fingerprint = models.CharField(max_length=64)
    provider = models.CharField(max_length=20, choices=EnrichmentRetryProvider.choices)
    retry_count = models.PositiveSmallIntegerField(default=0)
    last_outcome = models.CharField(max_length=32, default="", blank=True)
    is_retryable = models.BooleanField(default=False)
    in_progress = models.BooleanField(default=False)
    last_initiated_at = models.DateTimeField(null=True, blank=True)
    next_retry_at = models.DateTimeField(null=True, blank=True)
    cooldown_reason = models.CharField(max_length=64, default="", blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "enrichment_retry_states"
        constraints = [
            models.UniqueConstraint(
                fields=["record_fingerprint", "provider"],
                name="uq_enrich_retry_fp_provider",
            ),
            models.CheckConstraint(
                condition=Q(retry_count__lte=5),
                name="chk_enrich_retry_count_max_5",
            ),
        ]
        indexes = [
            models.Index(fields=["next_retry_at"], name="enrich_retry_next_at_idx"),
        ]

    def __str__(self) -> str:
        return (
            f"EnrichmentRetryState({self.provider}, "
            f"retries={self.retry_count}/{self.MAX_RETRY_ATTEMPTS}, "
            f"outcome={self.last_outcome})"
        )


class PublicationEmbedding(models.Model):
    """Stores a single 384-dimensional vector embedding for a canonical Publication."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    publication = models.OneToOneField(
        Publication,
        on_delete=models.CASCADE,
        related_name="embedding",
    )
    embedding = VectorField(dimensions=EMBEDDING_DIMENSIONS)
    model_name = models.CharField(max_length=128)
    content_hash = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "publication_embeddings"

    def __str__(self) -> str:
        return f"PublicationEmbedding({self.publication_id}, {self.model_name})"


class FacultyEmbedding(models.Model):
    """Stores a single 384-dimensional vector embedding for a canonical FacultyProfile."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    faculty = models.OneToOneField(
        "faculty.FacultyProfile",
        on_delete=models.CASCADE,
        related_name="embedding",
    )
    embedding = VectorField(dimensions=EMBEDDING_DIMENSIONS)
    model_name = models.CharField(max_length=128)
    content_hash = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "faculty_embeddings"

    def __str__(self) -> str:
        return f"FacultyEmbedding({self.faculty_id}, {self.model_name})"
