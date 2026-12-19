"""Publication (table: publications) and PublicationAuthor (table: publication_authors) models."""

import uuid

from django.conf import settings
from django.contrib.postgres.indexes import GinIndex
from django.contrib.postgres.search import SearchVector
from django.db import models
from django.db.models import Q

from .services import normalize_doi, normalize_title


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
