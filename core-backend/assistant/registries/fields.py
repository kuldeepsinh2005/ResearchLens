"""Allowlisted field registry and explicit sensitive/internal deny list.

Matches verified Django models verbatim:
  - VenueType: JOURNAL, CONFERENCE, BOOK_CHAPTER, PATENT, OTHER
  - MetadataSource: GOOGLE_SCHOLAR, OPENALEX, CROSSREF, MANUAL
  - ApprovalStatus: PENDING, APPROVED, REJECTED
  - Publication.publication_year is non-nullable IntegerField (current schema)
  - Publication.publication_date is nullable DateField (current schema)
"""

from __future__ import annotations

from dataclasses import dataclass

from assistant.expressions import FieldDataType

VENUE_TYPE_CHOICES: frozenset[str] = frozenset({
    "JOURNAL",
    "CONFERENCE",
    "BOOK_CHAPTER",
    "PATENT",
    "OTHER",
})

METADATA_SOURCE_CHOICES: frozenset[str] = frozenset({
    "GOOGLE_SCHOLAR",
    "OPENALEX",
    "CROSSREF",
    "MANUAL",
})

APPROVAL_STATUS_CHOICES: frozenset[str] = frozenset({
    "PENDING",
    "APPROVED",
    "REJECTED",
})


@dataclass(frozen=True)
class FieldSpec:
    entity: str
    logical_name: str
    model_field: str
    data_type: FieldDataType
    nullable: bool
    searchable: bool
    filterable: bool
    projectable: bool
    aggregatable: bool
    sortable: bool = True
    visibility_requirement: str = "PUBLIC"
    completeness_note: str | None = None
    granularity: str | None = None
    enum_values: frozenset[str] = frozenset()


def _spec_key(entity: str, field_name: str) -> str:
    return f"{entity}.{field_name}"


_RAW_FIELDS: tuple[FieldSpec, ...] = (
    # Department
    FieldSpec("Department", "id", "id", FieldDataType.UUID, False, False, True, True, True),
    FieldSpec("Department", "code", "code", FieldDataType.STRING, False, True, True, True, True),
    FieldSpec("Department", "name", "name", FieldDataType.STRING, False, True, True, True, False),
    FieldSpec("Department", "is_active", "is_active", FieldDataType.BOOLEAN, False, False, True, True, False),
    # FacultyProfile (institutional_email explicitly DENIED)
    FieldSpec("FacultyProfile", "id", "id", FieldDataType.UUID, False, False, True, True, True),
    FieldSpec("FacultyProfile", "department_id", "department_id", FieldDataType.UUID, False, False, True, True, True),
    FieldSpec("FacultyProfile", "full_name", "full_name", FieldDataType.STRING, False, True, True, True, False),
    FieldSpec("FacultyProfile", "designation", "designation", FieldDataType.STRING, False, True, True, True, False),
    FieldSpec(
        "FacultyProfile",
        "qualifications",
        "qualifications",
        FieldDataType.STRING,
        True,
        True,
        True,
        True,
        False,
        completeness_note="Incomplete across active faculty; missing value does not imply absence of qualification.",
    ),
    FieldSpec(
        "FacultyProfile",
        "research_interests",
        "research_interests",
        FieldDataType.TEXT,
        True,
        True,
        True,
        True,
        False,
        completeness_note="Sparse (comma-separated string); missing value does not imply lack of expertise.",
    ),
    FieldSpec("FacultyProfile", "official_profile_url", "official_profile_url", FieldDataType.STRING, True, False, False, True, False),
    FieldSpec("FacultyProfile", "scholar_profile_url", "scholar_profile_url", FieldDataType.STRING, True, False, False, True, False),
    FieldSpec("FacultyProfile", "scholar_id", "scholar_id", FieldDataType.STRING, True, False, True, True, False),
    FieldSpec("FacultyProfile", "orcid", "orcid", FieldDataType.STRING, True, False, True, True, False),
    FieldSpec("FacultyProfile", "openalex_id", "openalex_id", FieldDataType.STRING, True, False, True, True, False),
    FieldSpec("FacultyProfile", "is_active", "is_active", FieldDataType.BOOLEAN, False, False, True, True, False),
    # Publication (normalized_doi, normalized_title, last_updated_by explicitly DENIED)
    FieldSpec("Publication", "id", "id", FieldDataType.UUID, False, False, True, True, True),
    FieldSpec("Publication", "title", "title", FieldDataType.TEXT, False, True, True, True, False),
    FieldSpec(
        "Publication",
        "doi",
        "doi",
        FieldDataType.STRING,
        True,
        False,
        True,
        True,
        True,
        completeness_note="Optional; missing DOI does not imply invalid publication.",
    ),
    FieldSpec(
        "Publication",
        "abstract",
        "abstract",
        FieldDataType.TEXT,
        True,
        True,
        True,
        True,
        False,
        completeness_note="Frequently missing; absent abstract must not imply absent topic.",
    ),
    FieldSpec(
        "Publication",
        "publication_year",
        "publication_year",
        FieldDataType.INTEGER,
        False,  # Verified: IntegerField (non-nullable in current schema)
        False,
        True,
        True,
        True,
        granularity="year",
        completeness_note="Non-nullable IntegerField in current schema; nullable-year contract rules remain future-proofed in tests.",
    ),
    FieldSpec(
        "Publication",
        "publication_date",
        "publication_date",
        FieldDataType.DATE,
        True,  # Verified: DateField(null=True, blank=True)
        False,
        True,
        True,
        True,  # Ordered date supports min/max (sum/average remain rejected by semantic validator)
        granularity="day",
        completeness_note="Nullable DateField; partial coverage prevents exact sub-year counts when null rows exist.",
    ),
    FieldSpec(
        "Publication",
        "venue_name",
        "venue_name",
        FieldDataType.STRING,
        True,
        True,
        True,
        True,
        True,
        completeness_note="Nullable; blank/missing values must be reported separately.",
    ),
    FieldSpec(
        "Publication",
        "venue_type",
        "venue_type",
        FieldDataType.ENUM,
        True,
        False,
        True,
        True,
        True,
        enum_values=VENUE_TYPE_CHOICES,
    ),
    FieldSpec("Publication", "publisher", "publisher", FieldDataType.STRING, True, True, True, True, False),
    FieldSpec(
        "Publication",
        "keywords",
        "keywords",
        FieldDataType.STRING_LIST,
        False,
        True,
        True,
        True,
        False,
        sortable=False,
        completeness_note="JSON list; empty list [] is common and distinct from SQL NULL.",
    ),
    # Kept strictly distinct per repository policy
    FieldSpec("Publication", "paper_url", "paper_url", FieldDataType.STRING, True, False, False, True, False),
    FieldSpec("Publication", "source_url", "source_url", FieldDataType.STRING, False, False, False, True, False),
    FieldSpec(
        "Publication",
        "metadata_source",
        "metadata_source",
        FieldDataType.ENUM,
        False,
        False,
        True,
        True,
        True,
        enum_values=METADATA_SOURCE_CHOICES,
    ),
    # PublicationAuthor (unclaimed_faculty_ids, updated_by explicitly DENIED)
    FieldSpec("PublicationAuthor", "id", "id", FieldDataType.UUID, False, False, True, True, True),
    FieldSpec("PublicationAuthor", "publication_id", "publication_id", FieldDataType.UUID, False, False, True, True, True),
    FieldSpec("PublicationAuthor", "faculty_id", "faculty_id", FieldDataType.UUID, True, False, True, True, True),
    FieldSpec("PublicationAuthor", "author_name", "author_name", FieldDataType.STRING, False, True, True, True, False),
    FieldSpec("PublicationAuthor", "author_position", "author_position", FieldDataType.INTEGER, False, False, True, True, True),
    FieldSpec(
        "PublicationAuthor",
        "approval_status",
        "approval_status",
        FieldDataType.ENUM,
        True,
        False,
        False,  # Restricted: cannot filter/expose PENDING or REJECTED to PUBLIC callers
        False,
        False,
        sortable=False,
        visibility_requirement="PUBLIC_APPROVED_ONLY",
        enum_values=APPROVAL_STATUS_CHOICES,
    ),
    FieldSpec(
        "PublicationAuthor",
        "is_removed",
        "is_removed",
        FieldDataType.BOOLEAN,
        False,
        False,
        False,  # Restricted moderation state
        False,
        False,
        sortable=False,
        visibility_requirement="PUBLIC_APPROVED_ONLY",
    ),
)

FIELD_REGISTRY: dict[str, FieldSpec] = {_spec_key(f.entity, f.logical_name): f for f in _RAW_FIELDS}

DENIED_FIELDS: frozenset[str] = frozenset({
    # User private / auth fields
    "User.email",
    "User.password",
    "User.last_login",
    "User.is_staff",
    "User.is_superuser",
    "User.is_active",
    "User.role",
    "User.department",
    "User.department_id",
    "User.groups",
    "User.user_permissions",
    # FacultyProfile private / internal fields
    "FacultyProfile.institutional_email",
    "FacultyProfile.user",
    "FacultyProfile.user_id",
    # Publication internal fields
    "Publication.last_updated_by",
    "Publication.last_updated_by_id",
    "Publication.normalized_doi",
    "Publication.normalized_title",
    # PublicationAuthor internal fields
    "PublicationAuthor.unclaimed_faculty_ids",
    "PublicationAuthor.updated_by",
    "PublicationAuthor.updated_by_id",
    # Embedding vectors (internal only)
    "PublicationEmbedding.embedding",
    "FacultyEmbedding.embedding",
})


def get_field(entity: str, field_name: str) -> FieldSpec | None:
    return FIELD_REGISTRY.get(_spec_key(entity, field_name))


def is_denied_field(entity: str, field_name: str) -> bool:
    return _spec_key(entity, field_name) in DENIED_FIELDS
