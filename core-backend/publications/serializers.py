"""Serializers for canonical publications, shared metadata updates, and faculty associations."""

from rest_framework import serializers

from accounts.models import UserRole

from .models import (
    ApprovalStatus,
    DuplicateDecision,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
    VenueType,
)
from .services import normalize_doi, normalize_title


class PublicAuthorSerializer(serializers.ModelSerializer):
    """Public ordered author list without exposing association status or internal IDs."""

    class Meta:
        model = PublicationAuthor
        fields = ("author_name", "author_position")
        read_only_fields = fields


class PublicPublicationSerializer(serializers.ModelSerializer):
    """Public canonical publication metadata with ordered author names."""

    authors = PublicAuthorSerializer(many=True, read_only=True)
    associated_faculty = serializers.SerializerMethodField()

    class Meta:
        model = Publication
        fields = (
            "id",
            "title",
            "doi",
            "abstract",
            "publication_year",
            "publication_date",
            "venue_name",
            "venue_type",
            "publisher",
            "keywords",
            "paper_url",
            "source_url",
            "metadata_source",
            "authors",
            "associated_faculty",
            "created_at",
            "updated_at",
        )
        read_only_fields = fields

    def get_associated_faculty(self, obj: Publication) -> list[dict]:
        """Return only approved, non-removed associations for active faculty/users/departments."""
        links = sorted(obj.authors.all(), key=lambda link: link.author_position)
        return [
            {
                "faculty_profile_id": str(link.faculty_id),
                "full_name": link.faculty.full_name,
                "designation": link.faculty.designation,
                "department_code": link.faculty.department.code,
                "author_position": link.author_position,
            }
            for link in links
            if (
                link.approval_status == ApprovalStatus.APPROVED
                and not link.is_removed
                and link.faculty_id is not None
                and link.faculty.is_active
                and link.faculty.user.is_active
                and link.faculty.department.is_active
            )
        ]


class PublicationMetadataUpdateSerializer(serializers.ModelSerializer):
    """Strict allowlist for shared canonical metadata edits by associated faculty and scoped admins."""

    source_url = serializers.CharField(
        max_length=1000,
        required=False,
        allow_blank=True,
        allow_null=True,
    )

    EDITABLE_FIELDS = {
        "title",
        "doi",
        "abstract",
        "publication_year",
        "publication_date",
        "venue_name",
        "venue_type",
        "publisher",
        "keywords",
        "paper_url",
        "source_url",
    }

    class Meta:
        model = Publication
        fields = (
            "title",
            "doi",
            "abstract",
            "publication_year",
            "publication_date",
            "venue_name",
            "venue_type",
            "publisher",
            "keywords",
            "paper_url",
            "source_url",
        )

    def validate_source_url(self, value):
        return value or ""

    # Keep your existing validate_title(), validate_publication_year()
    # and validate() methods unchanged.
    def validate_title(self, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError("Title cannot be blank.")
        if len(normalize_title(cleaned)) > 512:
            raise serializers.ValidationError(
                "Normalized title exceeds maximum length of 512 characters."
            )
        return cleaned

    def validate_publication_year(self, value: int) -> int:
        if value < 1:
            raise serializers.ValidationError("Publication year must be at least 1.")
        return value

    def validate(self, attrs):
        if isinstance(self.initial_data, dict):
            disallowed = sorted(set(self.initial_data.keys()) - self.EDITABLE_FIELDS)
            if disallowed:
                raise serializers.ValidationError(
                    {field: "This field cannot be modified via publication metadata update." for field in disallowed}
                )

        if "doi" in attrs:
            norm_doi = normalize_doi(attrs["doi"])
            if norm_doi is not None:
                conflict_qs = Publication.objects.filter(normalized_doi=norm_doi)
                if self.instance is not None:
                    conflict_qs = conflict_qs.exclude(pk=self.instance.pk)
                if conflict_qs.exists():
                    raise serializers.ValidationError(
                        {"doi": "A publication with this normalized DOI already exists."}
                    )

        return attrs


class FacultyAssociationSerializer(serializers.ModelSerializer):
    """Faculty member's own PublicationAuthor association with canonical publication details."""

    publication = PublicPublicationSerializer(read_only=True)
    is_publicly_visible = serializers.BooleanField(read_only=True)
    author_slots = serializers.SerializerMethodField()

    class Meta:
        model = PublicationAuthor
        fields = (
            "id",
            "author_name",
            "author_position",
            "approval_status",
            "is_removed",
            "is_publicly_visible",
            "created_at",
            "updated_at",
            "author_slots",
            "publication",
        )
        read_only_fields = fields

    def get_author_slots(self, obj: PublicationAuthor) -> list[dict]:
        """Expose ordered canonical slots with occupancy flags without leaking other faculty identities."""
        authors = sorted(obj.publication.authors.all(), key=lambda a: a.author_position)
        return [
            {
                "author_position": author.author_position,
                "author_name": author.author_name,
                "is_occupied": author.faculty_id is not None,
                "is_self": (obj.faculty_id is not None and author.faculty_id == obj.faculty_id),
            }
            for author in authors
        ]


class CorrectAuthorPositionSerializer(serializers.Serializer):
    """Validate target author_position for faculty self-correction."""

    author_position = serializers.IntegerField(required=True, min_value=1)

    def validate_author_position(self, value: int) -> int:
        if isinstance(self.initial_data, dict) and isinstance(self.initial_data.get("author_position"), bool):
            raise serializers.ValidationError("author_position must be an integer >= 1.")
        return value


class ReaddDismissedPublicationSerializer(serializers.Serializer):
    """Reject client-supplied target positions; re-add always uses the original dismissed position."""

    def validate(self, attrs):
        if isinstance(self.initial_data, dict) and self.initial_data.get("author_position") is not None:
            raise serializers.ValidationError(
                {
                    "author_position": (
                        "You can only re-add your original dismissed author position; "
                        "specifying another position is not permitted."
                    )
                }
            )
        return attrs


class FacultyDismissedPublicationSerializer(serializers.ModelSerializer):
    """Private serializer for a faculty member's rejected/unclaimed/legacy-dismissed slots."""

    publication_id = serializers.UUIDField(source="publication.id", read_only=True)
    title = serializers.CharField(source="publication.title", read_only=True)
    publication_year = serializers.IntegerField(source="publication.publication_year", read_only=True)
    venue_name = serializers.CharField(source="publication.venue_name", read_only=True)
    paper_url = serializers.URLField(source="publication.paper_url", read_only=True)
    doi = serializers.CharField(source="publication.doi", read_only=True)
    action = serializers.SerializerMethodField()
    is_position_occupied = serializers.SerializerMethodField()

    class Meta:
        model = PublicationAuthor
        fields = (
            "publication_id",
            "title",
            "publication_year",
            "venue_name",
            "paper_url",
            "doi",
            "author_position",
            "author_name",
            "action",
            "is_position_occupied",
        )
        read_only_fields = fields

    def get_action(self, obj: PublicationAuthor) -> str | None:
        from .services import get_faculty_suppression_action

        faculty_profile = self.context.get("faculty_profile")
        if faculty_profile is None:
            return None
        return get_faculty_suppression_action(obj, faculty_profile.id)

    def get_is_position_occupied(self, obj: PublicationAuthor) -> bool:
        faculty_profile = self.context.get("faculty_profile")
        if obj.faculty_id is None:
            return False
        if faculty_profile is not None and obj.faculty_id == faculty_profile.id:
            return False
        return True


class AdminAuthorSerializer(serializers.ModelSerializer):
    """Admin-only ordered author serializer exposing slot ID, occupancy, and association state."""

    is_claimed = serializers.SerializerMethodField()
    faculty_id = serializers.SerializerMethodField()
    faculty_name = serializers.SerializerMethodField()
    department_id = serializers.SerializerMethodField()
    department_code = serializers.SerializerMethodField()
    faculty_is_active = serializers.SerializerMethodField()
    faculty = serializers.SerializerMethodField()
    is_publicly_visible = serializers.BooleanField(read_only=True)

    class Meta:
        model = PublicationAuthor
        fields = (
            "id",
            "author_name",
            "author_position",
            "is_claimed",
            "faculty_id",
            "faculty_name",
            "department_id",
            "department_code",
            "faculty_is_active",
            "faculty",
            "approval_status",
            "is_removed",
            "is_publicly_visible",
            "updated_at",
        )
        read_only_fields = fields

    def get_is_claimed(self, obj: PublicationAuthor) -> bool:
        return obj.faculty_id is not None

    def get_faculty_id(self, obj: PublicationAuthor) -> str | None:
        return str(obj.faculty_id) if obj.faculty_id is not None else None

    def get_faculty_name(self, obj: PublicationAuthor) -> str | None:
        return obj.faculty.full_name if obj.faculty_id is not None else None

    def get_department_id(self, obj: PublicationAuthor) -> str | None:
        return str(obj.faculty.department_id) if obj.faculty_id is not None else None

    def get_department_code(self, obj: PublicationAuthor) -> str | None:
        return obj.faculty.department.code if obj.faculty_id is not None else None

    def get_faculty_is_active(self, obj: PublicationAuthor) -> bool | None:
        return obj.faculty.is_active if obj.faculty_id is not None else None

    def get_faculty(self, obj: PublicationAuthor) -> dict | None:
        if obj.faculty_id is None:
            return None
        fac = obj.faculty
        return {
            "id": str(fac.id),
            "full_name": fac.full_name,
            "designation": fac.designation,
            "department_id": str(fac.department_id),
            "department_code": fac.department.code,
            "department_name": fac.department.name,
            "is_active": fac.is_active,
        }


class AdminPublicationSerializer(serializers.ModelSerializer):
    """Admin-only canonical publication serializer with full author/association details and scope flags."""

    authors = AdminAuthorSerializer(many=True, read_only=True)
    departments = serializers.SerializerMethodField()
    is_cross_department = serializers.SerializerMethodField()
    is_manageable = serializers.SerializerMethodField()

    class Meta:
        model = Publication
        fields = (
            "id",
            "title",
            "doi",
            "abstract",
            "publication_year",
            "publication_date",
            "venue_name",
            "venue_type",
            "publisher",
            "keywords",
            "paper_url",
            "source_url",
            "metadata_source",
            "authors",
            "departments",
            "is_cross_department",
            "is_manageable",
            "created_at",
            "updated_at",
        )
        read_only_fields = fields

    def get_departments(self, obj: Publication) -> list[dict]:
        seen = {}
        for link in sorted(obj.authors.all(), key=lambda a: a.author_position):
            if link.faculty_id is not None:
                dept = link.faculty.department
                if dept.id not in seen:
                    seen[dept.id] = {
                        "id": str(dept.id),
                        "code": dept.code,
                        "name": dept.name,
                    }
        return list(seen.values())

    def get_is_cross_department(self, obj: Publication) -> bool:
        dept_ids = {
            link.faculty.department_id
            for link in obj.authors.all()
            if link.faculty_id is not None
        }
        return len(dept_ids) > 1

    def get_is_manageable(self, obj: Publication) -> bool:
        from accounts.models import UserRole

        request = self.context.get("request")
        user = getattr(request, "user", None)
        if not user or not user.is_authenticated:
            return False
        if user.role == UserRole.SUPER_ADMIN:
            return True
        if user.role != UserRole.DEPT_ADMIN or user.department_id is None:
            return False
        dept_ids = {
            link.faculty.department_id
            for link in obj.authors.all()
            if link.faculty_id is not None
        }
        return dept_ids == {user.department_id}


class AdminAuthorNameSerializer(serializers.Serializer):
    """Validate canonical author_name for admin add/edit."""

    author_name = serializers.CharField(required=True, allow_blank=False, max_length=200)

    def validate_author_name(self, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError("author_name cannot be blank.")
        return cleaned


class AdminAuthorReorderSerializer(serializers.Serializer):
    """Validate ordered list of PublicationAuthor UUIDs for atomic reordering."""

    author_ids = serializers.ListField(
        child=serializers.UUIDField(),
        required=True,
        allow_empty=False,
    )


class AdminAuthorAssignSerializer(serializers.Serializer):
    """Validate faculty_profile_id for explicit admin slot assignment."""

    faculty_profile_id = serializers.UUIDField(required=True)


class AdminAuthorReassignSerializer(serializers.Serializer):
    """Validate target_author_id for moving a faculty association to an unclaimed slot."""

    target_author_id = serializers.UUIDField(required=True)


class AdminAuthorSwapSerializer(serializers.Serializer):
    """Validate two author slot UUIDs for atomic faculty swap."""

    author_id_a = serializers.UUIDField(required=True)
    author_id_b = serializers.UUIDField(required=True)


class AdminAuthorStatusSerializer(serializers.Serializer):
    """Validate explicit admin association lifecycle action."""

    action = serializers.ChoiceField(choices=["APPROVE", "REJECT", "HIDE", "RESTORE"])


class EnrichmentSearchSerializer(serializers.Serializer):
    """Validate DOI or bibliographic query input for external enrichment search."""

    doi = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=255,
    )
    query = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=512,
    )

    def validate(self, attrs):
        normalized_doi_val = normalize_doi(attrs.get("doi"))
        cleaned_query = (attrs.get("query") or "").strip() or None
        if not normalized_doi_val and not cleaned_query:
            raise serializers.ValidationError(
                "Provide at least one non-empty 'doi' or 'query'."
            )
        return {"doi": normalized_doi_val, "query": cleaned_query}


class ManualDuplicatePreviewSerializer(serializers.Serializer):
    """Validate candidate metadata for read-only Manual Submit duplicate preview."""

    title = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=512,
        default="",
    )
    doi = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=255,
        default=None,
    )
    publication_year = serializers.IntegerField(
        required=False,
        allow_null=True,
        min_value=1,
        default=None,
    )
    venue_name = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=350,
        default=None,
    )
    authors = serializers.ListField(required=False, default=list)

    def validate(self, attrs):
        title = (attrs.get("title") or "").strip()
        doi = (attrs.get("doi") or "").strip()
        if not title and not doi:
            raise serializers.ValidationError("Provide at least 'title' or 'doi' to check for duplicates.")
        attrs["title"] = title
        attrs["doi"] = doi or None
        return attrs


class ManualAuthorInputSerializer(serializers.Serializer):
    """Validate a single ordered author entry for manual publication submission."""

    author_name = serializers.CharField(
        required=True,
        allow_blank=False,
        max_length=200,
    )
    author_position = serializers.IntegerField(required=True, min_value=1)
    faculty_profile_id = serializers.UUIDField(
        required=False,
        allow_null=True,
        default=None,
    )

    def validate_author_name(self, value):
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError("author_name cannot be blank.")
        return cleaned


class ManualSubmitReuseSerializer(serializers.Serializer):
    """Workflow A: Reuse an existing canonical publication and link caller."""

    existing_publication_id = serializers.UUIDField(required=True)
    author_position = serializers.IntegerField(
        required=False,
        allow_null=True,
        min_value=1,
        default=None,
    )
    author_name = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=200,
        default=None,
    )


class ManualSubmitCreateSerializer(serializers.Serializer):
    """Workflow B: Create a new canonical publication and ordered author rows."""

    title = serializers.CharField(required=True, allow_blank=False, max_length=512)
    doi = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=255,
        default=None,
    )
    abstract = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        default=None,
    )
    publication_year = serializers.IntegerField(required=True, min_value=1)
    publication_date = serializers.DateField(
        required=False,
        allow_null=True,
        default=None,
    )
    venue_name = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=350,
        default=None,
    )
    venue_type = serializers.ChoiceField(
        choices=VenueType.choices,
        required=False,
        allow_null=True,
        default=None,
    )
    publisher = serializers.CharField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=200,
        default=None,
    )
    keywords = serializers.ListField(
        child=serializers.CharField(allow_blank=False, max_length=128),
        required=False,
        default=list,
    )
    paper_url = serializers.URLField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=1000,
        default=None,
    )
    source_url = serializers.URLField(
        required=False,
        allow_blank=True,
        allow_null=True,
        max_length=1000,
        default="",
    )
    metadata_source = serializers.ChoiceField(
        choices=MetadataSource.choices,
        required=False,
        default=MetadataSource.MANUAL,
    )
    authors = ManualAuthorInputSerializer(many=True, required=True)

    def validate_title(self, value):
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError("title cannot be blank.")
        if len(normalize_title(cleaned)) > 512:
            raise serializers.ValidationError(
                "Normalized title exceeds maximum length of 512 characters."
            )
        return cleaned

    def validate_doi(self, value):
        return (value or "").strip() or None

    def validate_abstract(self, value):
        return (value or "").strip() or None

    def validate_venue_name(self, value):
        return (value or "").strip() or None

    def validate_publisher(self, value):
        return (value or "").strip() or None

    def validate_paper_url(self, value):
        return (value or "").strip() or None

    def validate_source_url(self, value):
        return (value or "").strip()

    def validate_authors(self, value):
        if not value:
            raise serializers.ValidationError("At least one author is required.")

        positions = [entry["author_position"] for entry in value]
        if len(set(positions)) != len(positions):
            raise serializers.ValidationError(
                "Author positions must not contain duplicates."
            )
        if sorted(positions) != list(range(1, len(value) + 1)):
            raise serializers.ValidationError(
                "Author positions must be sequential starting from 1."
            )

        faculty_ids = [
            entry["faculty_profile_id"]
            for entry in value
            if entry.get("faculty_profile_id") is not None
        ]
        if len(set(faculty_ids)) != len(faculty_ids):
            raise serializers.ValidationError(
                "Duplicate faculty_profile_id values are not allowed in authors."
            )

        submitter = self.context["faculty_profile"]
        submitter_matches = [fid for fid in faculty_ids if fid == submitter.id]
        if len(submitter_matches) != 1:
            raise serializers.ValidationError(
                "Exactly one author entry must be linked to your own faculty profile."
            )

        return value


MAX_DISCOVERY_BIBTEX_CHARS = 512 * 1024
MAX_DISCOVERY_RECORDS = 200


class DiscoveryPreviewSerializer(serializers.Serializer):
    """Validate BibTeX or structured JSON discovery payload (mutually exclusive)."""

    bibtex = serializers.CharField(
        required=False,
        allow_blank=False,
        max_length=MAX_DISCOVERY_BIBTEX_CHARS,
    )
    records = serializers.ListField(
        required=False,
        allow_empty=False,
        max_length=MAX_DISCOVERY_RECORDS,
    )

    def validate(self, attrs):
        has_bibtex = "bibtex" in attrs
        has_records = "records" in attrs
        if has_bibtex and has_records:
            raise serializers.ValidationError(
                "Provide either 'bibtex' or 'records', not both."
            )
        if not has_bibtex and not has_records:
            raise serializers.ValidationError(
                "Provide either 'bibtex' or 'records'."
            )
        return attrs


class DiscoveryEnrichSerializer(DiscoveryPreviewSerializer):
    """Validate explicit read-only Scholar metadata enrichment requests."""

    indices = serializers.ListField(
        child=serializers.IntegerField(min_value=0),
        required=False,
        allow_empty=True,
    )

    def validate_indices(self, value):
        raw_list = self.initial_data.get("indices") if isinstance(self.initial_data, dict) else None
        if isinstance(raw_list, list):
            for raw_item in raw_list:
                if isinstance(raw_item, bool) or not isinstance(raw_item, int):
                    raise serializers.ValidationError(
                        "indices must contain non-negative integers only."
                    )
        deduped: list[int] = []
        for idx in value:
            if idx not in deduped:
                deduped.append(idx)
        return deduped


class DiscoveryEnrichRetrySerializer(serializers.Serializer):
    """Validate explicit per-paper, per-provider read-only metadata enrichment retry."""

    ALLOWED_KEYS = frozenset({"record", "providers", "index", "attempt", "retry_token"})
    ALLOWED_PROVIDERS = frozenset({"CROSSREF", "OPENALEX"})

    record = serializers.DictField(required=True, allow_empty=False)
    providers = serializers.ListField(
        child=serializers.CharField(allow_blank=False),
        required=True,
        allow_empty=False,
    )
    retry_token = serializers.CharField(required=True, allow_blank=False)
    index = serializers.IntegerField(min_value=0, required=False, default=0)
    attempt = serializers.IntegerField(min_value=1, max_value=5, required=False, default=None)

    def validate(self, attrs):
        if isinstance(self.initial_data, dict):
            unknown = sorted(set(self.initial_data.keys()) - self.ALLOWED_KEYS)
            if unknown:
                raise serializers.ValidationError(
                    {key: "Unexpected field." for key in unknown}
                )
            for int_field in ("index", "attempt"):
                if int_field in self.initial_data and isinstance(
                    self.initial_data[int_field], bool
                ):
                    raise serializers.ValidationError(
                        {int_field: "Must be an integer, not a boolean."}
                    )

        record = attrs["record"]
        title = record.get("title")
        doi = record.get("doi")
        has_title = isinstance(title, str) and bool(title.strip())
        has_doi = isinstance(doi, str) and bool(doi.strip())
        if not has_title and not has_doi:
            raise serializers.ValidationError(
                {"record": "Record must include a non-empty 'title' or 'doi'."}
            )
        return attrs

    def validate_providers(self, value):
        deduped: list[str] = []
        for raw in value:
            prov = raw.strip().upper()
            if prov not in self.ALLOWED_PROVIDERS:
                raise serializers.ValidationError(
                    f"Unsupported provider '{raw}'. Allowed providers: CROSSREF, OPENALEX."
                )
            if prov not in deduped:
                deduped.append(prov)
        if len(deduped) != 1:
            raise serializers.ValidationError(
                "Retry exactly one provider per request."
            )
        return deduped


class DiscoveryImportSerializer(DiscoveryPreviewSerializer):
    """Validate discovery import payload with candidate and author-position confirmations."""

    confirmed_matches = serializers.DictField(
        child=serializers.UUIDField(),
        required=False,
        default=dict,
    )
    author_positions = serializers.DictField(
        child=serializers.IntegerField(min_value=1),
        required=False,
        default=dict,
    )
    confirmed_new_indices = serializers.ListField(
        child=serializers.IntegerField(min_value=0),
        required=False,
        default=list,
    )

    def _normalize_index_map(self, mapping: dict, field_name: str) -> dict:
        normalized = {}
        for raw_key, val in mapping.items():
            key_str = str(raw_key).strip()
            if not key_str.isdigit():
                raise serializers.ValidationError(
                    {field_name: f"Keys must be non-negative integer item indices (got '{raw_key}')."}
                )
            canonical_key = str(int(key_str))
            if canonical_key in normalized:
                raise serializers.ValidationError(
                    {field_name: f"Duplicate item index '{canonical_key}' in {field_name}."}
                )
            normalized[canonical_key] = val
        return normalized

    def validate_confirmed_matches(self, value):
        return {
            k: str(v)
            for k, v in self._normalize_index_map(value, "confirmed_matches").items()
        }

    def validate_author_positions(self, value):
        raw_map = (
            self.initial_data.get("author_positions")
            if isinstance(self.initial_data, dict)
            else None
        )
        if isinstance(raw_map, dict):
            for raw_k, raw_v in raw_map.items():
                if isinstance(raw_v, bool) or not isinstance(raw_v, int):
                    raise serializers.ValidationError(
                        f"Position for key '{raw_k}' must be a positive integer."
                    )
        return self._normalize_index_map(value, "author_positions")

    def validate_confirmed_new_indices(self, value):
        raw_list = (
            self.initial_data.get("confirmed_new_indices")
            if isinstance(self.initial_data, dict)
            else None
        )
        if isinstance(raw_list, list):
            for raw_item in raw_list:
                if isinstance(raw_item, bool) or not isinstance(raw_item, int):
                    raise serializers.ValidationError(
                        "confirmed_new_indices entries must be non-negative integers."
                    )
        seen = set()
        normalized = []
        for idx in value:
            if idx in seen:
                raise serializers.ValidationError(
                    f"Duplicate item index '{idx}' in confirmed_new_indices."
                )
            seen.add(idx)
            normalized.append(int(idx))
        return normalized

    def validate(self, attrs):
        attrs = super().validate(attrs)
        matches = attrs.get("confirmed_matches") or {}
        new_indices = attrs.get("confirmed_new_indices") or []
        overlap = sorted(set(matches.keys()) & {str(i) for i in new_indices})
        if overlap:
            raise serializers.ValidationError(
                {
                    "confirmed_new_indices": (
                        "An item index cannot appear in both confirmed_matches and "
                        f"confirmed_new_indices: {', '.join(overlap)}."
                    )
                }
            )
        return attrs


class FacultyWorksDiscoverySerializer(serializers.Serializer):
    """Input serializer for read-only automatic faculty works discovery preview."""

    enrich_incomplete = serializers.BooleanField(required=False, default=True)
    current_year_only = serializers.BooleanField(required=False, default=False)


class FacultyWorksDiscoveryImportSerializer(serializers.Serializer):
    """Input serializer for importing confirmed Phase 4/9 discovered works via Phase 7."""

    candidates = serializers.ListField(
        child=serializers.DictField(),
        allow_empty=False,
    )
    confirmed_matches = serializers.DictField(
        child=serializers.UUIDField(),
        required=False,
        default=dict,
    )
    confirmed_new_indices = serializers.ListField(
        child=serializers.IntegerField(min_value=0),
        required=False,
        default=list,
    )
    author_positions = serializers.DictField(
        child=serializers.IntegerField(min_value=1),
        required=False,
        default=dict,
    )

    def _normalize_index_map(self, mapping: dict, field_name: str) -> dict:
        normalized = {}
        total = len(self.initial_data.get("candidates") or []) if isinstance(self.initial_data, dict) else 0
        for raw_key, val in mapping.items():
            key_str = str(raw_key).strip()
            if not key_str.isdigit():
                raise serializers.ValidationError(
                    {field_name: f"Keys must be non-negative integer indices (got '{raw_key}')."}
                )
            idx_int = int(key_str)
            if idx_int < 0 or idx_int >= total:
                raise serializers.ValidationError(
                    {field_name: f"Index '{idx_int}' is out of range for candidates."}
                )
            canonical_key = str(idx_int)
            if canonical_key in normalized:
                raise serializers.ValidationError(
                    {field_name: f"Duplicate index '{canonical_key}' in {field_name}."}
                )
            normalized[canonical_key] = val
        return normalized

    def validate_confirmed_matches(self, value):
        return {
            k: str(v)
            for k, v in self._normalize_index_map(value, "confirmed_matches").items()
        }

    def validate_confirmed_new_indices(self, value):
        raw_list = (
            self.initial_data.get("confirmed_new_indices")
            if isinstance(self.initial_data, dict)
            else None
        )
        if isinstance(raw_list, list):
            for raw_item in raw_list:
                if isinstance(raw_item, bool) or not isinstance(raw_item, int):
                    raise serializers.ValidationError(
                        "confirmed_new_indices must contain non-negative integers only."
                    )
        total = len(self.initial_data.get("candidates") or []) if isinstance(self.initial_data, dict) else 0
        deduped: list[int] = []
        for idx_int in value:
            if idx_int < 0 or idx_int >= total:
                raise serializers.ValidationError(
                    f"Index '{idx_int}' is out of range for candidates."
                )
            if idx_int not in deduped:
                deduped.append(idx_int)
        return deduped

    def validate_author_positions(self, value):
        raw_map = (
            self.initial_data.get("author_positions")
            if isinstance(self.initial_data, dict)
            else None
        )
        if isinstance(raw_map, dict):
            for raw_k, raw_v in raw_map.items():
                if isinstance(raw_v, bool) or not isinstance(raw_v, int):
                    raise serializers.ValidationError(
                        f"Position for key '{raw_k}' must be a positive integer."
                    )
        return self._normalize_index_map(value, "author_positions")

    def validate(self, attrs):
        matches = attrs.get("confirmed_matches") or {}
        new_indices = {str(i) for i in (attrs.get("confirmed_new_indices") or [])}
        overlap = set(matches.keys()) & new_indices
        if overlap:
            raise serializers.ValidationError(
                {
                    "confirmed_new_indices": (
                        f"Indices {sorted(overlap)} cannot be in both confirmed_matches and confirmed_new_indices."
                    )
                }
            )
        return attrs


class PublicationMergeSerializer(serializers.Serializer):
    """Input serializer for confirmed duplicate publication merging."""

    source_publication_id = serializers.UUIDField()
    target_publication_id = serializers.UUIDField()

    def validate(self, attrs):
        if attrs["source_publication_id"] == attrs["target_publication_id"]:
            raise serializers.ValidationError(
                {"target_publication_id": "Source and target publications must be different."}
            )
        return attrs


class ExtractTopicsSerializer(serializers.Serializer):
    """Input serializer for optional NLP topic suggestion."""

    title = serializers.CharField(required=True, allow_blank=False, max_length=1000)
    abstract = serializers.CharField(required=False, allow_blank=True, allow_null=True, default=None)

    def validate_title(self, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise serializers.ValidationError("Title cannot be blank.")
        return cleaned


_ALLOWED_EVIDENCE_KEYS = (
    "doi_match",
    "title_exact",
    "title_seq_ratio",
    "title_token_jaccard",
    "title_token_containment",
    "min_tokens",
    "min_sig_tokens",
    "year_diff",
    "author_exact_matches",
    "author_variant_matches",
    "author_exact_overlap",
    "venue_match",
    "metadata_discrepancies",
    "matched_rules",
    "summary",
)

_COMPARISON_FIELD_ORDER = ("doi", "title", "publication_year", "venue", "authors")
_ALLOWED_COMPARISON_META_KEYS = {
    "doi": ("doi_match",),
    "title": (
        "title_exact",
        "title_seq_ratio",
        "title_token_jaccard",
        "title_token_containment",
        "shared_significant_tokens",
        "left_only_significant_tokens",
        "right_only_significant_tokens",
    ),
    "publication_year": ("year_diff",),
    "venue": ("venue_match",),
    "authors": (
        "matched_exact",
        "matched_variant",
        "left_unmatched",
        "right_unmatched",
        "author_exact_matches",
        "author_variant_matches",
        "author_exact_overlap",
    ),
}
_REDACTED_COMPARISON_DETAIL = (
    "Comparison details are restricted because one or both publications are not visible to your account."
)


def _sanitize_pub_snapshot(snapshot: dict | None) -> dict | None:
    if not isinstance(snapshot, dict):
        return None
    raw_authors = snapshot.get("authors") or []
    safe_authors = [
        {
            "author_name": a.get("author_name"),
            "author_position": a.get("author_position"),
        }
        for a in raw_authors
        if isinstance(a, dict)
    ]
    return {
        "id": snapshot.get("id"),
        "redacted": False,
        "title": snapshot.get("title"),
        "doi": snapshot.get("doi"),
        "publication_year": snapshot.get("publication_year"),
        "venue_name": snapshot.get("venue_name"),
        "authors": safe_authors,
    }


def _build_redacted_pub_stub(pub_uuid) -> dict:
    return {
        "id": str(pub_uuid) if pub_uuid is not None else None,
        "redacted": True,
        "title": "Restricted publication",
        "doi": None,
        "publication_year": None,
        "venue_name": None,
        "authors": [],
    }


def _build_redacted_comparison() -> dict:
    return {
        "version": 1,
        "classification": None,
        "safe_to_reuse": None,
        "requires_review": None,
        "matched_rules": [],
        "metadata_discrepancies": [],
        "summary": _REDACTED_COMPARISON_DETAIL,
        "comparison_redacted": True,
        "significant_tokens": {
            "shared": [],
            "left_only": [],
            "right_only": [],
        },
        "fields": [
            {
                "field": field_name,
                "status": "UNAVAILABLE",
                "match_kind": "REDACTED",
                "left_value": None,
                "right_value": None,
                "detail": _REDACTED_COMPARISON_DETAIL,
                "meta": {},
            }
            for field_name in _COMPARISON_FIELD_ORDER
        ],
    }


def _sanitize_author_match_list(raw_list) -> list[dict]:
    if not isinstance(raw_list, list):
        return []
    return [
        {"left": item.get("left"), "right": item.get("right")}
        for item in raw_list
        if isinstance(item, dict) and "left" in item and "right" in item
    ]


def _sanitize_comparison(raw_comparison: dict | None) -> dict | None:
    """Strictly allowlist comparison evidence fields and drop any unexpected keys."""
    if not isinstance(raw_comparison, dict):
        return None
    raw_tokens = raw_comparison.get("significant_tokens")
    safe_tokens = {
        "shared": list(raw_tokens.get("shared") or []) if isinstance(raw_tokens, dict) else [],
        "left_only": list(raw_tokens.get("left_only") or []) if isinstance(raw_tokens, dict) else [],
        "right_only": list(raw_tokens.get("right_only") or []) if isinstance(raw_tokens, dict) else [],
    }
    safe_fields: list[dict] = []
    for raw_field in raw_comparison.get("fields") or []:
        if not isinstance(raw_field, dict):
            continue
        field_name = raw_field.get("field")
        if field_name not in _ALLOWED_COMPARISON_META_KEYS:
            continue
        raw_meta = raw_field.get("meta") if isinstance(raw_field.get("meta"), dict) else {}
        safe_meta: dict = {}
        for key in _ALLOWED_COMPARISON_META_KEYS[field_name]:
            if key not in raw_meta:
                continue
            if key in ("matched_exact", "matched_variant"):
                safe_meta[key] = _sanitize_author_match_list(raw_meta[key])
            elif key in (
                "shared_significant_tokens",
                "left_only_significant_tokens",
                "right_only_significant_tokens",
                "left_unmatched",
                "right_unmatched",
            ):
                safe_meta[key] = list(raw_meta[key] or [])
            else:
                safe_meta[key] = raw_meta[key]
        safe_fields.append(
            {
                "field": field_name,
                "status": raw_field.get("status"),
                "match_kind": raw_field.get("match_kind"),
                "left_value": raw_field.get("left_value"),
                "right_value": raw_field.get("right_value"),
                "detail": raw_field.get("detail"),
                "meta": safe_meta,
            }
        )
    return {
        "version": raw_comparison.get("version", 1),
        "classification": raw_comparison.get("classification"),
        "safe_to_reuse": raw_comparison.get("safe_to_reuse"),
        "requires_review": raw_comparison.get("requires_review"),
        "matched_rules": list(raw_comparison.get("matched_rules") or []),
        "metadata_discrepancies": list(raw_comparison.get("metadata_discrepancies") or []),
        "summary": raw_comparison.get("summary") or "",
        "comparison_redacted": False,
        "significant_tokens": safe_tokens,
        "fields": safe_fields,
    }


_ALLOWED_DISCOVERY_KEYS = ("origin", "scan_run_id", "scan_started_at", "initiated_by_role")


def _sanitize_discovery_metadata(raw_discovery) -> dict | None:
    if not isinstance(raw_discovery, dict):
        return None
    return {k: raw_discovery[k] for k in _ALLOWED_DISCOVERY_KEYS if k in raw_discovery}


def _sanitize_evidence_snapshot(raw_snapshot: dict | None) -> dict:
    """Strictly allowlist safe bibliographic and matching fields; strip all internal IDs/states."""
    if not isinstance(raw_snapshot, dict):
        return {}
    raw_evidence = raw_snapshot.get("evidence")
    safe_evidence = (
        {k: raw_evidence[k] for k in _ALLOWED_EVIDENCE_KEYS if k in raw_evidence}
        if isinstance(raw_evidence, dict)
        else {}
    )
    safe_comparison = _sanitize_comparison(raw_snapshot.get("comparison"))
    out = {
        "pair_tier": raw_snapshot.get("pair_tier"),
        "safe_to_reuse": raw_snapshot.get("safe_to_reuse"),
        "requires_review": raw_snapshot.get("requires_review"),
        "summary": raw_snapshot.get("summary"),
        "comparison_redacted": False,
        "evidence": safe_evidence,
        "comparison": safe_comparison,
        "publication_a": _sanitize_pub_snapshot(raw_snapshot.get("publication_a")),
        "publication_b": _sanitize_pub_snapshot(raw_snapshot.get("publication_b")),
    }
    safe_discovery = _sanitize_discovery_metadata(raw_snapshot.get("discovery"))
    if safe_discovery:
        out["discovery"] = safe_discovery
    return out


def can_view_publication_for_comparison(user, pub: Publication | None) -> bool:
    """Evaluate per-publication visibility for duplicate comparison read-time projection.

    Rules:
    - SUPER_ADMIN: always allowed (including stored snapshots for deleted publications).
    - Deleted publication (pub is None): denied for non-SUPER_ADMIN users.
    - Public publication (matches get_public_publications_queryset(): at least one active
      APPROVED, is_removed=False faculty author with active user and department): allowed.
    - DEPT_ADMIN (non-public): allowed only if live active APPROVED, is_removed=False author
      with active user and department belongs to admin's own department.
    - FACULTY (non-public): allowed only for APPROVED or PENDING non-removed own association.
      REJECTED or removed associations do NOT grant ongoing private publication access.
    - Public/unauthenticated visitor: public publications only.
    """
    is_authenticated = bool(user is not None and getattr(user, "is_authenticated", False))
    role = getattr(user, "role", None) if is_authenticated else None

    if role == UserRole.SUPER_ADMIN:
        return True
    if pub is None:
        return False

    # Public visibility check — kept strictly aligned with get_public_publications_queryset()
    if pub.authors.filter(
        faculty_id__isnull=False,
        approval_status=ApprovalStatus.APPROVED,
        is_removed=False,
        faculty__is_active=True,
        faculty__user__is_active=True,
        faculty__department__is_active=True,
    ).exists():
        return True

    if role == UserRole.DEPT_ADMIN:
        dept_id = getattr(user, "department_id", None)
        if dept_id is None:
            return False
        return pub.authors.filter(
            faculty__department_id=dept_id,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
            faculty__is_active=True,
            faculty__user__is_active=True,
            faculty__department__is_active=True,
        ).exists()

    if role == UserRole.FACULTY:
        faculty_profile = getattr(user, "faculty_profile", None)
        if faculty_profile is None:
            return False
        return pub.authors.filter(
            faculty=faculty_profile,
            is_removed=False,
            approval_status__in=(ApprovalStatus.APPROVED, ApprovalStatus.PENDING),
        ).exists()

    return False


def project_duplicate_evidence_for_user(
    decision_obj: PublicationDuplicateDecision,
    user=None,
) -> dict:
    """Project duplicate evidence snapshot at read time based on independent A/B authorization.

    - Both authorized: return sanitized bibliographic data + complete comparison evidence.
    - Only one authorized: return authorized side only; redact other side + all cross-side evidence.
    - Neither authorized: redact both sides + all cross-side evidence.
    """
    can_view_a = can_view_publication_for_comparison(user, decision_obj.publication_a)
    can_view_b = can_view_publication_for_comparison(user, decision_obj.publication_b)

    if can_view_a and can_view_b:
        return _sanitize_evidence_snapshot(decision_obj.evidence_snapshot)

    raw_snapshot = decision_obj.evidence_snapshot if isinstance(decision_obj.evidence_snapshot, dict) else {}
    pub_a_out = (
        _sanitize_pub_snapshot(raw_snapshot.get("publication_a"))
        if can_view_a
        else _build_redacted_pub_stub(decision_obj.publication_a_uuid)
    )
    pub_b_out = (
        _sanitize_pub_snapshot(raw_snapshot.get("publication_b"))
        if can_view_b
        else _build_redacted_pub_stub(decision_obj.publication_b_uuid)
    )
    return {
        "pair_tier": None,
        "safe_to_reuse": None,
        "requires_review": None,
        "summary": _REDACTED_COMPARISON_DETAIL,
        "comparison_redacted": True,
        "evidence": {},
        "comparison": _build_redacted_comparison(),
        "publication_a": pub_a_out,
        "publication_b": pub_b_out,
    }


def _sanitize_decision_history(raw_history: list | None) -> list[dict]:
    """Expose append-only transition entries without actor_id or unexpected internal keys."""
    if not isinstance(raw_history, list):
        return []
    sanitized: list[dict] = []
    for entry in raw_history:
        if not isinstance(entry, dict):
            continue
        item = {
            "seq": entry.get("seq"),
            "action": entry.get("action"),
            "from_decision": entry.get("from_decision"),
            "to_decision": entry.get("to_decision"),
            "from_status": entry.get("from_status"),
            "to_status": entry.get("to_status"),
            "actor_role": entry.get("actor_role"),
            "notes": entry.get("notes", ""),
            "canonical_publication_uuid": entry.get("canonical_publication_uuid"),
            "timestamp": entry.get("timestamp"),
        }
        if "superseded_by_canonical_uuid" in entry:
            item["superseded_by_canonical_uuid"] = entry["superseded_by_canonical_uuid"]
        for safe_prov_key in ("source", "scan_run_id", "scan_started_at", "initiated_by_role"):
            if safe_prov_key in entry:
                item[safe_prov_key] = entry[safe_prov_key]
        sanitized.append(item)
    return sanitized


class AdminDuplicateDecisionListSerializer(serializers.ModelSerializer):
    """Read-only admin queue summary for a duplicate decision (excludes department_ids)."""

    publication_a_exists = serializers.SerializerMethodField()
    publication_b_exists = serializers.SerializerMethodField()
    evidence_snapshot = serializers.SerializerMethodField()

    class Meta:
        model = PublicationDuplicateDecision
        fields = (
            "id",
            "publication_a_uuid",
            "publication_b_uuid",
            "canonical_publication_uuid",
            "publication_a_exists",
            "publication_b_exists",
            "decision",
            "workflow_status",
            "notes",
            "decided_at",
            "reopened_at",
            "created_at",
            "updated_at",
            "evidence_snapshot",
        )
        read_only_fields = fields

    def get_publication_a_exists(self, obj: PublicationDuplicateDecision) -> bool:
        return obj.publication_a_id is not None

    def get_publication_b_exists(self, obj: PublicationDuplicateDecision) -> bool:
        return obj.publication_b_id is not None

    def get_evidence_snapshot(self, obj: PublicationDuplicateDecision) -> dict:
        request = self.context.get("request")
        user = getattr(request, "user", None) if request is not None else None
        return project_duplicate_evidence_for_user(obj, user=user)


class AdminDuplicateDecisionDetailSerializer(AdminDuplicateDecisionListSerializer):
    """Read-only admin detail view including sanitized append-only decision history."""

    decision_history = serializers.SerializerMethodField()

    class Meta(AdminDuplicateDecisionListSerializer.Meta):
        fields = AdminDuplicateDecisionListSerializer.Meta.fields + ("decision_history",)
        read_only_fields = fields

    def get_decision_history(self, obj: PublicationDuplicateDecision) -> list[dict]:
        return _sanitize_decision_history(obj.decision_history)


class FacultyDuplicateDecisionSerializer(serializers.ModelSerializer):
    """Read-only faculty-safe view of a duplicate decision (no notes, department_ids, actor_id, or history)."""

    publication_a_exists = serializers.SerializerMethodField()
    publication_b_exists = serializers.SerializerMethodField()
    evidence_snapshot = serializers.SerializerMethodField()

    class Meta:
        model = PublicationDuplicateDecision
        fields = (
            "id",
            "publication_a_uuid",
            "publication_b_uuid",
            "canonical_publication_uuid",
            "publication_a_exists",
            "publication_b_exists",
            "decision",
            "workflow_status",
            "created_at",
            "updated_at",
            "evidence_snapshot",
        )
        read_only_fields = fields

    def get_publication_a_exists(self, obj: PublicationDuplicateDecision) -> bool:
        return obj.publication_a_id is not None

    def get_publication_b_exists(self, obj: PublicationDuplicateDecision) -> bool:
        return obj.publication_b_id is not None

    def get_evidence_snapshot(self, obj: PublicationDuplicateDecision) -> dict:
        request = self.context.get("request")
        user = getattr(request, "user", None) if request is not None else None
        return project_duplicate_evidence_for_user(obj, user=user)


class DuplicateReportInputSerializer(serializers.Serializer):
    """Strict allowlist for reporting a candidate duplicate publication pair."""

    publication_a_id = serializers.UUIDField(required=True)
    publication_b_id = serializers.UUIDField(required=True)
    notes = serializers.CharField(
        required=False,
        allow_blank=True,
        max_length=2000,
        default="",
    )

    def validate(self, attrs):
        if attrs["publication_a_id"] == attrs["publication_b_id"]:
            raise serializers.ValidationError(
                {"publication_b_id": "A publication cannot be paired with itself."}
            )
        attrs["notes"] = (attrs.get("notes") or "").strip()
        return attrs


class DuplicateTransitionInputSerializer(serializers.Serializer):
    """Strict allowlist for confirm-distinct, defer, and reopen state transitions."""

    expected_decision = serializers.ChoiceField(
        choices=DuplicateDecision.choices,
        required=True,
    )
    notes = serializers.CharField(
        required=False,
        allow_blank=True,
        max_length=2000,
        default="",
    )

    def validate_notes(self, value: str) -> str:
        return (value or "").strip()


class DuplicateConfirmMergeInputSerializer(serializers.Serializer):
    """Strict allowlist for SUPER_ADMIN confirm-duplicate and atomic merge."""

    canonical_publication_id = serializers.UUIDField(required=True)
    notes = serializers.CharField(
        required=False,
        allow_blank=True,
        max_length=2000,
        default="",
    )

    def validate_notes(self, value: str) -> str:
        return (value or "").strip()


class DuplicateScanInputSerializer(serializers.Serializer):
    """Strict allowlist for SUPER_ADMIN repository-wide duplicate scan requests."""

    after_id = serializers.UUIDField(required=False, allow_null=True, default=None)
    limit = serializers.IntegerField(required=False, min_value=1, max_value=200, default=50)
    updated_after = serializers.DateTimeField(required=False, allow_null=True, default=None)
    scan_started_at = serializers.DateTimeField(required=False, allow_null=True, default=None)
    scan_run_id = serializers.UUIDField(required=False, allow_null=True, default=None)
    continuation_token = serializers.CharField(
        required=False, allow_null=True, allow_blank=False, max_length=2048, default=None
    )
    dry_run = serializers.BooleanField(required=False, default=False)

    def to_internal_value(self, data):
        if isinstance(data, dict):
            unknown_keys = sorted(set(data.keys()) - set(self.fields.keys()))
            if unknown_keys:
                raise serializers.ValidationError(
                    {key: "Unknown field is not allowed." for key in unknown_keys}
                )
            if "limit" in data:
                raw_limit = data["limit"]
                if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                    raise serializers.ValidationError(
                        {"limit": "limit must be an actual integer between 1 and 200."}
                    )
        return super().to_internal_value(data)

    def validate_limit(self, value):
        raw = self.initial_data.get("limit") if isinstance(self.initial_data, dict) else None
        if raw is not None and (isinstance(raw, bool) or not isinstance(raw, int)):
            raise serializers.ValidationError("limit must be an actual integer between 1 and 200.")
        return value

    def validate_dry_run(self, value):
        raw = self.initial_data.get("dry_run") if isinstance(self.initial_data, dict) else None
        if raw is not None and not isinstance(raw, bool):
            raise serializers.ValidationError("dry_run must be a boolean.")
        return value

    def validate(self, attrs):
        after_id = attrs.get("after_id")
        raw_data = self.initial_data if isinstance(self.initial_data, dict) else {}

        if after_id is not None:
            missing: dict[str, str] = {}
            if attrs.get("scan_run_id") is None:
                missing["scan_run_id"] = (
                    "scan_run_id is required when continuing a scan with after_id."
                )
            if attrs.get("scan_started_at") is None:
                missing["scan_started_at"] = (
                    "scan_started_at is required when continuing a scan with after_id."
                )
            if not attrs.get("continuation_token"):
                missing["continuation_token"] = (
                    "continuation_token is required when continuing a scan with after_id."
                )
            if "dry_run" not in raw_data or not isinstance(raw_data.get("dry_run"), bool):
                missing["dry_run"] = (
                    "dry_run boolean is required when continuing a scan with after_id."
                )
            if missing:
                raise serializers.ValidationError(missing)
        else:
            unexpected: dict[str, str] = {}
            if attrs.get("scan_run_id") is not None:
                unexpected["scan_run_id"] = (
                    "scan_run_id is only allowed when continuing a scan with after_id."
                )
            if attrs.get("scan_started_at") is not None:
                unexpected["scan_started_at"] = (
                    "scan_started_at is only allowed when continuing a scan with after_id."
                )
            if attrs.get("continuation_token") is not None:
                unexpected["continuation_token"] = (
                    "continuation_token is only allowed when continuing a scan with after_id."
                )
            if unexpected:
                raise serializers.ValidationError(unexpected)

        return attrs


class DuplicateScanPreviewItemSerializer(serializers.Serializer):
    """Privacy-safe dry-run preview item (no titles, authors, or internal IDs)."""

    publication_a_uuid = serializers.UUIDField(read_only=True)
    publication_b_uuid = serializers.UUIDField(read_only=True)
    classification = serializers.CharField(read_only=True)
    existing_decision = serializers.CharField(read_only=True, allow_null=True)
    existing_workflow_status = serializers.CharField(read_only=True, allow_null=True)
    planned_action = serializers.CharField(read_only=True)


class DuplicateScanErrorItemSerializer(serializers.Serializer):
    """Sanitized per-pair scan error entry (no raw exception or DB messages)."""

    publication_a_uuid = serializers.UUIDField(read_only=True)
    publication_b_uuid = serializers.UUIDField(read_only=True)
    code = serializers.CharField(read_only=True)
    error = serializers.CharField(read_only=True)


class DuplicateScanResultSerializer(serializers.Serializer):
    """Strict allowlist response serializer for repository-wide duplicate scan batches."""

    scan_run_id = serializers.UUIDField(read_only=True)
    scan_started_at = serializers.CharField(read_only=True)
    continuation_token = serializers.CharField(read_only=True)
    dry_run = serializers.BooleanField(read_only=True)
    limit = serializers.IntegerField(read_only=True)
    after_id = serializers.UUIDField(read_only=True, allow_null=True)
    updated_after = serializers.CharField(read_only=True, allow_null=True)
    scanned_count = serializers.IntegerField(read_only=True)
    pairs_evaluated = serializers.IntegerField(read_only=True)
    created_count = serializers.IntegerField(read_only=True)
    refreshed_count = serializers.IntegerField(read_only=True)
    would_create_count = serializers.IntegerField(read_only=True)
    would_refresh_count = serializers.IntegerField(read_only=True)
    preserved_count = serializers.IntegerField(read_only=True)
    skipped_count = serializers.IntegerField(read_only=True)
    error_count = serializers.IntegerField(read_only=True)
    errors_truncated = serializers.BooleanField(read_only=True)
    last_processed_id = serializers.UUIDField(read_only=True, allow_null=True)
    next_cursor = serializers.UUIDField(read_only=True, allow_null=True)
    has_more = serializers.BooleanField(read_only=True)
    preview = DuplicateScanPreviewItemSerializer(many=True, read_only=True)
    preview_truncated = serializers.BooleanField(read_only=True)
    errors = DuplicateScanErrorItemSerializer(many=True, read_only=True)
