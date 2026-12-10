"""Serializers for canonical publications, shared metadata updates, and faculty associations."""

from rest_framework import serializers

from .models import Publication, PublicationAuthor
from .services import normalize_doi


class PublicAuthorSerializer(serializers.ModelSerializer):
    """Public ordered author list without exposing association status or internal IDs."""

    class Meta:
        model = PublicationAuthor
        fields = ("author_name", "author_position")
        read_only_fields = fields


class PublicPublicationSerializer(serializers.ModelSerializer):
    """Public canonical publication metadata with ordered author names."""

    authors = PublicAuthorSerializer(many=True, read_only=True)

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
            "authors",
            "created_at",
            "updated_at",
        )
        read_only_fields = fields


class PublicationMetadataUpdateSerializer(serializers.ModelSerializer):
    """Strict allowlist for shared canonical metadata edits by associated faculty."""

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
            "publication",
        )
        read_only_fields = fields
