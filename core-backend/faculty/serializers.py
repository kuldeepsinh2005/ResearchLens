"""Serializers for faculty onboarding and administration (/api/v1/admin/faculty/)."""

from django.db import IntegrityError, transaction
from rest_framework import serializers
from rest_framework.exceptions import PermissionDenied, ValidationError

from accounts.models import User, UserRole
from departments.models import Department
from publications.serializers import PublicPublicationSerializer
from publications.services import get_visible_faculty_publications_queryset

from .identifiers import (
    normalize_openalex_id,
    normalize_orcid,
    normalize_scholar_id,
)
from .models import FacultyProfile


def _sync_scholar_url_and_id(attrs: dict) -> None:
    """Keep scholar_id consistent when scholar_profile_url is provided."""
    scholar_url = attrs.get("scholar_profile_url")
    if isinstance(scholar_url, str) and scholar_url.strip():
        extracted = normalize_scholar_id(scholar_url)
        provided_id = attrs.get("scholar_id")
        if provided_id and provided_id != extracted:
            raise serializers.ValidationError(
                {"scholar_id": "Scholar ID does not match the provided Scholar Profile URL."}
            )
        if not provided_id:
            attrs["scholar_id"] = extracted


class AdminFacultyReadSerializer(serializers.ModelSerializer):
    """Read-only faculty administration representation (never exposes password)."""

    user_id = serializers.UUIDField(source="user.id", read_only=True)
    email = serializers.EmailField(source="user.email", read_only=True)
    user_is_active = serializers.BooleanField(source="user.is_active", read_only=True)
    department_id = serializers.UUIDField(source="department.id", read_only=True)
    department_code = serializers.CharField(source="department.code", read_only=True)
    department_name = serializers.CharField(source="department.name", read_only=True)

    class Meta:
        model = FacultyProfile
        fields = (
            "id",
            "user_id",
            "email",
            "user_is_active",
            "department_id",
            "department_code",
            "department_name",
            "full_name",
            "designation",
            "qualifications",
            "research_interests",
            "institutional_email",
            "official_profile_url",
            "scholar_profile_url",
            "scholar_id",
            "orcid",
            "openalex_id",
            "is_active",
            "created_at",
            "updated_at",
        )
        read_only_fields = fields


class AdminFacultyOnboardSerializer(serializers.Serializer):
    """Atomic onboarding serializer creating User(FACULTY) and FacultyProfile."""

    email = serializers.EmailField(max_length=254)
    password = serializers.CharField(
        write_only=True,
        required=True,
        allow_blank=False,
        trim_whitespace=False,
        min_length=8,
    )
    department_id = serializers.UUIDField(required=False, allow_null=True)
    full_name = serializers.CharField(max_length=200)
    designation = serializers.CharField(max_length=120)
    qualifications = serializers.CharField(max_length=250, required=False, allow_null=True, allow_blank=True)
    research_interests = serializers.CharField(required=False, allow_null=True, allow_blank=True)
    institutional_email = serializers.EmailField(max_length=254, required=False, allow_null=True, allow_blank=True)
    official_profile_url = serializers.URLField(max_length=500, required=False, allow_null=True, allow_blank=True)
    scholar_profile_url = serializers.URLField(max_length=500, required=False, allow_null=True, allow_blank=True)
    scholar_id = serializers.CharField(max_length=100, required=False, allow_null=True, allow_blank=True)
    orcid = serializers.CharField(max_length=100, required=False, allow_null=True, allow_blank=True)
    openalex_id = serializers.CharField(max_length=100, required=False, allow_null=True, allow_blank=True)

    def validate_password(self, value: str) -> str:
        if not value or not value.strip() or len(value.strip()) < 8:
            raise serializers.ValidationError(
                "Password must contain at least 8 non-whitespace characters."
            )
        return value

    def validate_orcid(self, value):
        return normalize_orcid(value)

    def validate_openalex_id(self, value):
        return normalize_openalex_id(value)

    def validate_scholar_id(self, value):
        return normalize_scholar_id(value)

    def validate_email(self, value: str) -> str:
        cleaned = value.strip().lower()
        if User.objects.filter(email__iexact=cleaned).exists():
            raise serializers.ValidationError("A user with this email already exists.")
        return cleaned

    def validate(self, attrs):
        request = self.context["request"]
        user = request.user

        if user.role == UserRole.DEPT_ADMIN:
            # Never trust client-supplied department_id for DEPT_ADMIN; derive from request.user.
            department = user.department
            if department is None:
                raise serializers.ValidationError({"department_id": "Department admin has no assigned department."})
        else:
            dept_id = attrs.get("department_id")
            if not dept_id:
                raise serializers.ValidationError({"department_id": "department_id is required for SUPER_ADMIN."})
            try:
                department = Department.objects.get(pk=dept_id)
            except Department.DoesNotExist as exc:
                raise serializers.ValidationError({"department_id": "Department not found."}) from exc

        if not department.is_active:
            raise serializers.ValidationError({"department_id": "Target department is inactive."})

        _sync_scholar_url_and_id(attrs)
        attrs["resolved_department"] = department
        return attrs

    def create(self, validated_data):
        department = validated_data.pop("resolved_department")
        validated_data.pop("department_id", None)
        email = validated_data.pop("email")
        password = validated_data.pop("password")

        try:
            with transaction.atomic():
                user = User.objects.create_user(
                    email=email,
                    password=password,
                    role=UserRole.FACULTY,
                    department=None,
                    is_active=True,
                )
                profile = FacultyProfile.objects.create(
                    user=user,
                    department=department,
                    **{
                        k: (v if v != "" else None)
                        if k
                        in {
                            "qualifications",
                            "research_interests",
                            "institutional_email",
                            "official_profile_url",
                            "scholar_profile_url",
                            "scholar_id",
                            "orcid",
                        }
                        else v
                        for k, v in validated_data.items()
                    },
                )
        except IntegrityError as exc:
            constraint_name = (
                getattr(getattr(getattr(exc, "__cause__", None), "diag", None), "constraint_name", "") or ""
            )
            msg = str(exc).lower()
            if (
                constraint_name in {"uq_user_email_lower", "users_email_key"}
                or "uq_user_email_lower" in msg
                or "users_email_key" in msg
            ):
                raise ValidationError({"email": ["A user with this email already exists."]}) from exc
            raise
        return profile


class AdminFacultyUpdateSerializer(serializers.ModelSerializer):
    """Admin-controlled updates to FacultyProfile."""

    class Meta:
        model = FacultyProfile
        fields = (
            "full_name",
            "designation",
            "department",
            "institutional_email",
            "official_profile_url",
            "scholar_profile_url",
            "scholar_id",
            "orcid",
            "openalex_id",
        )

    def validate_full_name(self, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise serializers.ValidationError("Full name cannot be blank.")
        return cleaned

    def validate_orcid(self, value):
        return normalize_orcid(value)

    def validate_openalex_id(self, value):
        return normalize_openalex_id(value)

    def validate_scholar_id(self, value):
        return normalize_scholar_id(value)

    def validate_department(self, department: Department) -> Department:
        request = self.context["request"]
        if request.user.role == UserRole.DEPT_ADMIN and department.id != request.user.department_id:
            raise PermissionDenied("DEPT_ADMIN cannot assign faculty to another department.")
        if not department.is_active:
            raise serializers.ValidationError("Cannot assign faculty to an inactive department.")
        return department

    def validate(self, attrs):
        _sync_scholar_url_and_id(attrs)
        return attrs


class PublicDepartmentSerializer(serializers.ModelSerializer):
    """Minimal public department representation (id, code, name only)."""

    class Meta:
        model = Department
        fields = ("id", "code", "name")
        read_only_fields = fields


class PublicFacultySerializer(serializers.ModelSerializer):
    """Public active directory & profile serializer (excludes account/private fields)."""

    department = PublicDepartmentSerializer(read_only=True)

    class Meta:
        model = FacultyProfile
        fields = (
            "id",
            "full_name",
            "designation",
            "qualifications",
            "research_interests",
            "department",
            "official_profile_url",
            "scholar_profile_url",
            "scholar_id",
            "orcid",
            "openalex_id",
        )
        read_only_fields = fields


class PublicFacultyDetailSerializer(PublicFacultySerializer):
    """Public faculty detail including strictly APPROVED & non-removed publications."""

    publications = serializers.SerializerMethodField()

    class Meta(PublicFacultySerializer.Meta):
        fields = PublicFacultySerializer.Meta.fields + ("publications",)
        read_only_fields = fields

    def get_publications(self, obj: FacultyProfile):
        qs = get_visible_faculty_publications_queryset(obj)
        return PublicPublicationSerializer(qs, many=True).data


class FacultySelfServiceSerializer(serializers.ModelSerializer):
    """Authenticated faculty member's own profile view."""

    email = serializers.EmailField(source="user.email", read_only=True)
    department = PublicDepartmentSerializer(read_only=True)

    class Meta:
        model = FacultyProfile
        fields = (
            "id",
            "email",
            "department",
            "full_name",
            "designation",
            "qualifications",
            "research_interests",
            "institutional_email",
            "official_profile_url",
            "scholar_profile_url",
            "scholar_id",
            "orcid",
            "openalex_id",
            "is_active",
            "created_at",
            "updated_at",
        )
        read_only_fields = fields


class FacultySelfServiceUpdateSerializer(serializers.ModelSerializer):
    """Strict allowlist for faculty self-service PATCH (profile & researcher identifiers)."""

    ALLOWED_FIELDS = {
        "qualifications",
        "research_interests",
        "orcid",
        "scholar_id",
        "scholar_profile_url",
        "openalex_id",
    }

    class Meta:
        model = FacultyProfile
        fields = (
            "qualifications",
            "research_interests",
            "orcid",
            "scholar_id",
            "scholar_profile_url",
            "openalex_id",
        )

    def validate_orcid(self, value):
        return normalize_orcid(value)

    def validate_openalex_id(self, value):
        return normalize_openalex_id(value)

    def validate_scholar_id(self, value):
        return normalize_scholar_id(value)

    def validate(self, attrs):
        if isinstance(self.initial_data, dict):
            disallowed = sorted(set(self.initial_data.keys()) - self.ALLOWED_FIELDS)
            if disallowed:
                raise serializers.ValidationError(
                    {field: "This field cannot be modified via faculty self-service." for field in disallowed}
                )
        _sync_scholar_url_and_id(attrs)
        return attrs


class IdentifierVerifySerializer(serializers.Serializer):
    """Validate input for external researcher identifier lookup/verification."""

    provider = serializers.ChoiceField(choices=("OPENALEX", "ORCID"))
    identifier = serializers.CharField(required=True, allow_blank=False, max_length=255)


class IdentifierDiscoverSerializer(serializers.Serializer):
    """Validate optional provider list for read-only researcher identity discovery."""

    providers = serializers.ListField(
        child=serializers.ChoiceField(choices=("OPENALEX", "ORCID")),
        required=False,
        default=lambda: ["OPENALEX", "ORCID"],
    )

    def validate_providers(self, value):
        if not value:
            raise serializers.ValidationError("Select at least one discovery provider.")
        return list(dict.fromkeys(value))

