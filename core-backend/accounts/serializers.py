"""JWT and user profile serializers for ResearchLens authentication."""

from rest_framework import serializers
from rest_framework_simplejwt.serializers import TokenObtainPairSerializer

from .models import User


class UserMeSerializer(serializers.ModelSerializer):
    """Read-only representation of the authenticated user and derived department/profile."""

    department_id = serializers.SerializerMethodField()
    faculty_profile_id = serializers.SerializerMethodField()

    class Meta:
        model = User
        fields = ("id", "email", "role", "department_id", "faculty_profile_id", "is_active", "created_at")
        read_only_fields = fields

    def get_department_id(self, obj: User):
        if obj.department_id:
            return str(obj.department_id)
        profile = getattr(obj, "faculty_profile", None)
        if profile is not None:
            return str(profile.department_id)
        return None

    def get_faculty_profile_id(self, obj: User):
        profile = getattr(obj, "faculty_profile", None)
        return str(profile.id) if profile is not None else None


class ResearchLensTokenObtainPairSerializer(TokenObtainPairSerializer):
    """Authenticate via case-insensitive email and embed role/department claims."""

    @classmethod
    def get_token(cls, user: User):
        token = super().get_token(user)
        token["role"] = user.role
        dept_id = user.department_id
        if dept_id is None and hasattr(user, "faculty_profile"):
            dept_id = user.faculty_profile.department_id
        token["department_id"] = str(dept_id) if dept_id else None
        return token

    def validate(self, attrs):
        if "email" in attrs and isinstance(attrs["email"], str):
            attrs["email"] = attrs["email"].strip().lower()
        data = super().validate(attrs)
        data["user"] = UserMeSerializer(self.user).data
        return data
