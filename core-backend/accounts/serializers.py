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


class PasswordResetRequestSerializer(serializers.Serializer):
    """Validate email input for password-reset requests without revealing account existence."""

    email = serializers.EmailField(max_length=254)

    def validate_email(self, value: str) -> str:
        return value.strip().lower()


def resolve_user_from_reset_token(uid: str, token: str) -> User | None:
    """Resolve an active user if uid and token pass Django's default_token_generator check."""
    from django.contrib.auth.tokens import default_token_generator
    from django.utils.encoding import force_str
    from django.utils.http import urlsafe_base64_decode

    if not uid or not token:
        return None
    try:
        user_id = force_str(urlsafe_base64_decode(uid))
        user = User.objects.get(pk=user_id, is_active=True)
    except (TypeError, ValueError, OverflowError, User.DoesNotExist):
        return None
    if not default_token_generator.check_token(user, token):
        return None
    return user


class PasswordResetValidateSerializer(serializers.Serializer):
    """Validate a password-reset uid/token pair."""

    uid = serializers.CharField(max_length=128)
    token = serializers.CharField(max_length=256)

    def validate(self, attrs):
        user = resolve_user_from_reset_token(attrs.get("uid", ""), attrs.get("token", ""))
        if user is None:
            raise serializers.ValidationError(
                {"detail": "This password-reset link is invalid or has expired."}
            )
        attrs["user"] = user
        return attrs


class PasswordResetConfirmSerializer(serializers.Serializer):
    """Validate token, password match, and Django password rules for completing a reset."""

    uid = serializers.CharField(max_length=128)
    token = serializers.CharField(max_length=256)
    new_password = serializers.CharField(write_only=True, trim_whitespace=False)
    confirm_password = serializers.CharField(write_only=True, trim_whitespace=False)

    def validate(self, attrs):
        from django.contrib.auth.password_validation import validate_password
        from django.core.exceptions import ValidationError as DjangoValidationError

        if attrs.get("new_password") != attrs.get("confirm_password"):
            raise serializers.ValidationError(
                {"confirm_password": ["Passwords do not match."]}
            )

        user = resolve_user_from_reset_token(attrs.get("uid", ""), attrs.get("token", ""))
        if user is None:
            raise serializers.ValidationError(
                {"detail": "This password-reset link is invalid or has expired."}
            )

        try:
            validate_password(attrs["new_password"], user=user)
        except DjangoValidationError as exc:
            raise serializers.ValidationError({"new_password": list(exc.messages)}) from exc

        attrs["user"] = user
        return attrs
