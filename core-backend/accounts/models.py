"""Custom User model (table: users) with UUID PK, email login, and RBAC roles."""

import uuid

from django.contrib.auth.base_user import AbstractBaseUser, BaseUserManager
from django.contrib.auth.models import PermissionsMixin
from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import Q
from django.db.models.functions import Lower


class UserRole(models.TextChoices):
    # PUBLIC is unauthenticated read-only access and is NEVER stored as a DB role.
    FACULTY = "FACULTY", "Faculty"
    DEPT_ADMIN = "DEPT_ADMIN", "Department Admin"
    SUPER_ADMIN = "SUPER_ADMIN", "Super Admin"


class UserManager(BaseUserManager):
    """Manager for ResearchLens custom User using email as the unique identifier."""

    use_in_migrations = True

    def _create_user(self, email: str, password: str | None = None, **extra_fields):
        if not email:
            raise ValueError("Users must have an email address.")
        normalized_email = self.normalize_email(email).strip().lower()
        role = extra_fields.setdefault("role", UserRole.FACULTY)
        if role not in UserRole.values:
            raise ValueError(f"Invalid database user role: {role!r}")

        user = self.model(email=normalized_email, **extra_fields)
        if password:
            user.set_password(password)
        else:
            user.set_unusable_password()
        user.full_clean()
        user.save(using=self._db)
        return user

    def create_user(self, email: str, password: str | None = None, **extra_fields):
        extra_fields.setdefault("is_staff", False)
        extra_fields.setdefault("is_superuser", False)
        extra_fields.setdefault("role", UserRole.FACULTY)
        return self._create_user(email, password, **extra_fields)

    def create_superuser(self, email: str, password: str | None = None, **extra_fields):
        extra_fields["is_staff"] = True
        extra_fields["is_superuser"] = True
        extra_fields["is_active"] = True
        extra_fields["role"] = UserRole.SUPER_ADMIN
        return self._create_user(email, password, **extra_fields)


class User(AbstractBaseUser, PermissionsMixin):
    """Authenticated user account."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    department = models.ForeignKey(
        "departments.Department",
        on_delete=models.PROTECT,
        null=True,
        blank=True,
        related_name="users",
    )
    email = models.EmailField(max_length=254, unique=True)
    role = models.CharField(
        max_length=20,
        choices=UserRole.choices,
        default=UserRole.FACULTY,
        db_index=True,
    )
    is_active = models.BooleanField(default=True)
    is_staff = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = UserManager()

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS = []

    class Meta:
        db_table = "users"
        ordering = ["email"]
        constraints = [
            models.UniqueConstraint(
                Lower("email"),
                name="uq_user_email_lower",
            ),
            models.CheckConstraint(
                condition=Q(role__in=UserRole.values),
                name="chk_user_valid_role",
            ),
            models.CheckConstraint(
                condition=(
                    Q(role=UserRole.FACULTY, department__isnull=True)
                    | Q(role=UserRole.DEPT_ADMIN, department__isnull=False)
                    | Q(role=UserRole.SUPER_ADMIN)
                ),
                name="chk_user_role_department",
            ),
        ]

    def clean(self):
        if self.email:
            self.email = self.email.strip().lower()
        if self.role not in UserRole.values:
            raise ValidationError({"role": "Role must be FACULTY, DEPT_ADMIN, or SUPER_ADMIN."})
        if self.role == UserRole.FACULTY and self.department_id is not None:
            raise ValidationError(
                {"department": "FACULTY users must have department=NULL; department lives on FacultyProfile."}
            )
        if self.role == UserRole.DEPT_ADMIN and self.department_id is None:
            raise ValidationError({"department": "DEPT_ADMIN users must belong to a department."})

    def __str__(self) -> str:
        return f"{self.email} ({self.role})"
