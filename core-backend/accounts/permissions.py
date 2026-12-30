"""Server-side DRF RBAC and object-level ownership permission classes."""

from django.core.exceptions import ObjectDoesNotExist
from rest_framework.permissions import BasePermission

from .models import UserRole


def object_in_department(obj, department_id) -> bool:
    """Verify whether `obj` belongs to `department_id` using authoritative server relations."""
    if obj is None or department_id is None:
        return False
    if getattr(obj, "department_id", None) is not None:
        return obj.department_id == department_id
    if getattr(obj, "faculty", None) is not None:
        return obj.faculty.department_id == department_id
    try:
        profile = obj.faculty_profile
    except (AttributeError, ObjectDoesNotExist):
        profile = None
    if profile is not None:
        return profile.department_id == department_id
    if hasattr(obj, "authors"):
        return obj.authors.filter(faculty__department_id=department_id).exists()
    if hasattr(obj, "code") and hasattr(obj, "id"):
        return obj.id == department_id
    return False


class IsFaculty(BasePermission):
    """Allow access only to active authenticated FACULTY users."""

    def has_permission(self, request, view):
        user = request.user
        return bool(user and user.is_authenticated and user.is_active and user.role == UserRole.FACULTY)


class IsDeptAdmin(BasePermission):
    """Allow access to DEPT_ADMIN users, scoped strictly to their assigned department."""

    def has_permission(self, request, view):
        user = request.user
        return bool(
            user
            and user.is_authenticated
            and user.is_active
            and user.role == UserRole.DEPT_ADMIN
            and user.department_id is not None
        )

    def has_object_permission(self, request, view, obj):
        if not self.has_permission(request, view):
            return False
        return object_in_department(obj, request.user.department_id)


class IsSuperAdmin(BasePermission):
    """Allow access only to active SUPER_ADMIN users."""

    def has_permission(self, request, view):
        user = request.user
        return bool(user and user.is_authenticated and user.is_active and user.role == UserRole.SUPER_ADMIN)

    def has_object_permission(self, request, view, obj):
        return self.has_permission(request, view)


class IsDeptAdminOrSuperAdmin(BasePermission):
    """Allow SUPER_ADMIN globally or DEPT_ADMIN within their own department."""

    def has_permission(self, request, view):
        user = request.user
        if not (user and user.is_authenticated and user.is_active):
            return False
        if user.role == UserRole.SUPER_ADMIN:
            return True
        return user.role == UserRole.DEPT_ADMIN and user.department_id is not None

    def has_object_permission(self, request, view, obj):
        user = request.user
        if not self.has_permission(request, view):
            return False
        if user.role == UserRole.SUPER_ADMIN:
            return True
        return object_in_department(obj, user.department_id)


class IsFacultyOwner(BasePermission):
    """Enforce object-level ownership for FACULTY on their own profile or PublicationAuthor."""

    def has_permission(self, request, view):
        user = request.user
        return bool(user and user.is_authenticated and user.is_active and user.role == UserRole.FACULTY)

    def has_object_permission(self, request, view, obj):
        if not self.has_permission(request, view):
            return False
        if hasattr(obj, "user_id"):
            return obj.user_id == request.user.id
        if hasattr(obj, "faculty") and obj.faculty is not None:
            return obj.faculty.user_id == request.user.id
        return False


class IsAssociatedFaculty(BasePermission):
    """Allow FACULTY to edit shared metadata on any publication they are associated with.

    Any existing PublicationAuthor row for the authenticated faculty profile grants
    access regardless of approval_status (PENDING, APPROVED, REJECTED) or is_removed.
    """

    def has_permission(self, request, view):
        user = request.user
        if not (user and user.is_authenticated and user.is_active and user.role == UserRole.FACULTY):
            return False
        profile = getattr(user, "faculty_profile", None)
        return bool(profile is not None and profile.is_active)

    def has_object_permission(self, request, view, obj):
        if not self.has_permission(request, view):
            return False
        return obj.authors.filter(faculty=request.user.faculty_profile).exists()
