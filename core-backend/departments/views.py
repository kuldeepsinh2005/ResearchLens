"""Department management API views (/api/v1/departments/)."""

from django.db import IntegrityError, transaction
from rest_framework import viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response

from accounts.models import UserRole
from accounts.permissions import IsDeptAdminOrSuperAdmin, IsSuperAdmin

from .models import Department
from .serializers import DepartmentSerializer


class DepartmentViewSet(viewsets.ModelViewSet):
    """Manage departments (SUPER_ADMIN full access; DEPT_ADMIN read-only for own dept)."""

    serializer_class = DepartmentSerializer
    http_method_names = ["get", "post", "patch", "head", "options"]

    def get_permissions(self):
        if self.action in {"list", "retrieve"}:
            return [IsDeptAdminOrSuperAdmin()]
        return [IsSuperAdmin()]

    def get_queryset(self):
        qs = Department.objects.all().order_by("code")
        user = self.request.user
        if user.is_authenticated and user.role == UserRole.DEPT_ADMIN:
            return qs.filter(id=user.department_id)
        return qs

    def _handle_integrity_error(self, exc: IntegrityError) -> None:
        constraint_name = (
            getattr(getattr(getattr(exc, "__cause__", None), "diag", None), "constraint_name", "") or ""
        )
        msg = str(exc).lower()
        if constraint_name == "departments_code_key" or "departments_code_key" in msg:
            raise ValidationError({"code": ["A department with this code already exists."]}) from exc

    def perform_create(self, serializer):
        try:
            with transaction.atomic():
                serializer.save()
        except IntegrityError as exc:
            self._handle_integrity_error(exc)
            raise

    def perform_update(self, serializer):
        try:
            with transaction.atomic():
                serializer.save()
        except IntegrityError as exc:
            self._handle_integrity_error(exc)
            raise

    @action(detail=True, methods=["post"])
    def deactivate(self, request, pk=None):
        department = self.get_object()
        department.is_active = False
        department.save(update_fields=["is_active", "updated_at"])
        return Response(self.get_serializer(department).data)

    @action(detail=True, methods=["post"])
    def activate(self, request, pk=None):
        department = self.get_object()
        department.is_active = True
        department.save(update_fields=["is_active", "updated_at"])
        return Response(self.get_serializer(department).data)
