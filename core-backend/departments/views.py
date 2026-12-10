"""Department management API views (/api/v1/departments/)."""

from rest_framework import viewsets
from rest_framework.decorators import action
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
        if self.action == "list" and user.is_authenticated and user.role == UserRole.DEPT_ADMIN:
            return qs.filter(id=user.department_id)
        return qs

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
