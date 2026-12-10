"""Serializers for Department management (/api/v1/departments/)."""

from rest_framework import serializers

from .models import Department


class PublicDepartmentSerializer(serializers.ModelSerializer):
    """Public-safe department representation (id, code, name only)."""

    class Meta:
        model = Department
        fields = ("id", "code", "name")
        read_only_fields = fields


class DepartmentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Department
        fields = ("id", "code", "name", "is_active", "created_at", "updated_at")
        read_only_fields = ("id", "created_at", "updated_at")

    def validate_code(self, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise serializers.ValidationError("Department code cannot be blank.")
        qs = Department.objects.filter(code__iexact=cleaned)
        if self.instance is not None:
            qs = qs.exclude(pk=self.instance.pk)
        if qs.exists():
            raise serializers.ValidationError("A department with this code already exists.")
        return cleaned
