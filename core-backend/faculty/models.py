"""FacultyProfile model (table: faculty_profiles)."""

import uuid

from django.conf import settings
from django.db import models


class FacultyProfile(models.Model):
    """DDU faculty directory and profile record."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="faculty_profile",
    )
    department = models.ForeignKey(
        "departments.Department",
        on_delete=models.PROTECT,
        related_name="faculty_members",
    )
    full_name = models.CharField(max_length=200)
    designation = models.CharField(max_length=120)
    qualifications = models.CharField(max_length=250, null=True, blank=True)
    research_interests = models.TextField(null=True, blank=True)
    institutional_email = models.EmailField(max_length=254, null=True, blank=True)
    official_profile_url = models.URLField(max_length=500, null=True, blank=True)
    scholar_profile_url = models.URLField(max_length=500, null=True, blank=True)
    scholar_id = models.CharField(max_length=100, null=True, blank=True)
    orcid = models.CharField(max_length=100, null=True, blank=True)
    openalex_id = models.CharField(max_length=100, null=True, blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "faculty_profiles"
        ordering = ["full_name"]
        indexes = [
            models.Index(fields=["department", "is_active"], name="faculty_dept_active_idx"),
        ]

    def clean(self):
        if self.full_name:
            self.full_name = " ".join(self.full_name.split())
        if self.designation:
            self.designation = " ".join(self.designation.split())
        if self.institutional_email is not None:
            self.institutional_email = self.institutional_email.strip().lower() or None
        for field_name in (
            "scholar_id",
            "orcid",
            "openalex_id",
            "qualifications",
            "research_interests",
            "official_profile_url",
            "scholar_profile_url",
        ):
            value = getattr(self, field_name)
            if value is not None:
                setattr(self, field_name, value.strip() or None)

    def save(self, *args, **kwargs):
        self.clean()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.full_name} ({self.department.code})"
