from django.contrib import admin

from .models import FacultyProfile


@admin.register(FacultyProfile)
class FacultyProfileAdmin(admin.ModelAdmin):
    list_display = (
        "full_name",
        "department",
        "designation",
        "institutional_email",
        "scholar_id",
        "is_active",
    )
    list_filter = ("department", "is_active")
    search_fields = ("full_name", "institutional_email", "scholar_id", "orcid")
