from django.contrib import admin

from .models import Publication, PublicationAuthor


class PublicationAuthorInline(admin.TabularInline):
    model = PublicationAuthor
    extra = 0
    fields = ("author_position", "author_name", "faculty", "approval_status", "is_removed")


@admin.register(Publication)
class PublicationAdmin(admin.ModelAdmin):
    list_display = (
        "title",
        "publication_year",
        "venue_name",
        "venue_type",
        "doi",
        "normalized_doi",
        "metadata_source",
        "last_updated_by",
    )
    list_filter = ("publication_year", "venue_type", "metadata_source")
    search_fields = ("title", "normalized_title", "doi", "normalized_doi", "venue_name")
    readonly_fields = ("normalized_doi", "normalized_title")
    inlines = [PublicationAuthorInline]


@admin.register(PublicationAuthor)
class PublicationAuthorAdmin(admin.ModelAdmin):
    list_display = (
        "publication",
        "author_name",
        "faculty",
        "author_position",
        "approval_status",
        "is_removed",
    )
    list_filter = ("approval_status", "is_removed")
    search_fields = ("author_name", "publication__title", "faculty__full_name")
