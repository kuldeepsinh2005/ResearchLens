"""Authenticated read-only Publication Analytics v1 API views."""

from django.http import HttpResponse
from rest_framework import generics, serializers
from rest_framework.pagination import PageNumberPagination
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from .analytics import (
    UNSPECIFIED_VENUE_LABEL,
    export_analytics_csv,
    get_analytics_drilldown_queryset,
    get_analytics_summary,
)
from .models import Publication, VenueType


class _ActiveAuthenticated(IsAuthenticated):
    """Allow any active authenticated role (FACULTY, DEPT_ADMIN, SUPER_ADMIN)."""

    def has_permission(self, request, view):
        return bool(super().has_permission(request, view) and request.user.is_active)


class _AnalyticsDrilldownPagination(PageNumberPagination):
    page_size = 20
    page_size_query_param = "page_size"
    max_page_size = 100


class AnalyticsDrilldownPublicationSerializer(serializers.ModelSerializer):
    """Minimal public fields for the analytics publication drill-down table."""

    venue_type_label = serializers.SerializerMethodField()
    authors = serializers.SerializerMethodField()

    class Meta:
        model = Publication
        fields = (
            "id",
            "title",
            "publication_year",
            "venue_name",
            "venue_type",
            "venue_type_label",
            "doi",
            "authors",
        )
        read_only_fields = fields

    def get_venue_type_label(self, obj: Publication) -> str:
        if not obj.venue_type:
            return UNSPECIFIED_VENUE_LABEL
        return dict(VenueType.choices).get(obj.venue_type, UNSPECIFIED_VENUE_LABEL)

    def get_authors(self, obj: Publication) -> list[str]:
        return [author.author_name for author in obj.authors.all() if author.author_name]


class PublicationAnalyticsSummaryView(APIView):
    """GET /api/v1/publications/analytics/ — cross-department KPIs, charts, tables, completeness."""

    permission_classes = [_ActiveAuthenticated]

    def get(self, request):
        return Response(get_analytics_summary(request.query_params))


class PublicationAnalyticsPublicationsView(generics.ListAPIView):
    """GET /api/v1/publications/analytics/publications/ — searchable, paginated drill-down list."""

    permission_classes = [_ActiveAuthenticated]
    serializer_class = AnalyticsDrilldownPublicationSerializer
    pagination_class = _AnalyticsDrilldownPagination

    def get_queryset(self):
        return get_analytics_drilldown_queryset(self.request.query_params)


class PublicationAnalyticsExportView(APIView):
    """GET /api/v1/publications/analytics/export/?table=year|department|faculty|publications."""

    permission_classes = [_ActiveAuthenticated]

    def get(self, request):
        filename, csv_bytes = export_analytics_csv(request.query_params)
        response = HttpResponse(csv_bytes, content_type="text/csv; charset=utf-8")
        response["Content-Disposition"] = f'attachment; filename="{filename}"'
        response["X-Content-Type-Options"] = "nosniff"
        return response
