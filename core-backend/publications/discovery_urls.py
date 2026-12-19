"""URL routing for /api/v1/discovery/*."""

from django.urls import path

from .views import (
    DiscoveryCoverageView,
    DiscoveryImportView,
    DiscoveryPreviewView,
    FacultyWorksDiscoveryImportView,
    FacultyWorksDiscoveryPreviewView,
)

app_name = "discovery"

urlpatterns = [
    path("preview/", DiscoveryPreviewView.as_view(), name="discovery-preview"),
    path("coverage/", DiscoveryCoverageView.as_view(), name="discovery-coverage"),
    path("import/", DiscoveryImportView.as_view(), name="discovery-import"),
    path(
        "faculty-works/",
        FacultyWorksDiscoveryPreviewView.as_view(),
        name="discovery-faculty-works",
    ),
    path(
        "faculty-works/import/",
        FacultyWorksDiscoveryImportView.as_view(),
        name="discovery-faculty-works-import",
    ),
]
