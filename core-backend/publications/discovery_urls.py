"""URL routing for /api/v1/discovery/*."""

from django.urls import path

from .views import DiscoveryImportView, DiscoveryPreviewView

app_name = "discovery"

urlpatterns = [
    path("preview/", DiscoveryPreviewView.as_view(), name="discovery-preview"),
    path("import/", DiscoveryImportView.as_view(), name="discovery-import"),
]
