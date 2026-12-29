"""Root URL configuration for ResearchLens backend (/api/v1/*)."""

from django.contrib import admin
from django.db import connections
from django.urls import include, path
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

from publications.assistant_views import AssistantAskView, AssistantPlanView


@api_view(["GET"])
@permission_classes([AllowAny])
def health_check(request):
    """Verify backend API responsiveness and PostgreSQL connectivity."""
    db_ok = True
    try:
        connections["default"].ensure_connection()
    except Exception:
        db_ok = False

    return Response(
        {
            "service": "backend",
            "status": "ok" if db_ok else "degraded",
            "database": "connected" if db_ok else "unreachable",
        }
    )


urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/v1/health/", health_check, name="api-health"),
    path("api/v1/auth/", include("accounts.urls")),
    path("api/v1/departments/", include("departments.urls")),
    path("api/v1/admin/faculty/", include("faculty.admin_urls")),
    path("api/v1/faculty/", include("faculty.urls")),
    path("api/v1/publications/", include("publications.urls")),
    path("api/v1/discovery/", include("publications.discovery_urls")),
    path("api/v1/assistant/plan/", AssistantPlanView.as_view(), name="assistant-plan"),
    path("api/v1/assistant/ask/", AssistantAskView.as_view(), name="assistant-ask"),
    path("api/v1/assistant/v2/", include("assistant.urls")),
]
