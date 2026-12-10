"""URL routing for /api/v1/faculty/* (self-service & public directory)."""

from django.urls import path

from .views import (
    FacultyOwnPublicationsListView,
    FacultySelfServiceView,
    PublicFacultyDetailView,
    PublicFacultyListView,
    PublicFacultyPublicationsView,
)

app_name = "faculty"

urlpatterns = [
    path("me/", FacultySelfServiceView.as_view(), name="faculty-me"),
    path("me/publications/", FacultyOwnPublicationsListView.as_view(), name="faculty-me-publications"),
    path("", PublicFacultyListView.as_view(), name="public-faculty-list"),
    path("<uuid:pk>/", PublicFacultyDetailView.as_view(), name="public-faculty-detail"),
    path("<uuid:pk>/publications/", PublicFacultyPublicationsView.as_view(), name="public-faculty-publications"),
]
