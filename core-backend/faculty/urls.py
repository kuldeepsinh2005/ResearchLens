"""URL routing for /api/v1/faculty/* (self-service & public directory)."""

from django.urls import path

from publications.retrieval_views import (
    FacultyFTSSearchView,
    FacultyHybridSearchView,
    FacultyVectorSearchView,
)

from .views import (
    FacultyIdentifierVerifyView,
    FacultyOwnPublicationDetailView,
    FacultyOwnPublicationsListView,
    FacultySelfServiceView,
    PublicFacultyDetailView,
    PublicFacultyListView,
    PublicFacultyPublicationsView,
)

app_name = "faculty"

urlpatterns = [
    path("me/", FacultySelfServiceView.as_view(), name="faculty-me"),
    path("me/identifiers/verify/", FacultyIdentifierVerifyView.as_view(), name="faculty-me-verify-identifier"),
    path("me/publications/", FacultyOwnPublicationsListView.as_view(), name="faculty-me-publications"),
    path(
        "me/publications/<uuid:publication_id>/",
        FacultyOwnPublicationDetailView.as_view(),
        name="faculty-me-publication-detail",
    ),
    path("", PublicFacultyListView.as_view(), name="public-faculty-list"),
    path("search/fts/", FacultyFTSSearchView.as_view(), name="faculty-search-fts"),
    path("search/vector/", FacultyVectorSearchView.as_view(), name="faculty-search-vector"),
    path("search/hybrid/", FacultyHybridSearchView.as_view(), name="faculty-search-hybrid"),
    path("<uuid:pk>/", PublicFacultyDetailView.as_view(), name="public-faculty-detail"),
    path("<uuid:pk>/publications/", PublicFacultyPublicationsView.as_view(), name="public-faculty-publications"),
]
