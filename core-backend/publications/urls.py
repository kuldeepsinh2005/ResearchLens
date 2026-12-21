"""URL routing for /api/v1/publications/*."""

from django.urls import path

from .views import (
    AdminPublicationAuthorAddView,
    AdminPublicationAuthorAssignView,
    AdminPublicationAuthorReassignView,
    AdminPublicationAuthorReleaseView,
    AdminPublicationAuthorReorderView,
    AdminPublicationAuthorStatusView,
    AdminPublicationAuthorSwapView,
    AdminPublicationAuthorUpdateView,
    AdminPublicationDetailView,
    AdminPublicationListView,
    EnrichmentSearchView,
    ExtractTopicsView,
    FacultyDismissedPublicationsListView,
    ManualDuplicatePreviewView,
    ManualPublicationSubmitView,
    PublicationAssociationApproveView,
    PublicationAssociationCorrectPositionView,
    PublicationAssociationReaddView,
    PublicationAssociationRejectView,
    PublicationAssociationRemoveView,
    PublicationAssociationRestoreView,
    PublicationAssociationUnclaimView,
    PublicationDetailUpdateView,
    PublicationListView,
    PublicationMergeView,
)

app_name = "publications"

urlpatterns = [
    path("", PublicationListView.as_view(), name="publication-list"),
    path("admin/", AdminPublicationListView.as_view(), name="publication-admin-list"),
    path("admin/<uuid:pk>/", AdminPublicationDetailView.as_view(), name="publication-admin-detail"),
    path("admin/<uuid:pk>/authors/add/", AdminPublicationAuthorAddView.as_view(), name="publication-admin-author-add"),
    path("admin/<uuid:pk>/authors/reorder/", AdminPublicationAuthorReorderView.as_view(), name="publication-admin-author-reorder"),
    path("admin/<uuid:pk>/authors/swap/", AdminPublicationAuthorSwapView.as_view(), name="publication-admin-author-swap"),
    path("admin/<uuid:pk>/authors/<uuid:author_id>/", AdminPublicationAuthorUpdateView.as_view(), name="publication-admin-author-detail"),
    path("admin/<uuid:pk>/authors/<uuid:author_id>/assign/", AdminPublicationAuthorAssignView.as_view(), name="publication-admin-author-assign"),
    path("admin/<uuid:pk>/authors/<uuid:author_id>/release/", AdminPublicationAuthorReleaseView.as_view(), name="publication-admin-author-release"),
    path("admin/<uuid:pk>/authors/<uuid:author_id>/reassign/", AdminPublicationAuthorReassignView.as_view(), name="publication-admin-author-reassign"),
    path("admin/<uuid:pk>/authors/<uuid:author_id>/status/", AdminPublicationAuthorStatusView.as_view(), name="publication-admin-author-status"),
    path("enrichment/search/", EnrichmentSearchView.as_view(), name="publication-enrichment-search"),
    path("duplicates/preview/", ManualDuplicatePreviewView.as_view(), name="publication-duplicate-preview"),
    path("extract-topics/", ExtractTopicsView.as_view(), name="publication-extract-topics"),
    path("my-dismissed/", FacultyDismissedPublicationsListView.as_view(), name="publication-my-dismissed"),
    path("manual-submit/", ManualPublicationSubmitView.as_view(), name="publication-manual-submit"),
    path("merge/", PublicationMergeView.as_view(), name="publication-merge"),
    path("<uuid:pk>/", PublicationDetailUpdateView.as_view(), name="publication-detail"),
    path("<uuid:pk>/association/approve/", PublicationAssociationApproveView.as_view(), name="publication-assoc-approve"),
    path("<uuid:pk>/association/reject/", PublicationAssociationRejectView.as_view(), name="publication-assoc-reject"),
    path("<uuid:pk>/association/unclaim/", PublicationAssociationUnclaimView.as_view(), name="publication-assoc-unclaim"),
    path("<uuid:pk>/association/remove/", PublicationAssociationRemoveView.as_view(), name="publication-assoc-remove"),
    path("<uuid:pk>/association/restore/", PublicationAssociationRestoreView.as_view(), name="publication-assoc-restore"),
    path(
        "<uuid:pk>/association/correct-position/",
        PublicationAssociationCorrectPositionView.as_view(),
        name="publication-assoc-correct-position",
    ),
    path(
        "<uuid:pk>/association/re-add/",
        PublicationAssociationReaddView.as_view(),
        name="publication-assoc-readd",
    ),
]
