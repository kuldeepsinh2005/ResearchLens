"""URL routing for /api/v1/publications/*."""

from django.urls import path

from .views import (
    PublicationAssociationApproveView,
    PublicationAssociationRejectView,
    PublicationAssociationRemoveView,
    PublicationAssociationRestoreView,
    PublicationDetailUpdateView,
    PublicationListView,
)

app_name = "publications"

urlpatterns = [
    path("", PublicationListView.as_view(), name="publication-list"),
    path("<uuid:pk>/", PublicationDetailUpdateView.as_view(), name="publication-detail"),
    path("<uuid:pk>/association/approve/", PublicationAssociationApproveView.as_view(), name="publication-assoc-approve"),
    path("<uuid:pk>/association/reject/", PublicationAssociationRejectView.as_view(), name="publication-assoc-reject"),
    path("<uuid:pk>/association/remove/", PublicationAssociationRemoveView.as_view(), name="publication-assoc-remove"),
    path("<uuid:pk>/association/restore/", PublicationAssociationRestoreView.as_view(), name="publication-assoc-restore"),
]
