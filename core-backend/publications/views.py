"""Publication repository, shared metadata update, and faculty association views."""

import logging
import uuid

from django.db import IntegrityError, transaction
from django.db.models import Q
from django.shortcuts import get_object_or_404
from rest_framework import generics, status
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.pagination import PageNumberPagination
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.models import UserRole
from accounts.permissions import (
    IsAssociatedFaculty,
    IsDeptAdminOrSuperAdmin,
    IsFaculty,
    IsSuperAdmin,
)
from faculty.models import FacultyProfile

from .deduplication import merge_publications
from .duplicate_decisions import (
    confirm_distinct,
    confirm_duplicate_and_merge,
    defer_decision,
    reopen_decision,
    report_duplicate_pair,
)
from .duplicate_scan import scan_repository_duplicates
from .discovery import (
    RetryCooldownError,
    RetryInProgressError,
    compare_scholar_and_openalex_coverage,
    enrich_scholar_records,
    import_discovered_records,
    import_faculty_works_candidates,
    parse_bibtex_entries,
    parse_structured_records,
    preview_discovery_records,
    preview_faculty_works_discovery,
    retry_scholar_record_providers,
)
from .metadata_enrichment import (
    apply_approved_publication_metadata,
    enrich_existing_publication_metadata,
)
from .models import ApprovalStatus, Publication, PublicationDuplicateDecision
from .providers import search_enrichment_candidates
from .nlp_client import extract_topics
from .serializers import (
    AdminAuthorAssignSerializer,
    AdminAuthorNameSerializer,
    AdminAuthorReassignSerializer,
    AdminAuthorReorderSerializer,
    AdminAuthorStatusSerializer,
    AdminAuthorSwapSerializer,
    AdminDuplicateDecisionDetailSerializer,
    AdminDuplicateDecisionListSerializer,
    AdminPublicationSerializer,
    CorrectAuthorPositionSerializer,
    DiscoveryEnrichRetrySerializer,
    DiscoveryEnrichSerializer,
    DiscoveryImportSerializer,
    DiscoveryPreviewSerializer,
    DuplicateConfirmMergeInputSerializer,
    DuplicateReportInputSerializer,
    DuplicateScanInputSerializer,
    DuplicateScanResultSerializer,
    DuplicateTransitionInputSerializer,
    EnrichmentSearchSerializer,
    ExtractTopicsSerializer,
    FacultyAssociationSerializer,
    FacultyDismissedPublicationSerializer,
    FacultyDuplicateDecisionSerializer,
    FacultyWorksDiscoveryImportSerializer,
    FacultyWorksDiscoverySerializer,
    ManualDuplicatePreviewSerializer,
    ManualSubmitCreateSerializer,
    ManualSubmitReuseSerializer,
    PublicationMergeSerializer,
    PublicationMetadataUpdateSerializer,
    PublicPublicationSerializer,
    ReaddDismissedPublicationSerializer,
)
from .services import (
    DuplicateSubmissionError,
    _get_constraint_name,
    _lock_publication_for_admin,
    _lock_publication_for_faculty,
    admin_add_publication_author,
    admin_assign_faculty_to_author,
    admin_delete_unclaimed_author,
    admin_edit_publication_author_name,
    admin_reassign_faculty_author,
    admin_release_faculty_from_author,
    admin_reorder_publication_authors,
    admin_swap_faculty_authors,
    admin_update_association_status,
    approve_faculty_association,
    assert_admin_can_manage_publication,
    correct_faculty_author_position,
    create_manual_publication,
    filter_public_publications_queryset,
    get_admin_publications_queryset,
    get_canonical_publications_queryset,
    get_faculty_associations_queryset,
    get_faculty_dismissed_queryset,
    get_public_publications_queryset,
    preview_manual_submit_duplicates,
    readd_dismissed_publication,
    reject_faculty_association,
    remove_faculty_association,
    restore_faculty_association,
    reuse_existing_publication_for_faculty,
    unclaim_faculty_association,
)

logger = logging.getLogger(__name__)


class PublicationListView(generics.ListAPIView):
    """Public read-only canonical publication repository listing."""

    permission_classes = [AllowAny]
    serializer_class = PublicPublicationSerializer

    def get_queryset(self):
        return filter_public_publications_queryset(
            get_public_publications_queryset(),
            self.request.query_params,
        )


class _AdminTenPerPagePagination(PageNumberPagination):
    page_size = 10


class AdminPublicationListView(generics.ListAPIView):
    """Admin canonical publication listing scoped to SUPER_ADMIN or department-exclusive DEPT_ADMIN."""

    permission_classes = [IsDeptAdminOrSuperAdmin]
    serializer_class = AdminPublicationSerializer
    pagination_class = _AdminTenPerPagePagination

    def get_queryset(self):
        return filter_public_publications_queryset(
            get_admin_publications_queryset(self.request.user),
            self.request.query_params,
            enforce_public_visibility=False,
        )


def _save_publication_metadata_patch(*, publication_id, request_data, actor_user, partial=True):
    """Persist validated canonical metadata edits under lock for scoped admins or associated faculty.

    Both roles share this single write path and rely on Publication post_save ->
    transaction.on_commit() -> sync_publication_embedding() for post-commit embedding sync.
    """
    locker = (
        _lock_publication_for_faculty
        if getattr(actor_user, "role", None) == UserRole.FACULTY
        else _lock_publication_for_admin
    )
    try:
        with transaction.atomic():
            locked_pub, _ = locker(publication_id, actor_user)
            serializer = PublicationMetadataUpdateSerializer(
                locked_pub, data=request_data, partial=partial
            )
            serializer.is_valid(raise_exception=True)
            publication = serializer.save(last_updated_by=actor_user)
    except IntegrityError as exc:
        if _get_constraint_name(exc) == "uq_publication_normalized_doi":
            raise ValidationError({"doi": ["A publication with this normalized DOI already exists."]}) from exc
        raise
    return get_canonical_publications_queryset().get(pk=publication.pk)


class AdminPublicationDetailView(generics.RetrieveUpdateAPIView):
    """Admin canonical publication detail (GET) and metadata edit (PATCH) with strict department scoping."""

    http_method_names = ["get", "patch", "head", "options"]
    permission_classes = [IsDeptAdminOrSuperAdmin]

    def get_queryset(self):
        return get_canonical_publications_queryset()

    def get_serializer_class(self):
        if self.request.method == "PATCH":
            return PublicationMetadataUpdateSerializer
        return AdminPublicationSerializer

    def retrieve(self, request, *args, **kwargs):
        instance = self.get_object()
        assert_admin_can_manage_publication(request.user, list(instance.authors.all()))
        return Response(
            AdminPublicationSerializer(instance, context={"request": request}).data
        )

    def update(self, request, *args, **kwargs):
        partial = kwargs.pop("partial", True)
        instance = self.get_object()
        publication = _save_publication_metadata_patch(
            publication_id=instance.pk,
            request_data=request.data,
            actor_user=request.user,
            partial=partial,
        )
        return Response(
            AdminPublicationSerializer(publication, context={"request": request}).data
        )


class PublicationDetailUpdateView(generics.RetrieveUpdateAPIView):
    """Public read-only detail (GET) and associated-faculty or scoped-admin metadata edit (PATCH)."""

    http_method_names = ["get", "patch", "head", "options"]

    def get_permissions(self):
        if self.request.method == "PATCH":
            if getattr(self.request.user, "role", None) == UserRole.FACULTY:
                return [IsAssociatedFaculty()]
            return [IsDeptAdminOrSuperAdmin()]
        return [AllowAny()]

    def get_queryset(self):
        if self.request.method == "PATCH":
            return get_canonical_publications_queryset()
        return filter_public_publications_queryset(
            get_public_publications_queryset(),
            self.request.query_params,
        )

    def get_serializer_class(self):
        if self.request.method == "PATCH":
            return PublicationMetadataUpdateSerializer
        return PublicPublicationSerializer

    def update(self, request, *args, **kwargs):
        partial = kwargs.pop("partial", True)
        instance = self.get_object()
        publication = _save_publication_metadata_patch(
            publication_id=instance.pk,
            request_data=request.data,
            actor_user=request.user,
            partial=partial,
        )
        return Response(PublicPublicationSerializer(publication).data)


def _attempt_manual_submit_abstract_enrichment(*, publication_id, actor_user) -> dict:
    """Best-effort abstract enrichment after manual submission/reuse without failing submit."""
    try:
        return enrich_existing_publication_metadata(
            publication_id=publication_id,
            actor_user=actor_user,
            target_fields=("abstract",),
            require_auth_check=False,
        )
    except Exception:
        logger.warning(
            "Abstract enrichment after manual submit failed for publication %s.",
            publication_id,
            exc_info=True,
        )
        return {
            "status": "PROVIDER_ERROR",
            "updated_fields": [],
            "field_sources": {},
            "preserved_fields": [],
            "not_found_fields": ["abstract"],
            "skipped_ambiguous_fields": [],
            "unavailable_providers": [],
            "warnings": [{"provider": "ENRICHMENT", "message": "Abstract enrichment failed unexpectedly."}],
            "embedding_sync_triggered": False,
        }


class PublicationEnrichMissingMetadataView(APIView):
    """On-demand missing metadata discovery for an existing canonical publication."""

    def get_permissions(self):
        if getattr(self.request.user, "role", None) == UserRole.FACULTY:
            return [IsAssociatedFaculty()]
        return [IsDeptAdminOrSuperAdmin()]

    def post(self, request, pk):
        publication = get_object_or_404(get_canonical_publications_queryset(), pk=pk)
        self.check_object_permissions(request, publication)

        # Do NOT wrap in transaction.atomic() — external provider HTTP calls run outside locks.
        if isinstance(request.data, dict) and "approved_fields" in request.data:
            summary = apply_approved_publication_metadata(
                publication_id=publication.pk,
                actor_user=request.user,
                approved_fields=request.data.get("approved_fields"),
                provider=request.data.get("provider"),
            )
        else:
            summary = enrich_existing_publication_metadata(
                publication_id=publication.pk,
                actor_user=request.user,
                require_auth_check=True,
            )
        refreshed = get_canonical_publications_queryset().get(pk=publication.pk)
        if getattr(request.user, "role", None) == UserRole.FACULTY:
            pub_data = PublicPublicationSerializer(refreshed).data
        else:
            pub_data = AdminPublicationSerializer(refreshed, context={"request": request}).data
        return Response(
            {
                **summary,
                "publication": pub_data,
            },
            status=status.HTTP_200_OK,
        )


class _BaseAdminAuthorView(APIView):
    permission_classes = [IsDeptAdminOrSuperAdmin]

    def _serialize_publication(self, publication_id, request):
        pub = get_canonical_publications_queryset().get(pk=publication_id)
        return Response(
            AdminPublicationSerializer(pub, context={"request": request}).data,
            status=status.HTTP_200_OK,
        )


class AdminPublicationAuthorAddView(_BaseAdminAuthorView):
    """Add a new unclaimed canonical author position to a publication."""

    def post(self, request, pk):
        serializer = AdminAuthorNameSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_add_publication_author(
            publication_id=pk,
            author_name=serializer.validated_data["author_name"],
            actor_user=request.user,
        )
        pub = get_canonical_publications_queryset().get(pk=pk)
        return Response(
            AdminPublicationSerializer(pub, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class AdminPublicationAuthorUpdateView(_BaseAdminAuthorView):
    """Edit canonical author_name (PATCH) or delete an unclaimed author slot (DELETE)."""

    def patch(self, request, pk, author_id):
        serializer = AdminAuthorNameSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_edit_publication_author_name(
            publication_id=pk,
            author_id=author_id,
            author_name=serializer.validated_data["author_name"],
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)

    def delete(self, request, pk, author_id):
        admin_delete_unclaimed_author(
            publication_id=pk,
            author_id=author_id,
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class AdminPublicationAuthorReorderView(_BaseAdminAuthorView):
    """Atomically reorder the complete canonical author list for a publication."""

    def post(self, request, pk):
        serializer = AdminAuthorReorderSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_reorder_publication_authors(
            publication_id=pk,
            author_ids=serializer.validated_data["author_ids"],
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class AdminPublicationAuthorAssignView(_BaseAdminAuthorView):
    """Assign an active faculty profile to an unclaimed author slot."""

    def post(self, request, pk, author_id):
        serializer = AdminAuthorAssignSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_assign_faculty_to_author(
            publication_id=pk,
            author_id=author_id,
            faculty_profile_id=serializer.validated_data["faculty_profile_id"],
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class AdminPublicationAuthorReleaseView(_BaseAdminAuthorView):
    """Release a faculty association from an author slot without deleting the slot."""

    def post(self, request, pk, author_id):
        admin_release_faculty_from_author(
            publication_id=pk,
            author_id=author_id,
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class AdminPublicationAuthorReassignView(_BaseAdminAuthorView):
    """Move a faculty association from one author slot to another unclaimed slot."""

    def post(self, request, pk, author_id):
        serializer = AdminAuthorReassignSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_reassign_faculty_author(
            publication_id=pk,
            source_author_id=author_id,
            target_author_id=serializer.validated_data["target_author_id"],
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class AdminPublicationAuthorSwapView(_BaseAdminAuthorView):
    """Atomically swap two claimed faculty associations between two slots."""

    def post(self, request, pk):
        serializer = AdminAuthorSwapSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_swap_faculty_authors(
            publication_id=pk,
            author_id_a=serializer.validated_data["author_id_a"],
            author_id_b=serializer.validated_data["author_id_b"],
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class AdminPublicationAuthorStatusView(_BaseAdminAuthorView):
    """Approve, reject, hide, or restore a faculty association within admin scope."""

    def post(self, request, pk, author_id):
        serializer = AdminAuthorStatusSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        admin_update_association_status(
            publication_id=pk,
            author_id=author_id,
            action=serializer.validated_data["action"],
            actor_user=request.user,
        )
        return self._serialize_publication(pk, request)


class _BaseFacultyAssociationActionView(APIView):
    """Resolve Publication + caller's FacultyProfile from request.user and apply one state action."""

    permission_classes = [IsFaculty]
    action_fn = None

    def post(self, request, pk):
        publication = get_object_or_404(Publication, pk=pk)
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        result = self.__class__.action_fn(publication, faculty_profile, actor_user=request.user)
        if isinstance(result, dict):
            return Response(result, status=status.HTTP_200_OK)
        return Response(FacultyAssociationSerializer(result).data)


class PublicationAssociationApproveView(_BaseFacultyAssociationActionView):
    action_fn = staticmethod(approve_faculty_association)


class PublicationAssociationRejectView(_BaseFacultyAssociationActionView):
    action_fn = staticmethod(reject_faculty_association)


class PublicationAssociationUnclaimView(_BaseFacultyAssociationActionView):
    action_fn = staticmethod(unclaim_faculty_association)


class PublicationAssociationRemoveView(_BaseFacultyAssociationActionView):
    action_fn = staticmethod(remove_faculty_association)


class PublicationAssociationRestoreView(_BaseFacultyAssociationActionView):
    action_fn = staticmethod(restore_faculty_association)


class PublicationAssociationCorrectPositionView(APIView):
    """Move caller's association to an unclaimed matching canonical author slot."""

    permission_classes = [IsFaculty]

    def post(self, request, pk):
        publication = get_object_or_404(Publication, pk=pk)
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = CorrectAuthorPositionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        updated_link = correct_faculty_author_position(
            publication,
            faculty_profile,
            serializer.validated_data["author_position"],
            actor_user=request.user,
        )
        refreshed = (
            get_faculty_associations_queryset(faculty_profile)
            .filter(pk=updated_link.pk)
            .first()
            or updated_link
        )
        return Response(FacultyAssociationSerializer(refreshed).data, status=status.HTTP_200_OK)


class FacultyDismissedPublicationsListView(generics.ListAPIView):
    """Private list of publications rejected or unclaimed by the authenticated faculty member."""

    permission_classes = [IsFaculty]
    serializer_class = FacultyDismissedPublicationSerializer
    pagination_class = _AdminTenPerPagePagination

    def _get_faculty_profile(self):
        try:
            return self.request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

    def get_queryset(self):
        return get_faculty_dismissed_queryset(self._get_faculty_profile())

    def get_serializer_context(self):
        ctx = super().get_serializer_context()
        ctx["faculty_profile"] = self._get_faculty_profile()
        return ctx


class PublicationAssociationReaddView(APIView):
    """Explicitly re-add a previously rejected/unclaimed publication via the manual claim workflow."""

    permission_classes = [IsFaculty]

    def post(self, request, pk):
        publication = get_object_or_404(Publication, pk=pk)
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = ReaddDismissedPublicationSerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)
        association = readd_dismissed_publication(
            publication,
            faculty_profile,
            actor_user=request.user,
        )
        refreshed = (
            get_faculty_associations_queryset(faculty_profile)
            .filter(pk=association.pk)
            .first()
            or association
        )
        return Response(FacultyAssociationSerializer(refreshed).data, status=status.HTTP_200_OK)


class EnrichmentSearchView(APIView):
    """Search Crossref and OpenAlex for candidate metadata without DB writes."""

    permission_classes = [IsFaculty]

    def post(self, request):
        serializer = EnrichmentSearchSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = search_enrichment_candidates(
            doi=serializer.validated_data.get("doi"),
            query=serializer.validated_data.get("query"),
        )
        for cand in result.get("candidates") or []:
            cand["duplicate_check"] = preview_manual_submit_duplicates(cand)
        return Response(result, status=status.HTTP_200_OK)


class ManualDuplicatePreviewView(APIView):
    """Read-only centralized duplicate preview for Manual Submit & Enrich."""

    permission_classes = [IsFaculty]

    def post(self, request):
        serializer = ManualDuplicatePreviewSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        return Response(
            preview_manual_submit_duplicates(serializer.validated_data),
            status=status.HTTP_200_OK,
        )


class ManualPublicationSubmitView(APIView):
    """Submit a publication manually via existing-publication reuse or new creation."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        if request.data.get("existing_publication_id") is not None:
            serializer = ManualSubmitReuseSerializer(data=request.data)
            serializer.is_valid(raise_exception=True)
            association = reuse_existing_publication_for_faculty(
                publication_id=serializer.validated_data["existing_publication_id"],
                faculty_profile=faculty_profile,
                author_position=serializer.validated_data.get("author_position"),
                author_name=serializer.validated_data.get("author_name"),
            )
            abstract_enrichment = _attempt_manual_submit_abstract_enrichment(
                publication_id=association.publication_id,
                actor_user=request.user,
            )
            association = (
                get_faculty_associations_queryset(faculty_profile)
                .filter(pk=association.pk)
                .first()
                or association
            )
            return Response(
                {
                    **FacultyAssociationSerializer(association).data,
                    "abstract_enrichment": abstract_enrichment,
                },
                status=status.HTTP_200_OK,
            )

        serializer = ManualSubmitCreateSerializer(
            data=request.data,
            context={"faculty_profile": faculty_profile},
        )
        serializer.is_valid(raise_exception=True)
        try:
            publication = create_manual_publication(
                faculty_profile=faculty_profile,
                user=request.user,
                validated_data=serializer.validated_data,
            )
        except DuplicateSubmissionError as exc:
            return Response(exc.payload, status=status.HTTP_400_BAD_REQUEST)
        abstract_enrichment = _attempt_manual_submit_abstract_enrichment(
            publication_id=publication.pk,
            actor_user=request.user,
        )
        association = get_faculty_associations_queryset(faculty_profile).get(
            publication=publication
        )
        return Response(
            {
                **FacultyAssociationSerializer(association).data,
                "abstract_enrichment": abstract_enrichment,
            },
            status=status.HTTP_201_CREATED,
        )


def _parse_discovery_payload(validated_data: dict):
    if "bibtex" in validated_data:
        return parse_bibtex_entries(validated_data["bibtex"])
    return parse_structured_records(validated_data["records"])


class DiscoveryPreviewView(APIView):
    """Preview and classify permitted Google Scholar BibTeX or JSON records without DB writes."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            _ = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = DiscoveryPreviewSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        parsed_items = _parse_discovery_payload(serializer.validated_data)
        return Response(
            preview_discovery_records(parsed_items),
            status=status.HTTP_200_OK,
        )


class DiscoveryEnrichView(APIView):
    """Read-only Crossref + OpenAlex metadata enrichment preview for Scholar imports."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            _ = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = DiscoveryEnrichSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        parsed_items = _parse_discovery_payload(serializer.validated_data)
        indices = serializer.validated_data.get("indices")
        return Response(
            enrich_scholar_records(parsed_items, indices=indices),
            status=status.HTTP_200_OK,
        )


class DiscoveryEnrichRetryView(APIView):
    """Read-only per-paper, per-provider retry for failed Scholar enrichment providers."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            _ = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = DiscoveryEnrichRetrySerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            payload = retry_scholar_record_providers(
                record=serializer.validated_data["record"],
                providers=serializer.validated_data["providers"],
                index=serializer.validated_data["index"],
                attempt=serializer.validated_data["attempt"],
                retry_token=serializer.validated_data["retry_token"],
            )
        except (RetryInProgressError, RetryCooldownError) as exc:
            return Response(exc.payload, status=exc.status_code)
        return Response(payload, status=status.HTTP_200_OK)


class DiscoveryCoverageView(APIView):
    """Read-only unified coverage comparison across Scholar export, OpenAlex, and ResearchLens."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = DiscoveryPreviewSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        parsed_items = _parse_discovery_payload(serializer.validated_data)
        scholar_preview = preview_discovery_records(parsed_items)

        try:
            openalex_preview = preview_faculty_works_discovery(
                faculty_profile,
                enrich_incomplete=False,
            )
        except Exception:
            openalex_preview = {
                "status": "ERROR",
                "message": (
                    "OpenAlex retrieval failed unexpectedly. Scholar export results "
                    "are still shown below against ResearchLens."
                ),
                "verified_identifiers": {"openalex_id": None, "orcid": None},
                "summary": {
                    "total": 0,
                    "NEW": 0,
                    "EXACT_DOI_MATCH": 0,
                    "STRONG_BIBLIOGRAPHIC_MATCH": 0,
                    "FUZZY_DUPLICATE_CANDIDATE": 0,
                },
                "candidates": [],
                "warnings": [
                    {
                        "provider": "OPENALEX",
                        "message": "OpenAlex retrieval failed unexpectedly.",
                    }
                ],
            }

        return Response(
            compare_scholar_and_openalex_coverage(scholar_preview, openalex_preview),
            status=status.HTTP_200_OK,
        )


class DiscoveryImportView(APIView):
    """Import permitted discovery records with per-record transactions and state preservation."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = DiscoveryImportSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        parsed_items = _parse_discovery_payload(serializer.validated_data)
        result = import_discovered_records(
            parsed_items=parsed_items,
            faculty_profile=faculty_profile,
            user=request.user,
            confirmed_matches=serializer.validated_data.get("confirmed_matches"),
            confirmed_new_indices=serializer.validated_data.get("confirmed_new_indices"),
            author_positions=serializer.validated_data.get("author_positions"),
        )
        return Response(result, status=status.HTTP_200_OK)


class FacultyWorksDiscoveryPreviewView(APIView):
    """Read-only Phase 4/5/6 automatic publication discovery preview for the caller's profile."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = FacultyWorksDiscoverySerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)
        result = preview_faculty_works_discovery(
            faculty_profile,
            enrich_incomplete=serializer.validated_data["enrich_incomplete"],
            current_year_only=serializer.validated_data["current_year_only"],
        )
        return Response(result, status=status.HTTP_200_OK)


class FacultyWorksDiscoveryImportView(APIView):
    """Import selected Phase 4/9 discovered works through Phase 7 unified ingestion."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            faculty_profile = request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = FacultyWorksDiscoveryImportSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = import_faculty_works_candidates(
            candidates=serializer.validated_data["candidates"],
            faculty_profile=faculty_profile,
            user=request.user,
            confirmed_matches=serializer.validated_data.get("confirmed_matches"),
            confirmed_new_indices=serializer.validated_data.get("confirmed_new_indices"),
            author_positions=serializer.validated_data.get("author_positions"),
        )
        return Response(result, status=status.HTTP_200_OK)


class PublicationMergeView(APIView):
    """Confirmed duplicate publication merge restricted to SUPER_ADMIN."""

    permission_classes = [IsSuperAdmin]

    def post(self, request):
        serializer = PublicationMergeSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = merge_publications(
            source_publication_id=serializer.validated_data["source_publication_id"],
            target_publication_id=serializer.validated_data["target_publication_id"],
            user=request.user,
        )
        target_pub = get_canonical_publications_queryset().get(
            pk=result["target_publication_id"]
        )
        return Response(
            {
                **result,
                "target_publication": PublicPublicationSerializer(target_pub).data,
            },
            status=status.HTTP_200_OK,
        )


class ExtractTopicsView(APIView):
    """Suggest candidate topic keywords via optional NLP service without DB writes."""

    permission_classes = [IsFaculty]

    def post(self, request):
        serializer = ExtractTopicsSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = extract_topics(
            title=serializer.validated_data["title"],
            abstract=serializer.validated_data.get("abstract"),
        )
        return Response(result, status=status.HTTP_200_OK)


def _get_admin_duplicate_decisions_queryset(user):
    """Return duplicate decisions scoped to SUPER_ADMIN (all) or DEPT_ADMIN (own dept)."""
    if user.role == UserRole.SUPER_ADMIN:
        return PublicationDuplicateDecision.objects.all()
    dept_id = user.department_id
    return (
        PublicationDuplicateDecision.objects.filter(
            Q(department_ids__contains=[str(dept_id)])
            | Q(
                publication_a__authors__faculty__department_id=dept_id,
                publication_a__authors__approval_status=ApprovalStatus.APPROVED,
                publication_a__authors__is_removed=False,
            )
            | Q(
                publication_b__authors__faculty__department_id=dept_id,
                publication_b__authors__approval_status=ApprovalStatus.APPROVED,
                publication_b__authors__is_removed=False,
            )
        )
        .distinct()
    )


def _get_faculty_duplicate_decisions_queryset(user, faculty_profile):
    """Return duplicate decisions involving publications with an eligible faculty association."""
    eligible_statuses = (ApprovalStatus.APPROVED, ApprovalStatus.PENDING)
    return (
        PublicationDuplicateDecision.objects.filter(
            Q(
                publication_a__authors__faculty=faculty_profile,
                publication_a__authors__is_removed=False,
                publication_a__authors__approval_status__in=eligible_statuses,
            )
            | Q(
                publication_b__authors__faculty=faculty_profile,
                publication_b__authors__is_removed=False,
                publication_b__authors__approval_status__in=eligible_statuses,
            )
        )
        .distinct()
    )


def _is_publication_reportable_by_user(pub_id, user) -> bool:
    """Enforce publication visibility eligibility for duplicate reporting without leaking private rows."""
    if user.role == UserRole.SUPER_ADMIN:
        return Publication.objects.filter(pk=pub_id).exists()
    public_ids = get_public_publications_queryset().values("id")
    if user.role == UserRole.DEPT_ADMIN:
        return (
            Publication.objects.filter(pk=pub_id)
            .filter(
                Q(id__in=public_ids)
                | Q(
                    authors__faculty__department_id=user.department_id,
                    authors__approval_status=ApprovalStatus.APPROVED,
                    authors__is_removed=False,
                )
            )
            .exists()
        )
    if user.role == UserRole.FACULTY:
        try:
            faculty_profile = user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc
        return (
            Publication.objects.filter(pk=pub_id)
            .filter(Q(id__in=public_ids) | Q(authors__faculty=faculty_profile))
            .exists()
        )
    return False


class AdminDuplicateDecisionListView(generics.ListAPIView):
    """Paginated duplicate-review queue scoped before pagination."""

    permission_classes = [IsDeptAdminOrSuperAdmin]
    serializer_class = AdminDuplicateDecisionListSerializer
    pagination_class = _AdminTenPerPagePagination

    def get_queryset(self):
        qs = _get_admin_duplicate_decisions_queryset(self.request.user)
        workflow_status = self.request.query_params.get("workflow_status")
        if workflow_status:
            qs = qs.filter(workflow_status=workflow_status.strip().upper())
        decision = self.request.query_params.get("decision")
        if decision:
            qs = qs.filter(decision=decision.strip().upper())
        pub_id = self.request.query_params.get("publication_id")
        if pub_id:
            clean_pub_id = pub_id.strip()
            try:
                parsed_pub_uuid = uuid.UUID(clean_pub_id)
            except ValueError as exc:
                raise ValidationError({"publication_id": "Invalid UUID format."}) from exc
            qs = qs.filter(
                Q(publication_a_uuid=parsed_pub_uuid) | Q(publication_b_uuid=parsed_pub_uuid)
            )
        return qs


class AdminDuplicateDecisionDetailView(APIView):
    """Read-only admin detail view with sanitized evidence and history."""

    permission_classes = [IsDeptAdminOrSuperAdmin]

    def get(self, request, pk):
        decision_obj = get_object_or_404(
            _get_admin_duplicate_decisions_queryset(request.user),
            pk=pk,
        )
        return Response(
            AdminDuplicateDecisionDetailSerializer(decision_obj, context={"request": request}).data,
            status=status.HTTP_200_OK,
        )


class FacultyDuplicateDecisionListView(generics.ListAPIView):
    """Paginated list of duplicate decisions relevant to the authenticated faculty member."""

    permission_classes = [IsFaculty]
    serializer_class = FacultyDuplicateDecisionSerializer

    def get_queryset(self):
        try:
            faculty_profile = self.request.user.faculty_profile
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc
        qs = _get_faculty_duplicate_decisions_queryset(self.request.user, faculty_profile)
        workflow_status = self.request.query_params.get("workflow_status")
        if workflow_status:
            qs = qs.filter(workflow_status=workflow_status.strip().upper())
        decision = self.request.query_params.get("decision")
        if decision:
            qs = qs.filter(decision=decision.strip().upper())
        return qs


class DuplicateDecisionReportView(APIView):
    """Report a candidate duplicate pair (DEPT_ADMIN or SUPER_ADMIN only)."""

    permission_classes = [IsDeptAdminOrSuperAdmin]

    def post(self, request):
        user = request.user
        serializer = DuplicateReportInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        pub_a_id = serializer.validated_data["publication_a_id"]
        pub_b_id = serializer.validated_data["publication_b_id"]

        if not _is_publication_reportable_by_user(
            pub_a_id, user
        ) or not _is_publication_reportable_by_user(pub_b_id, user):
            raise NotFound("One or both publications were not found.")

        decision_obj, created = report_duplicate_pair(
            publication_a_id=pub_a_id,
            publication_b_id=pub_b_id,
            actor_user=user,
            notes=serializer.validated_data["notes"],
        )
        return Response(
            AdminDuplicateDecisionDetailSerializer(decision_obj, context={"request": request}).data,
            status=status.HTTP_201_CREATED if created else status.HTTP_200_OK,
        )


class _BaseDuplicateDecisionTransitionView(APIView):
    permission_classes = [IsDeptAdminOrSuperAdmin]
    transition_fn = None

    def post(self, request, pk):
        get_object_or_404(_get_admin_duplicate_decisions_queryset(request.user), pk=pk)
        serializer = DuplicateTransitionInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        updated = self.__class__.transition_fn(
            decision_id=pk,
            actor_user=request.user,
            notes=serializer.validated_data["notes"],
            expected_decision=serializer.validated_data["expected_decision"],
        )
        return Response(
            AdminDuplicateDecisionDetailSerializer(updated, context={"request": request}).data,
            status=status.HTTP_200_OK,
        )


class DuplicateDecisionConfirmDistinctView(_BaseDuplicateDecisionTransitionView):
    transition_fn = staticmethod(confirm_distinct)


class DuplicateDecisionDeferView(_BaseDuplicateDecisionTransitionView):
    transition_fn = staticmethod(defer_decision)


class DuplicateDecisionReopenView(_BaseDuplicateDecisionTransitionView):
    transition_fn = staticmethod(reopen_decision)


class DuplicateDecisionConfirmDuplicateView(APIView):
    """SUPER_ADMIN confirm-duplicate and atomic merge via confirm_duplicate_and_merge()."""

    permission_classes = [IsSuperAdmin]

    def post(self, request, pk):
        # Do NOT wrap in transaction.atomic() — merge_publications() manages outermost
        # expand-and-retry transactions internally.
        get_object_or_404(PublicationDuplicateDecision.objects.all(), pk=pk)
        serializer = DuplicateConfirmMergeInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        merge_result = confirm_duplicate_and_merge(
            decision_id=pk,
            canonical_publication_id=serializer.validated_data["canonical_publication_id"],
            actor_user=request.user,
            notes=serializer.validated_data["notes"],
        )
        decision_obj = PublicationDuplicateDecision.objects.get(pk=merge_result["decision_id"])
        return Response(
            {
                "decision": AdminDuplicateDecisionDetailSerializer(
                    decision_obj, context={"request": request}
                ).data,
                "merge_result": merge_result,
            },
            status=status.HTTP_200_OK,
        )


class DuplicateDecisionScanView(APIView):
    """SUPER_ADMIN bounded repository-wide duplicate discovery batch endpoint."""

    permission_classes = [IsSuperAdmin]

    def post(self, request):
        # Do NOT wrap in transaction.atomic() — report_duplicate_pair() handles
        # per-pair transactions and lock ordering internally.
        serializer = DuplicateScanInputSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        result = scan_repository_duplicates(
            after_id=data.get("after_id"),
            limit=data["limit"],
            updated_after=data.get("updated_after"),
            scan_started_at=data.get("scan_started_at"),
            scan_run_id=data.get("scan_run_id"),
            continuation_token=data.get("continuation_token"),
            dry_run=data["dry_run"],
            initiated_by_user=request.user,
        )
        return Response(
            DuplicateScanResultSerializer(result).data,
            status=status.HTTP_200_OK,
        )
