"""Publication repository, shared metadata update, and faculty association views."""

from django.db import IntegrityError, transaction
from django.shortcuts import get_object_or_404
from rest_framework import generics, status
from rest_framework.exceptions import NotFound, ValidationError
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAssociatedFaculty, IsFaculty, IsSuperAdmin
from faculty.models import FacultyProfile

from .deduplication import merge_publications
from .discovery import (
    import_discovered_records,
    import_faculty_works_candidates,
    parse_bibtex_entries,
    parse_structured_records,
    preview_discovery_records,
    preview_faculty_works_discovery,
)
from .models import Publication
from .providers import search_enrichment_candidates
from .nlp_client import extract_topics
from .serializers import (
    CorrectAuthorPositionSerializer,
    DiscoveryImportSerializer,
    DiscoveryPreviewSerializer,
    EnrichmentSearchSerializer,
    ExtractTopicsSerializer,
    FacultyAssociationSerializer,
    FacultyDismissedPublicationSerializer,
    FacultyWorksDiscoveryImportSerializer,
    FacultyWorksDiscoverySerializer,
    ManualSubmitCreateSerializer,
    ManualSubmitReuseSerializer,
    PublicationMergeSerializer,
    PublicationMetadataUpdateSerializer,
    PublicPublicationSerializer,
    ReaddDismissedPublicationSerializer,
)
from .services import (
    _get_constraint_name,
    approve_faculty_association,
    correct_faculty_author_position,
    create_manual_publication,
    filter_public_publications_queryset,
    get_canonical_publications_queryset,
    get_faculty_associations_queryset,
    get_faculty_dismissed_queryset,
    get_public_publications_queryset,
    readd_dismissed_publication,
    reject_faculty_association,
    remove_faculty_association,
    restore_faculty_association,
    reuse_existing_publication_for_faculty,
    unclaim_faculty_association,
)


class PublicationListView(generics.ListAPIView):
    """Public read-only canonical publication repository listing."""

    permission_classes = [AllowAny]
    serializer_class = PublicPublicationSerializer

    def get_queryset(self):
        return filter_public_publications_queryset(
            get_public_publications_queryset(),
            self.request.query_params,
        )


class AdminPublicationListView(generics.ListAPIView):
    """Super-Admin-only canonical publication listing (includes non-public records for merge review)."""

    permission_classes = [IsSuperAdmin]
    serializer_class = PublicPublicationSerializer

    def get_queryset(self):
        return filter_public_publications_queryset(
            get_canonical_publications_queryset(),
            self.request.query_params,
            enforce_public_visibility=False,
        )


class AdminPublicationDetailView(generics.RetrieveAPIView):
    """Super-Admin-only canonical publication detail (includes non-public records for merge review)."""

    permission_classes = [IsSuperAdmin]
    serializer_class = PublicPublicationSerializer

    def get_queryset(self):
        return get_canonical_publications_queryset()


class PublicationDetailUpdateView(generics.RetrieveUpdateAPIView):
    """Public read-only detail (GET) and associated-faculty shared metadata edit (PATCH)."""

    http_method_names = ["get", "patch", "head", "options"]

    def get_permissions(self):
        if self.request.method == "PATCH":
            return [IsAssociatedFaculty()]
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
        serializer = self.get_serializer(instance, data=request.data, partial=partial)
        serializer.is_valid(raise_exception=True)
        try:
            with transaction.atomic():
                publication = serializer.save(last_updated_by=request.user)
        except IntegrityError as exc:
            if _get_constraint_name(exc) == "uq_publication_normalized_doi":
                raise ValidationError({"doi": ["A publication with this normalized DOI already exists."]}) from exc
            raise
        publication = get_canonical_publications_queryset().get(pk=publication.pk)
        return Response(PublicPublicationSerializer(publication).data)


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
            author_position=serializer.validated_data.get("author_position"),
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
        return Response(result, status=status.HTTP_200_OK)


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
            association = (
                get_faculty_associations_queryset(faculty_profile)
                .filter(pk=association.pk)
                .first()
                or association
            )
            return Response(
                FacultyAssociationSerializer(association).data,
                status=status.HTTP_200_OK,
            )

        serializer = ManualSubmitCreateSerializer(
            data=request.data,
            context={"faculty_profile": faculty_profile},
        )
        serializer.is_valid(raise_exception=True)
        publication = create_manual_publication(
            faculty_profile=faculty_profile,
            user=request.user,
            validated_data=serializer.validated_data,
        )
        association = get_faculty_associations_queryset(faculty_profile).get(
            publication=publication
        )
        return Response(
            FacultyAssociationSerializer(association).data,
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
