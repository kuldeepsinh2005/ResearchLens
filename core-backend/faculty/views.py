"""Faculty onboarding, administration, self-service, and public directory views."""

import uuid

from django.db import transaction
from django.db.models import Q
from django.shortcuts import get_object_or_404
from rest_framework import generics, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound
from rest_framework.pagination import PageNumberPagination
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.models import UserRole
from accounts.permissions import IsDeptAdminOrSuperAdmin, IsFaculty
from publications.serializers import FacultyAssociationSerializer, PublicPublicationSerializer
from publications.services import (
    get_faculty_associations_queryset,
    get_visible_faculty_publications_queryset,
)

from .identifiers import discover_researcher_identifiers, verify_researcher_identifier
from .models import FacultyProfile
from .serializers import (
    AdminFacultyOnboardSerializer,
    AdminFacultyReadSerializer,
    AdminFacultyUpdateSerializer,
    FacultySelfServiceSerializer,
    FacultySelfServiceUpdateSerializer,
    IdentifierDiscoverSerializer,
    IdentifierVerifySerializer,
    PublicFacultyDetailSerializer,
    PublicFacultySerializer,
)


class _AdminFacultyPagination(PageNumberPagination):
    page_size = 10


class AdminFacultyViewSet(viewsets.ModelViewSet):
    """Department-scoped faculty onboarding, admin updates, and activation lifecycle."""

    permission_classes = [IsDeptAdminOrSuperAdmin]
    pagination_class = _AdminFacultyPagination
    http_method_names = ["get", "post", "patch", "head", "options"]

    def get_queryset(self):
        qs = FacultyProfile.objects.select_related("user", "department").order_by("full_name")
        user = self.request.user
        if user.is_authenticated and user.role == UserRole.DEPT_ADMIN:
            return qs.filter(department_id=user.department_id)
        return qs

    def get_serializer_class(self):
        if self.action == "create":
            return AdminFacultyOnboardSerializer
        if self.action == "partial_update":
            return AdminFacultyUpdateSerializer
        return AdminFacultyReadSerializer

    def create(self, request, *args, **kwargs):
        from publications.discovery import preview_faculty_works_discovery

        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        discovery_holder: dict = {
            "discovery": {
                "status": "PENDING_COMMIT",
                "message": "Discovery initiation scheduled after account commit.",
                "summary": None,
                "warnings": [],
            }
        }
        with transaction.atomic():
            profile = serializer.save()

            def _initiate_post_commit_discovery():
                try:
                    preview = preview_faculty_works_discovery(
                        profile,
                        enrich_incomplete=False,
                    )
                    discovery_holder["discovery"] = {
                        "status": preview.get("status"),
                        "message": preview.get("message"),
                        "summary": preview.get("summary"),
                        "warnings": preview.get("warnings") or [],
                    }
                except Exception:
                    discovery_holder["discovery"] = {
                        "status": "FAILED",
                        "message": "Discovery initiation failed after account creation; retry later.",
                        "summary": None,
                        "warnings": [
                            {
                                "provider": "OPENALEX",
                                "message": "Unexpected error during discovery initiation.",
                            }
                        ],
                    }

            transaction.on_commit(_initiate_post_commit_discovery)

        data = AdminFacultyReadSerializer(profile).data
        data["discovery_initiation"] = discovery_holder["discovery"]
        return Response(data, status=status.HTTP_201_CREATED)

    def partial_update(self, request, *args, **kwargs):
        instance = self.get_object()
        serializer = self.get_serializer(instance, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        profile = serializer.save()
        return Response(AdminFacultyReadSerializer(profile).data)

    @action(detail=True, methods=["post"])
    def deactivate(self, request, pk=None):
        profile = self.get_object()
        with transaction.atomic():
            profile.is_active = False
            profile.save(update_fields=["is_active", "updated_at"])
            profile.user.is_active = False
            profile.user.save(update_fields=["is_active", "updated_at"])
        return Response(AdminFacultyReadSerializer(profile).data)

    @action(detail=True, methods=["post"])
    def reactivate(self, request, pk=None):
        profile = self.get_object()
        with transaction.atomic():
            profile.is_active = True
            profile.save(update_fields=["is_active", "updated_at"])
            profile.user.is_active = True
            profile.user.save(update_fields=["is_active", "updated_at"])
        return Response(AdminFacultyReadSerializer(profile).data)

    @action(detail=True, methods=["post"], url_path="verify-identifier")
    def verify_identifier(self, request, pk=None):
        """Verify an external OpenAlex or ORCID identifier against the target faculty profile (read-only)."""
        profile = self.get_object()
        serializer = IdentifierVerifySerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = verify_researcher_identifier(
            faculty_profile=profile,
            provider=serializer.validated_data["provider"],
            identifier=serializer.validated_data["identifier"],
        )
        return Response(result, status=status.HTTP_200_OK)

    @action(detail=True, methods=["post"], url_path="discover-identifiers")
    def discover_identifiers(self, request, pk=None):
        """Discover candidate ORCID/OpenAlex identifiers for an authorized faculty profile (read-only)."""
        profile = self.get_object()
        serializer = IdentifierDiscoverSerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)
        result = discover_researcher_identifiers(
            profile,
            providers=serializer.validated_data["providers"],
        )
        return Response(result, status=status.HTTP_200_OK)

    @action(detail=True, methods=["post"], url_path="discover-works")
    def discover_works(self, request, pk=None):
        """Initiate or retry read-only publication discovery for an authorized faculty profile."""
        from publications.discovery import preview_faculty_works_discovery

        profile = self.get_object()
        result = preview_faculty_works_discovery(profile)
        return Response(result, status=status.HTTP_200_OK)


class FacultySelfServiceView(APIView):
    """Retrieve and update permitted fields on the authenticated faculty member's own profile."""

    permission_classes = [IsFaculty]

    def _get_own_profile(self, user) -> FacultyProfile:
        try:
            return FacultyProfile.objects.select_related("department", "user").get(user=user)
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

    def get(self, request):
        profile = self._get_own_profile(request.user)
        return Response(FacultySelfServiceSerializer(profile).data)

    def patch(self, request):
        profile = self._get_own_profile(request.user)
        serializer = FacultySelfServiceUpdateSerializer(profile, data=request.data, partial=True)
        serializer.is_valid(raise_exception=True)
        serializer.save()
        return Response(FacultySelfServiceSerializer(profile).data)


class FacultyIdentifierVerifyView(APIView):
    """Verify an external OpenAlex or ORCID identifier against the caller's profile without mutating DB."""

    permission_classes = [IsFaculty]

    def post(self, request):
        try:
            profile = FacultyProfile.objects.select_related("department").get(user=request.user)
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc

        serializer = IdentifierVerifySerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        result = verify_researcher_identifier(
            faculty_profile=profile,
            provider=serializer.validated_data["provider"],
            identifier=serializer.validated_data["identifier"],
        )
        return Response(result, status=status.HTTP_200_OK)

    @action(detail=True, methods=["post"], url_path="discover-identifiers")
    def discover_identifiers(self, request, pk=None):
        """Discover candidate ORCID/OpenAlex identifiers for an authorized faculty profile (read-only)."""
        profile = self.get_object()
        serializer = IdentifierDiscoverSerializer(data=request.data or {})
        serializer.is_valid(raise_exception=True)
        result = discover_researcher_identifiers(
            profile,
            providers=serializer.validated_data["providers"],
        )
        return Response(result, status=status.HTTP_200_OK)


def _active_public_faculty_queryset():
    return (
        FacultyProfile.objects.select_related("department")
        .filter(
            is_active=True,
            user__is_active=True,
            department__is_active=True,
        )
        .order_by("full_name")
    )


class PublicFacultyListView(generics.ListAPIView):
    """Unauthenticated active faculty directory with optional department filtering."""

    permission_classes = [AllowAny]
    serializer_class = PublicFacultySerializer

    def get_queryset(self):
        qs = _active_public_faculty_queryset()
        dept_param = (self.request.query_params.get("department") or "").strip()
        if dept_param:
            try:
                dept_uuid = uuid.UUID(dept_param)
                qs = qs.filter(department_id=dept_uuid)
            except ValueError:
                qs = qs.filter(department__code__iexact=dept_param)
        q_param = (self.request.query_params.get("q") or "").strip()
        if q_param:
            qs = qs.filter(
                Q(full_name__icontains=q_param)
                | Q(designation__icontains=q_param)
                | Q(research_interests__icontains=q_param)
            )
        return qs


class PublicFacultyDetailView(generics.RetrieveAPIView):
    """Unauthenticated active faculty profile detail (with APPROVED, non-removed publications)."""

    permission_classes = [AllowAny]
    serializer_class = PublicFacultyDetailSerializer

    def get_queryset(self):
        return _active_public_faculty_queryset()


class PublicFacultyPublicationsView(generics.ListAPIView):
    """Public list of APPROVED, non-removed publications for an active faculty member."""

    permission_classes = [AllowAny]
    serializer_class = PublicPublicationSerializer

    def get_queryset(self):
        profile = get_object_or_404(_active_public_faculty_queryset(), pk=self.kwargs["pk"])
        return get_visible_faculty_publications_queryset(profile)


class FacultyOwnPublicationsListView(generics.ListAPIView):
    """Authenticated faculty member's own associations across PENDING, APPROVED, and REJECTED."""

    permission_classes = [IsFaculty]
    serializer_class = FacultyAssociationSerializer
    pagination_class = _AdminFacultyPagination

    def get_queryset(self):
        try:
            profile = FacultyProfile.objects.select_related("department").get(user=self.request.user)
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc
        status_param = self.request.query_params.get("status")
        return get_faculty_associations_queryset(profile, status=status_param)


class FacultyOwnPublicationDetailView(generics.RetrieveAPIView):
    """Retrieve the authenticated faculty member's own association for a publication."""

    permission_classes = [IsFaculty]
    serializer_class = FacultyAssociationSerializer
    lookup_field = "publication_id"
    lookup_url_kwarg = "publication_id"

    def get_queryset(self):
        try:
            profile = FacultyProfile.objects.select_related("department").get(user=self.request.user)
        except FacultyProfile.DoesNotExist as exc:
            raise NotFound("Faculty profile not found for this user.") from exc
        return get_faculty_associations_queryset(profile)
