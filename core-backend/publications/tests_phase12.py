"""Phase 12 regression tests: rich public detail visibility and metadata preservation."""

from __future__ import annotations

from django.test import TestCase
from rest_framework.exceptions import ValidationError
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .ingestion import ingest_publication_candidate
from .models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


class Phase12RichDetailAndMetadataPreservationTests(TestCase):
    """Verify public associated_faculty filtering and non-overwriting enrichment safeguards."""

    def setUp(self):
        self.dept_active = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        self.dept_inactive = Department.objects.create(code="ME", name="Mechanical Engineering", is_active=False)

        self.user_app = User.objects.create_user(email="p12.app@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_pend = User.objects.create_user(email="p12.pend@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_rem = User.objects.create_user(email="p12.rem@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_inact_prof = User.objects.create_user(email="p12.inprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_inact_dept = User.objects.create_user(email="p12.indept@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)

        self.fac_app = FacultyProfile.objects.create(
            user=self.user_app, department=self.dept_active, full_name="Dr. Approved Author", designation="Professor"
        )
        self.fac_pend = FacultyProfile.objects.create(
            user=self.user_pend, department=self.dept_active, full_name="Dr. Pending Author", designation="Assistant Professor"
        )
        self.fac_rem = FacultyProfile.objects.create(
            user=self.user_rem, department=self.dept_active, full_name="Dr. Removed Author", designation="Associate Professor"
        )
        self.fac_inact_prof = FacultyProfile.objects.create(
            user=self.user_inact_prof,
            department=self.dept_active,
            full_name="Dr. Inactive Profile",
            designation="Professor",
            is_active=False,
        )
        self.fac_inact_dept = FacultyProfile.objects.create(
            user=self.user_inact_dept,
            department=self.dept_inactive,
            full_name="Dr. Inactive Dept",
            designation="Professor",
            is_active=True,
        )
        self.client = APIClient()

    def test_public_detail_associated_faculty_filters_strictly(self):
        pub = Publication.objects.create(
            title="Curated Detail Publication",
            doi="10.1000/p12.detail",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.fac_app, author_name="Dr. Approved Author", author_position=1,
            approval_status=ApprovalStatus.APPROVED, is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.fac_pend, author_name="Dr. Pending Author", author_position=2,
            approval_status=ApprovalStatus.PENDING, is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.fac_rem, author_name="Dr. Removed Author", author_position=3,
            approval_status=ApprovalStatus.APPROVED, is_removed=True,
        )
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.fac_inact_prof, author_name="Dr. Inactive Profile", author_position=4,
            approval_status=ApprovalStatus.APPROVED, is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.fac_inact_dept, author_name="Dr. Inactive Dept", author_position=5,
            approval_status=ApprovalStatus.APPROVED, is_removed=False,
        )

        res = self.client.get(f"/api/v1/publications/{pub.id}/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.data["authors"]), 5)
        self.assertEqual(len(res.data["associated_faculty"]), 1)
        self.assertEqual(res.data["associated_faculty"][0]["faculty_profile_id"], str(self.fac_app.id))
        self.assertEqual(res.data["associated_faculty"][0]["department_code"], "CE")

    def test_enrichment_preserves_curated_metadata_fills_blanks_and_rejects_doi_conflict(self):
        pub = Publication.objects.create(
            title="Curated Canonical Title",
            doi="10.1000/curated.2025",
            abstract="Curated abstract text.",
            publication_year=2025,
            venue_name="Curated Venue",
            paper_url="https://example.org/curated",
            publisher=None,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.fac_app,
            author_name="Dr. Approved Author",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # Re-ingest same DOI with different provider values + whitespace + missing publisher filled
        res = ingest_publication_candidate(
            candidate={
                "title": "Provider Overwrite Attempt Title",
                "doi": "10.1000/curated.2025",
                "abstract": "",
                "publication_year": 2025,
                "venue_name": "   ",
                "paper_url": "https://provider.example/other",
                "publisher": "IEEE",
                "keywords": ["   ", "distributed systems"],
                "authors": [{"name": "Dr. Approved Author", "author_position": 1}],
                "metadata_source": MetadataSource.OPENALEX,
            },
            actor_user=self.user_app,
            actor_faculty=self.fac_app,
            actor_author_position=1,
            ingestion_mode="DISCOVERY",
        )
        self.assertEqual(res["publication_id"], str(pub.id))
        pub.refresh_from_db()

        # Curated fields preserved; blank publisher & keywords filled cleanly
        self.assertEqual(pub.title, "Curated Canonical Title")
        self.assertEqual(pub.abstract, "Curated abstract text.")
        self.assertEqual(pub.venue_name, "Curated Venue")
        self.assertEqual(pub.doi, "10.1000/curated.2025")
        self.assertEqual(pub.paper_url, "https://example.org/curated")
        self.assertEqual(pub.publisher, "IEEE")
        self.assertEqual(pub.keywords, ["distributed systems"])

        # Repeated import is idempotent and preserves association state
        res2 = ingest_publication_candidate(
            candidate={
                "title": "Curated Canonical Title",
                "doi": "10.1000/curated.2025",
                "publication_year": 2025,
                "authors": [{"name": "Dr. Approved Author", "author_position": 1}],
                "metadata_source": MetadataSource.OPENALEX,
            },
            actor_user=self.user_app,
            actor_faculty=self.fac_app,
            actor_author_position=1,
            ingestion_mode="DISCOVERY",
        )
        self.assertEqual(res2["publication_id"], str(pub.id))
        self.assertEqual(Publication.objects.count(), 1)

        # Conflicting normalized DOI on confirmed reuse is rejected
        with self.assertRaises(ValidationError):
            ingest_publication_candidate(
                candidate={
                    "title": "Curated Canonical Title",
                    "doi": "10.1000/DIFFERENT.2025",
                    "publication_year": 2025,
                    "authors": [{"name": "Dr. Approved Author", "author_position": 1}],
                    "metadata_source": MetadataSource.CROSSREF,
                },
                actor_user=self.user_app,
                actor_faculty=self.fac_app,
                confirmed_publication_id=pub.id,
                actor_author_position=1,
                ingestion_mode="DISCOVERY",
            )
