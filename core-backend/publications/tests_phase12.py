"""Phase 12 regression tests: rich public detail visibility and metadata preservation."""

from __future__ import annotations

from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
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
        self.assertEqual(res.data["metadata_source"], MetadataSource.MANUAL)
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

    def test_faculty_own_non_public_association_detail_restore_and_reapprove(self):
        pub_pend = Publication.objects.create(
            title="Pending Only Faculty Paper",
            doi="10.1000/p12.pending.2025",
            abstract="Detailed abstract for non-public paper.",
            publication_year=2025,
            publication_date="2025-04-15",
            venue_name="Journal of Testing",
            venue_type="JOURNAL",
            publisher="Test Publisher",
            keywords=["testing", "security"],
            paper_url="https://example.org/pending-paper",
            source_url="https://scholar.google.com/pending-paper",
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )
        PublicationAuthor.objects.create(
            publication=pub_pend,
            faculty=self.fac_pend,
            author_name="Dr. Pending Author",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        # Public detail is 404
        self.assertEqual(self.client.get(f"/api/v1/publications/{pub_pend.id}/").status_code, 404)

        # Unrelated faculty cannot view private association (404)
        self.client.force_authenticate(user=self.user_app)
        self.assertEqual(
            self.client.get(f"/api/v1/faculty/me/publications/{pub_pend.id}/").status_code,
            404,
        )

        # Associated faculty retrieves own pending association with complete publication detail
        self.client.force_authenticate(user=self.user_pend)
        own_res = self.client.get(f"/api/v1/faculty/me/publications/{pub_pend.id}/")
        self.assertEqual(own_res.status_code, 200)
        self.assertEqual(own_res.data["approval_status"], ApprovalStatus.PENDING)
        pub_data = own_res.data["publication"]
        self.assertEqual(pub_data["id"], str(pub_pend.id))
        self.assertEqual(pub_data["title"], "Pending Only Faculty Paper")
        self.assertEqual(pub_data["doi"], "10.1000/p12.pending.2025")
        self.assertEqual(pub_data["abstract"], "Detailed abstract for non-public paper.")
        self.assertEqual(pub_data["publication_year"], 2025)
        self.assertEqual(pub_data["publication_date"], "2025-04-15")
        self.assertEqual(pub_data["venue_name"], "Journal of Testing")
        self.assertEqual(pub_data["venue_type"], "JOURNAL")
        self.assertEqual(pub_data["publisher"], "Test Publisher")
        self.assertEqual(pub_data["keywords"], ["testing", "security"])
        self.assertEqual(pub_data["paper_url"], "https://example.org/pending-paper")
        self.assertEqual(pub_data["source_url"], "https://scholar.google.com/pending-paper")
        self.assertEqual(pub_data["metadata_source"], MetadataSource.GOOGLE_SCHOLAR)
        self.assertEqual(
            pub_data["authors"],
            [{"author_name": "Dr. Pending Author", "author_position": 1}],
        )
        self.assertEqual(pub_data["associated_faculty"], [])

        reject_res = self.client.post(f"/api/v1/publications/{pub_pend.id}/association/reject/")
        self.assertEqual(reject_res.status_code, 200)
        self.assertEqual(reject_res.data["action"], "REJECTED_AND_RELEASED")
        self.assertIsNone(reject_res.data["faculty_id"])

        # Re-link as APPROVED to test remove/restore detail lifecycle
        PublicationAuthor.objects.filter(publication=pub_pend, author_position=1).update(
            faculty=self.fac_pend, approval_status=ApprovalStatus.APPROVED, is_removed=False
        )

        # Remove last approved association -> public detail is 404, own detail still accessible & restorable
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{pub_pend.id}/association/remove/").status_code,
            200,
        )
        self.assertEqual(self.client.get(f"/api/v1/publications/{pub_pend.id}/").status_code, 404)
        own_rem = self.client.get(f"/api/v1/faculty/me/publications/{pub_pend.id}/")
        self.assertEqual(own_rem.status_code, 200)
        self.assertTrue(own_rem.data["is_removed"])
        restore_res = self.client.post(f"/api/v1/publications/{pub_pend.id}/association/restore/")
        self.assertEqual(restore_res.status_code, 200)
        self.assertFalse(restore_res.data["is_removed"])

    def test_super_admin_can_search_and_inspect_non_public_publications_only(self):
        super_admin = User.objects.create_user(
            email="p12.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        dept_admin = User.objects.create_user(
            email="p12.dadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_active,
        )
        hidden_pub = Publication.objects.create(
            title="Non-Public Merge Candidate",
            publication_year=2025,
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=hidden_pub,
            faculty=self.fac_pend,
            author_name="Dr. Pending Author",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )

        # Unauthenticated -> 401; FACULTY -> 403; DEPT_ADMIN -> 200 (department-scoped)
        self.assertEqual(self.client.get("/api/v1/publications/admin/").status_code, 401)
        self.client.force_authenticate(user=self.user_app)
        self.assertEqual(self.client.get("/api/v1/publications/admin/").status_code, 403)
        self.assertEqual(
            self.client.get(f"/api/v1/publications/admin/{hidden_pub.id}/").status_code,
            403,
        )
        self.client.force_authenticate(user=dept_admin)
        self.assertEqual(self.client.get("/api/v1/publications/admin/").status_code, 200)
        self.assertEqual(
            self.client.get(f"/api/v1/publications/admin/{hidden_pub.id}/").status_code,
            200,
        )

        # SUPER_ADMIN can search and inspect non-public canonical publication via ?q=, ?department=, and ?faculty=
        self.client.force_authenticate(user=super_admin)
        list_res = self.client.get("/api/v1/publications/admin/?q=Merge Candidate")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual([item["id"] for item in list_res.data["results"]], [str(hidden_pub.id)])

        dept_code_res = self.client.get("/api/v1/publications/admin/?department=CE")
        self.assertEqual(dept_code_res.status_code, 200)
        self.assertIn(str(hidden_pub.id), [item["id"] for item in dept_code_res.data["results"]])

        dept_uuid_res = self.client.get(f"/api/v1/publications/admin/?department={self.dept_active.id}")
        self.assertEqual(dept_uuid_res.status_code, 200)
        self.assertIn(str(hidden_pub.id), [item["id"] for item in dept_uuid_res.data["results"]])

        fac_res = self.client.get(f"/api/v1/publications/admin/?faculty={self.fac_pend.id}")
        self.assertEqual(fac_res.status_code, 200)
        self.assertEqual([item["id"] for item in fac_res.data["results"]], [str(hidden_pub.id)])

        # Public repository still excludes the non-public publication for ?q=, ?department=, and ?faculty=
        self.client.force_authenticate(user=None)
        for pub_url in (
            "/api/v1/publications/?q=Merge Candidate",
            "/api/v1/publications/?department=CE",
            f"/api/v1/publications/?faculty={self.fac_pend.id}",
        ):
            pub_res = self.client.get(pub_url)
            self.assertEqual(pub_res.status_code, 200)
            self.assertNotIn(str(hidden_pub.id), [item["id"] for item in pub_res.data["results"]])

        self.client.force_authenticate(user=super_admin)
        detail_res = self.client.get(f"/api/v1/publications/admin/{hidden_pub.id}/")
        self.assertEqual(detail_res.status_code, 200)
        self.assertEqual(detail_res.data["id"], str(hidden_pub.id))
        self.assertEqual(detail_res.data["metadata_source"], MetadataSource.OPENALEX)

    def test_public_publication_list_avoids_n_plus_one_queries(self):
        for idx in range(5):
            p = Publication.objects.create(title=f"Prefetch Paper {idx}", publication_year=2025)
            PublicationAuthor.objects.create(
                publication=p,
                faculty=self.fac_app,
                author_name="Dr. Approved Author",
                author_position=1,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )

        with CaptureQueriesContext(connection) as ctx:
            res = self.client.get("/api/v1/publications/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.data["results"]), 5)
        # Constant query count (count + publications + prefetched authors with select_related)
        self.assertLessEqual(len(ctx), 5)

    def test_removed_association_rejects_approve_and_reject_until_restored(self):
        pub_pend = Publication.objects.create(title="Removed Pending Paper", publication_year=2025)
        link_pend = PublicationAuthor.objects.create(
            publication=pub_pend,
            faculty=self.fac_pend,
            author_name="Dr. Pending Author",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=True,
        )
        pub_rej = Publication.objects.create(title="Removed Rejected Paper", publication_year=2025)
        link_rej = PublicationAuthor.objects.create(
            publication=pub_rej,
            faculty=self.fac_pend,
            author_name="Dr. Pending Author",
            author_position=1,
            approval_status=ApprovalStatus.REJECTED,
            is_removed=True,
        )

        # Unrelated faculty cannot restore, approve, or reject
        self.client.force_authenticate(user=self.user_app)
        for action in ("restore", "approve", "reject"):
            self.assertEqual(
                self.client.post(f"/api/v1/publications/{pub_pend.id}/association/{action}/").status_code,
                404,
            )

        # Owner cannot approve or reject while is_removed=True
        self.client.force_authenticate(user=self.user_pend)
        app_blocked = self.client.post(f"/api/v1/publications/{pub_pend.id}/association/approve/")
        self.assertEqual(app_blocked.status_code, 400)
        rej_blocked = self.client.post(f"/api/v1/publications/{pub_pend.id}/association/reject/")
        self.assertEqual(rej_blocked.status_code, 400)
        link_pend.refresh_from_db()
        self.assertEqual(link_pend.approval_status, ApprovalStatus.PENDING)
        self.assertTrue(link_pend.is_removed)

        app_rej_blocked = self.client.post(f"/api/v1/publications/{pub_rej.id}/association/approve/")
        self.assertEqual(app_rej_blocked.status_code, 400)
        link_rej.refresh_from_db()
        self.assertEqual(link_rej.approval_status, ApprovalStatus.REJECTED)
        self.assertTrue(link_rej.is_removed)

        # After owner restores, normal reject and approve work
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{pub_pend.id}/association/restore/").status_code,
            200,
        )
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{pub_pend.id}/association/reject/").status_code,
            200,
        )
        link_pend.refresh_from_db()
        self.assertIsNone(link_pend.faculty_id)
        self.assertIsNone(link_pend.approval_status)
        self.assertFalse(link_pend.is_removed)
        self.assertEqual(
            link_pend.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_pend.id), "action": "REJECTED"}],
        )

        self.assertEqual(
            self.client.post(f"/api/v1/publications/{pub_rej.id}/association/restore/").status_code,
            200,
        )
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{pub_rej.id}/association/approve/").status_code,
            200,
        )
        link_rej.refresh_from_db()
        self.assertEqual(link_rej.approval_status, ApprovalStatus.APPROVED)
        self.assertFalse(link_rej.is_removed)
