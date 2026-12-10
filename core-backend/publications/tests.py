"""Tests for Module 1 alignment: normalization, backfill, GOOGLE_SCHOLAR, and visibility."""

from importlib import import_module
from unittest.mock import patch

from django.apps import apps
from django.db import IntegrityError, connection, transaction
from django.db.migrations.loader import MigrationLoader
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor
from publications.services import normalize_doi, normalize_title


class PublicationV21AlignmentTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="fac.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.faculty_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Dr. Faculty A",
            designation="Professor",
        )

    def test_doi_normalization_preserves_raw_and_enforces_partial_unique(self):
        self.assertEqual(normalize_doi("https://doi.org/10.1109/ACCESS.2025.01"), "10.1109/access.2025.01")
        self.assertEqual(normalize_doi("doi: 10.1000/XYZ "), "10.1000/xyz")

        raw = "https://doi.org/10.1109/ACCESS.2025.01"
        p1 = Publication.objects.create(
            title="Paper With DOI",
            doi=raw,
            publication_year=2025,
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )
        self.assertEqual(p1.doi, raw)
        self.assertEqual(p1.normalized_doi, "10.1109/access.2025.01")

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Publication.objects.create(
                    title="Duplicate Normalized DOI",
                    doi="doi:10.1109/access.2025.01",
                    publication_year=2025,
                )

        # Multiple NULL normalized_doi records are allowed
        p2 = Publication.objects.create(title="No DOI One", doi=None, publication_year=2024)
        p3 = Publication.objects.create(title="No DOI Two", doi="", publication_year=2024)
        self.assertIsNone(p2.normalized_doi)
        self.assertIsNone(p3.normalized_doi)

    def test_title_normalization_and_queryset_bulk_updates(self):
        self.assertEqual(
            normalize_title("  Résumé: Deep-Learning &   AI—2025! "),
            "resume deep learning ai 2025",
        )

        pub = Publication.objects.create(title="Initial Title!", publication_year=2024)
        self.assertEqual(pub.normalized_title, "initial title")

        # QuerySet.update() must also normalize title and doi
        Publication.objects.filter(pk=pub.pk).update(
            title="Updated:   Graph-Networks?",
            doi="HTTPS://DX.DOI.ORG/10.5555/TEST.1",
        )
        pub.refresh_from_db()
        self.assertEqual(pub.title, "Updated:   Graph-Networks?")
        self.assertEqual(pub.normalized_title, "updated graph networks")
        self.assertEqual(pub.normalized_doi, "10.5555/test.1")

        # bulk_create() and bulk_update() must normalize fields
        bulk_pub = Publication(title="Bulk   Paper — v1", doi="doi:10.5555/BULK.1", publication_year=2025)
        Publication.objects.bulk_create([bulk_pub])
        bulk_pub.refresh_from_db()
        self.assertEqual(bulk_pub.normalized_title, "bulk paper v1")
        self.assertEqual(bulk_pub.normalized_doi, "10.5555/bulk.1")

        bulk_pub.title = "Bulk Paper — v2!"
        Publication.objects.bulk_update([bulk_pub], ["title"])
        bulk_pub.refresh_from_db()
        self.assertEqual(bulk_pub.normalized_title, "bulk paper v2")

        # Direct overwrite of normalized_title or normalized_doi without raw field is blocked
        with self.assertRaises(ValueError):
            Publication.objects.filter(pk=pub.pk).update(normalized_title="tampered")
        with self.assertRaises(ValueError):
            Publication.objects.filter(pk=pub.pk).update(normalized_doi="10.9999/tampered")

    def test_google_scholar_choice_and_backfill_helper(self):
        pub = Publication.objects.create(
            title="Scholar Discovered Work",
            publication_year=2025,
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )
        self.assertEqual(pub.metadata_source, "GOOGLE_SCHOLAR")

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Publication.objects.create(
                    title="Legacy Scholar Choice",
                    publication_year=2025,
                    metadata_source="SCHOLAR",
                )

        mig = import_module("publications.migrations.0003_publication_normalization_and_google_scholar")
        # Run backfill against historical migration StateApps (matching Django's RunPython runner)
        historical_apps = MigrationLoader(connection).project_state(
            ("publications", "0003_publication_normalization_and_google_scholar")
        ).apps
        mig.backfill_and_check_duplicates(historical_apps, None)

    def test_publication_author_visibility_and_removal_preservation(self):
        pub = Publication.objects.create(title="Central Shared Paper", publication_year=2025)
        pa = PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.faculty_a,
            author_name="Dr. Faculty A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
        )
        self.assertFalse(pa.is_publicly_visible)

        pa.approval_status = ApprovalStatus.APPROVED
        pa.save()
        self.assertTrue(pa.is_publicly_visible)

        pa.is_removed = True
        pa.save()
        self.assertFalse(pa.is_publicly_visible)

        # Row and central publication remain preserved
        self.assertTrue(Publication.objects.filter(pk=pub.pk).exists())
        self.assertTrue(PublicationAuthor.objects.filter(pk=pa.pk, is_removed=True).exists())


class Module4PublicationAndAssociationAPITests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_admin = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )

        self.user_a = User.objects.create_user(email="fac.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_b = User.objects.create_user(email="fac.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_c = User.objects.create_user(email="fac.c@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_d = User.objects.create_user(email="fac.d@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)

        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept_ce, full_name="Dr. A", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept_ce, full_name="Dr. B", designation="Associate Professor"
        )
        self.fac_c = FacultyProfile.objects.create(
            user=self.user_c, department=self.dept_ce, full_name="Dr. C", designation="Assistant Professor"
        )
        self.fac_d = FacultyProfile.objects.create(
            user=self.user_d, department=self.dept_ce, full_name="Dr. D", designation="Assistant Professor"
        )

        self.pub_older = Publication.objects.create(
            title="Earlier Paper",
            doi="https://doi.org/10.1000/OLDER.1",
            publication_year=2023,
            paper_url="https://example.org/older",
            source_url="https://scholar.google.com/older",
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )
        self.pub = Publication.objects.create(
            title="Multi-Author Systems Study",
            doi="https://doi.org/10.1109/SHARED.2025.1",
            abstract="Initial abstract",
            publication_year=2025,
            venue_name="IEEE Access",
            venue_type="JOURNAL",
            publisher="IEEE",
            paper_url="https://ieeexplore.ieee.org/document/1",
            source_url="https://scholar.google.com/citations?view_op=view_citation",
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )

        # Ordered authors: 1=A, 2=External, 3=B, 4=C
        self.link_a = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_a,
            author_name="Dr. A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
        )
        self.link_ext = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="External Collaborator",
            author_position=2,
            approval_status=None,
        )
        self.link_b = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_b,
            author_name="Dr. B",
            author_position=3,
            approval_status=ApprovalStatus.PENDING,
        )
        self.link_c = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_c,
            author_name="Dr. C",
            author_position=4,
            approval_status=ApprovalStatus.PENDING,
        )
        self.client = APIClient()

    def test_public_repository_ordering_and_author_privacy(self):
        res = self.client.get("/api/v1/publications/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            [item["id"] for item in res.data["results"]],
            [str(self.pub.id), str(self.pub_older.id)],
        )

        detail = self.client.get(f"/api/v1/publications/{self.pub.id}/")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.data["paper_url"], "https://ieeexplore.ieee.org/document/1")
        self.assertEqual(
            detail.data["source_url"],
            "https://scholar.google.com/citations?view_op=view_citation",
        )
        self.assertNotIn("metadata_source", detail.data)
        authors = detail.data["authors"]
        self.assertEqual([a["author_position"] for a in authors], [1, 2, 3, 4])
        self.assertEqual([a["author_name"] for a in authors], ["Dr. A", "External Collaborator", "Dr. B", "Dr. C"])
        for author in authors:
            self.assertEqual(set(author.keys()), {"author_name", "author_position"})

    def test_coauthor_independence_and_state_transitions(self):
        # A approves
        self.client.force_authenticate(user=self.user_a)
        res_a = self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/")
        self.assertEqual(res_a.status_code, 200)
        self.assertEqual(res_a.data["approval_status"], ApprovalStatus.APPROVED)

        # B rejects
        self.client.force_authenticate(user=self.user_b)
        res_b = self.client.post(f"/api/v1/publications/{self.pub.id}/association/reject/")
        self.assertEqual(res_b.status_code, 200)
        self.assertEqual(res_b.data["approval_status"], ApprovalStatus.REJECTED)

        # C approves then removes
        self.client.force_authenticate(user=self.user_c)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/").status_code, 200)
        res_c_rem = self.client.post(f"/api/v1/publications/{self.pub.id}/association/remove/")
        self.assertEqual(res_c_rem.status_code, 200)
        self.assertTrue(res_c_rem.data["is_removed"])

        # Public visibility: visible ONLY on A's profile (detail & /publications/)
        anon = APIClient()
        self.assertEqual(
            [p["id"] for p in anon.get(f"/api/v1/faculty/{self.fac_a.id}/").data["publications"]],
            [str(self.pub.id)],
        )
        self.assertEqual(
            [p["id"] for p in anon.get(f"/api/v1/faculty/{self.fac_a.id}/publications/").data["results"]],
            [str(self.pub.id)],
        )
        self.assertEqual(anon.get(f"/api/v1/faculty/{self.fac_b.id}/").data["publications"], [])
        self.assertEqual(anon.get(f"/api/v1/faculty/{self.fac_b.id}/publications/").data["results"], [])
        self.assertEqual(anon.get(f"/api/v1/faculty/{self.fac_c.id}/").data["publications"], [])
        self.assertEqual(anon.get(f"/api/v1/faculty/{self.fac_c.id}/publications/").data["results"], [])

        # B can later approve their REJECTED association -> becomes visible on B's profile
        self.client.force_authenticate(user=self.user_b)
        res_b_reapprove = self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/")
        self.assertEqual(res_b_reapprove.status_code, 200)
        self.assertEqual(
            [p["id"] for p in anon.get(f"/api/v1/faculty/{self.fac_b.id}/publications/").data["results"]],
            [str(self.pub.id)],
        )

        # Cannot reject an already APPROVED association -> 400
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{self.pub.id}/association/reject/").status_code,
            400,
        )

        # C can restore their removed association -> becomes visible on C's profile
        self.client.force_authenticate(user=self.user_c)
        res_c_restore = self.client.post(f"/api/v1/publications/{self.pub.id}/association/restore/")
        self.assertEqual(res_c_restore.status_code, 200)
        self.assertFalse(res_c_restore.data["is_removed"])
        self.assertEqual(
            [p["id"] for p in anon.get(f"/api/v1/faculty/{self.fac_c.id}/publications/").data["results"]],
            [str(self.pub.id)],
        )

        # Central publication & all 4 author rows remain intact
        self.assertEqual(PublicationAuthor.objects.filter(publication=self.pub).count(), 4)

    def test_faculty_me_publications_and_association_authorization(self):
        # Unauthenticated -> 401
        self.assertEqual(self.client.get("/api/v1/faculty/me/publications/").status_code, 401)
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/").status_code,
            401,
        )

        # Non-faculty (DEPT_ADMIN) -> 403
        self.client.force_authenticate(user=self.dept_admin)
        self.assertEqual(self.client.get("/api/v1/faculty/me/publications/").status_code, 403)
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/").status_code,
            403,
        )

        # Faculty D has no association with self.pub -> 404 on action, empty list on /me/publications/
        self.client.force_authenticate(user=self.user_d)
        self.assertEqual(self.client.get("/api/v1/faculty/me/publications/").data["results"], [])
        self.assertEqual(
            self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/").status_code,
            404,
        )

        # Faculty B sees PENDING, APPROVED, and REJECTED associations in /me/publications/
        self.client.force_authenticate(user=self.user_b)
        self.link_b.approval_status = ApprovalStatus.REJECTED
        self.link_b.save()
        me_pubs = self.client.get("/api/v1/faculty/me/publications/")
        self.assertEqual(me_pubs.status_code, 200)
        self.assertEqual(me_pubs.data["count"], 1)
        self.assertEqual(me_pubs.data["results"][0]["approval_status"], ApprovalStatus.REJECTED)
        self.assertEqual(me_pubs.data["results"][0]["publication"]["id"], str(self.pub.id))

    def test_shared_metadata_editing_permissions_normalization_and_no_delete(self):
        # Unassociated Faculty D -> 403
        self.client.force_authenticate(user=self.user_d)
        self.assertEqual(
            self.client.patch(f"/api/v1/publications/{self.pub.id}/", {"title": "Hijacked"}, format="json").status_code,
            403,
        )

        # Associated Faculty B (even while PENDING or REJECTED or removed) can edit shared metadata
        self.link_b.approval_status = ApprovalStatus.REJECTED
        self.link_b.is_removed = True
        self.link_b.save()
        self.client.force_authenticate(user=self.user_b)

        # Disallowed protected fields -> 400 with zero DB changes
        bad_patch = self.client.patch(
            f"/api/v1/publications/{self.pub.id}/",
            {"title": "Should Not Apply", "metadata_source": "MANUAL"},
            format="json",
        )
        self.assertEqual(bad_patch.status_code, 400)
        self.pub.refresh_from_db()
        self.assertEqual(self.pub.title, "Multi-Author Systems Study")

        # Duplicate normalized DOI -> 400
        dup_doi_patch = self.client.patch(
            f"/api/v1/publications/{self.pub.id}/",
            {"doi": "doi:10.1000/older.1"},
            format="json",
        )
        self.assertEqual(dup_doi_patch.status_code, 400)

        # Valid partial edit updates central row, normalizes title/doi, sets last_updated_by
        ok_patch = self.client.patch(
            f"/api/v1/publications/{self.pub.id}/",
            {"title": "Multi-Author Systems Study — Revised!", "doi": "doi:10.1109/SHARED.2025.99"},
            format="json",
        )
        self.assertEqual(ok_patch.status_code, 200)
        self.pub.refresh_from_db()
        self.assertEqual(self.pub.title, "Multi-Author Systems Study — Revised!")
        self.assertEqual(self.pub.normalized_title, "multi author systems study revised")
        self.assertEqual(self.pub.normalized_doi, "10.1109/shared.2025.99")
        self.assertEqual(self.pub.abstract, "Initial abstract")  # untouched field preserved
        self.assertEqual(self.pub.last_updated_by_id, self.user_b.id)

        # Reflects across co-author A's association & public profile
        self.link_a.approval_status = ApprovalStatus.APPROVED
        self.link_a.save()
        a_pub = self.client.get(f"/api/v1/faculty/{self.fac_a.id}/publications/").data["results"][0]
        self.assertEqual(a_pub["title"], "Multi-Author Systems Study — Revised!")

        # DELETE central publication disallowed -> 405 Method Not Allowed
        self.assertEqual(self.client.delete(f"/api/v1/publications/{self.pub.id}/").status_code, 405)
        self.assertTrue(Publication.objects.filter(pk=self.pub.id).exists())

    def test_publication_year_validation_normalized_protection_and_db_collision(self):
        self.client.force_authenticate(user=self.user_a)

        # Invalid years rejected (0, negative, non-int); year 1 and modern year accepted
        for bad_year in (0, -5, "abc"):
            res = self.client.patch(
                f"/api/v1/publications/{self.pub.id}/",
                {"publication_year": bad_year},
                format="json",
            )
            self.assertEqual(res.status_code, 400)

        self.assertEqual(
            self.client.patch(
                f"/api/v1/publications/{self.pub.id}/",
                {"publication_year": 1},
                format="json",
            ).status_code,
            200,
        )
        self.assertEqual(
            self.client.patch(
                f"/api/v1/publications/{self.pub.id}/",
                {"publication_year": 2025},
                format="json",
            ).status_code,
            200,
        )

        # API clients cannot write normalized_title or normalized_doi directly
        for payload in (
            {"normalized_title": "spoofed"},
            {"normalized_doi": "10.9999/spoofed"},
        ):
            self.assertEqual(
                self.client.patch(f"/api/v1/publications/{self.pub.id}/", payload, format="json").status_code,
                400,
            )

        # Concurrent DB normalized_doi collision -> 400; unrelated IntegrityError -> re-raised
        with patch(
            "publications.serializers.PublicationMetadataUpdateSerializer.save",
            side_effect=IntegrityError('duplicate key value violates unique constraint "uq_publication_normalized_doi"'),
        ):
            col_res = self.client.patch(
                f"/api/v1/publications/{self.pub.id}/",
                {"doi": "10.9999/RACE.1"},
                format="json",
            )
            self.assertEqual(col_res.status_code, 400)
            self.assertIn("doi", col_res.data)

        with patch(
            "publications.serializers.PublicationMetadataUpdateSerializer.save",
            side_effect=IntegrityError("unrelated check constraint failure"),
        ):
            with self.assertRaises(IntegrityError):
                self.client.patch(
                    f"/api/v1/publications/{self.pub.id}/",
                    {"title": "Unrelated DB Error"},
                    format="json",
                )

