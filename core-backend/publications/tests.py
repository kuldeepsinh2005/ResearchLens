"""Tests for Module 1 alignment: normalization, backfill, GOOGLE_SCHOLAR, and visibility."""

from importlib import import_module
from unittest.mock import MagicMock, patch

import httpx

from django.apps import apps
from django.db import IntegrityError, connection, connections, transaction
from django.db.migrations.loader import MigrationLoader
from django.test import TestCase, TransactionTestCase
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
        # Approve one association on self.pub and add an approved association on self.pub_older
        # so both satisfy the public repository visibility rule.
        self.link_a.approval_status = ApprovalStatus.APPROVED
        self.link_a.save(update_fields=["approval_status"])
        PublicationAuthor.objects.create(
            publication=self.pub_older,
            faculty=self.fac_a,
            author_name="Dr. A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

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
        self.assertEqual(detail.data["metadata_source"], MetadataSource.GOOGLE_SCHOLAR)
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

        # B rejects pending attribution -> releases position and clears faculty link
        self.client.force_authenticate(user=self.user_b)
        res_b = self.client.post(f"/api/v1/publications/{self.pub.id}/association/reject/")
        self.assertEqual(res_b.status_code, 200)
        self.assertEqual(res_b.data["action"], "REJECTED_AND_RELEASED")
        self.assertIsNone(res_b.data["approval_status"])
        self.assertIsNone(res_b.data["faculty_id"])
        self.link_b.refresh_from_db()
        self.assertIsNone(self.link_b.faculty_id)
        self.assertIsNone(self.link_b.approval_status)

        # C approves then removes (hides)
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

        # A cannot reject an already APPROVED association -> 400
        self.client.force_authenticate(user=self.user_a)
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

        # Department Admin for the publication's department can ALSO edit shared canonical metadata
        self.client.force_authenticate(user=self.dept_admin)
        admin_patch = self.client.patch(
            f"/api/v1/publications/{self.pub.id}/",
            {"publisher": "IEEE"},
            format="json",
        )
        self.assertEqual(admin_patch.status_code, 200)
        self.pub.refresh_from_db()
        self.assertEqual(self.pub.publisher, "IEEE")
        self.assertEqual(self.pub.last_updated_by_id, self.dept_admin.id)

        # Reflects across co-author A's association & public profile
        self.link_a.approval_status = ApprovalStatus.APPROVED
        self.link_a.save()
        a_pub = self.client.get(f"/api/v1/faculty/{self.fac_a.id}/publications/").data["results"][0]
        self.assertEqual(a_pub["title"], "Multi-Author Systems Study — Revised!")

        # DELETE central publication disallowed -> 405 Method Not Allowed
        self.assertEqual(self.client.delete(f"/api/v1/publications/{self.pub.id}/").status_code, 405)
        self.assertTrue(Publication.objects.filter(pk=self.pub.id).exists())

    def test_publication_year_validation_normalized_protection_and_db_collision(self):
        self.client.force_authenticate(user=self.dept_admin)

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

        # Concurrent DB normalized_doi collision -> 400; missing/unrelated IntegrityError -> re-raised
        class _FakePgError(Exception):
            pass

        pg_cause = _FakePgError("duplicate key value")
        pg_cause.diag = MagicMock(constraint_name="uq_publication_normalized_doi")
        doi_exc = IntegrityError("duplicate key value")
        doi_exc.__cause__ = pg_cause

        with patch(
            "publications.serializers.PublicationMetadataUpdateSerializer.save",
            side_effect=doi_exc,
        ):
            col_res = self.client.patch(
                f"/api/v1/publications/{self.pub.id}/",
                {"doi": "10.9999/RACE.1"},
                format="json",
            )
            self.assertEqual(col_res.status_code, 400)
            self.assertIn("doi", col_res.data)

        # Missing constraint_name (even if message contains constraint text) -> re-raised
        with patch(
            "publications.serializers.PublicationMetadataUpdateSerializer.save",
            side_effect=IntegrityError('mentions "uq_publication_normalized_doi"'),
        ):
            with self.assertRaises(IntegrityError):
                self.client.patch(
                    f"/api/v1/publications/{self.pub.id}/",
                    {"title": "Missing Constraint Name Error"},
                    format="json",
                )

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


class MetadataEnrichmentApiTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.faculty_user = User.objects.create_user(
            email="enrich.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.faculty_profile = FacultyProfile.objects.create(
            user=self.faculty_user,
            department=self.dept,
            full_name="Dr. Enrich Faculty",
            designation="Professor",
        )
        self.admin_user = User.objects.create_user(
            email="enrich.admin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.client = APIClient()

    def test_enrichment_permissions_and_blank_validation(self):
        # Unauthenticated -> 401
        res = self.client.post("/api/v1/publications/enrichment/search/", {"doi": "10.1000/1"}, format="json")
        self.assertEqual(res.status_code, 401)

        # DEPT_ADMIN -> 403
        self.client.force_authenticate(user=self.admin_user)
        res = self.client.post("/api/v1/publications/enrichment/search/", {"doi": "10.1000/1"}, format="json")
        self.assertEqual(res.status_code, 403)

        # FACULTY with blank inputs -> 400
        self.client.force_authenticate(user=self.faculty_user)
        for bad_payload in ({}, {"doi": "   ", "query": ""}, {"doi": None, "query": "   "}):
            res = self.client.post("/api/v1/publications/enrichment/search/", bad_payload, format="json")
            self.assertEqual(res.status_code, 400)

    def test_enrichment_doi_success_no_db_writes(self):
        crossref_payload = {
            "message": {
                "title": ["Deep Learning for Code"],
                "DOI": "10.1145/123456",
                "abstract": "<jats:p>A novel approach.</jats:p>",
                "published-print": {"date-parts": [[2024, 5, 10]]},
                "container-title": ["IEEE TSE"],
                "type": "journal-article",
                "publisher": "IEEE",
                "subject": ["Software Engineering"],
                "URL": "https://ieeexplore.ieee.org/document/123456",
                "author": [
                    {"given": "Enrich", "family": "Faculty"},
                    {"given": "Jane", "family": "Doe"},
                ],
            }
        }
        openalex_payload = {
            "id": "https://openalex.org/W99999",
            "title": "Deep Learning for Code",
            "doi": "https://doi.org/10.1145/123456",
            "abstract_inverted_index": {"A": [0], "novel": [1], "approach.": [2]},
            "publication_year": 2024,
            "publication_date": "2024-05-10",
            "type": "article",
            "primary_location": {
                "landing_page_url": "https://dl.acm.org/doi/10.1145/123456",
                "source": {"display_name": "IEEE TSE", "host_organization_name": "IEEE"},
            },
            "topics": [{"display_name": "Machine Learning"}],
            "authorships": [
                {"author": {"display_name": "Enrich Faculty"}},
                {"author": {"display_name": "Jane Doe"}},
            ],
        }

        def fake_get(url, params=None):
            resp = MagicMock()
            if "crossref.org" in url:
                resp.status_code = 200
                resp.json.return_value = crossref_payload
            else:
                resp.status_code = 200
                resp.json.return_value = openalex_payload
            return resp

        fake_client = MagicMock()
        fake_client.get.side_effect = fake_get
        fake_cm = MagicMock()
        fake_cm.__enter__.return_value = fake_client
        fake_cm.__exit__.return_value = False

        self.client.force_authenticate(user=self.faculty_user)
        with patch("publications.providers.httpx.Client", return_value=fake_cm):
            res = self.client.post(
                "/api/v1/publications/enrichment/search/",
                {"doi": "https://doi.org/10.1145/123456", "query": "fallback query"},
                format="json",
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["search_mode"], "doi")
        self.assertEqual(res.data["warnings"], [])
        self.assertEqual(len(res.data["candidates"]), 2)

        cr = res.data["candidates"][0]
        self.assertEqual(cr["metadata_source"], MetadataSource.CROSSREF)
        self.assertEqual(cr["abstract"], "A novel approach.")
        self.assertEqual(cr["paper_url"], "https://ieeexplore.ieee.org/document/123456")
        self.assertIn("api.crossref.org/works/", cr["source_url"])
        self.assertEqual(len(cr["authors"]), 2)

        oa = res.data["candidates"][1]
        self.assertEqual(oa["metadata_source"], MetadataSource.OPENALEX)
        self.assertEqual(oa["abstract"], "A novel approach.")
        self.assertEqual(oa["paper_url"], "https://dl.acm.org/doi/10.1145/123456")
        self.assertEqual(oa["source_url"], "https://openalex.org/W99999")
        self.assertEqual(Publication.objects.count(), 0)

    def test_enrichment_partial_provider_failure_graceful(self):
        openalex_payload = {
            "results": [
                {
                    "id": "https://openalex.org/W111",
                    "title": "Query Match Paper",
                    "publication_year": 2023,
                    "authorships": [{"author": {"display_name": "Author One"}}],
                }
            ]
        }

        def fake_get(url, params=None):
            if "crossref.org" in url:
                raise httpx.TimeoutException("timed out")
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = openalex_payload
            return resp

        fake_client = MagicMock()
        fake_client.get.side_effect = fake_get
        fake_cm = MagicMock()
        fake_cm.__enter__.return_value = fake_client
        fake_cm.__exit__.return_value = False

        self.client.force_authenticate(user=self.faculty_user)
        with patch("publications.providers.httpx.Client", return_value=fake_cm):
            res = self.client.post(
                "/api/v1/publications/enrichment/search/",
                {"query": "Query Match Paper"},
                format="json",
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["search_mode"], "query")
        self.assertEqual(len(res.data["candidates"]), 1)
        self.assertEqual(res.data["candidates"][0]["metadata_source"], MetadataSource.OPENALEX)
        self.assertEqual(len(res.data["warnings"]), 1)
        self.assertEqual(res.data["warnings"][0]["provider"], MetadataSource.CROSSREF)


class ManualPublicationSubmissionTests(TestCase):
    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="sub.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Dr. Submitter A",
            designation="Professor",
        )
        self.user_b = User.objects.create_user(
            email="sub.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b,
            department=self.dept,
            full_name="Dr. CoAuthor B",
            designation="Associate Professor",
        )
        self.user_no_profile = User.objects.create_user(
            email="noprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.admin_user = User.objects.create_user(
            email="sub.admin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.client = APIClient()

    def test_manual_submit_permissions_and_missing_profile(self):
        res = self.client.post("/api/v1/publications/manual-submit/", {}, format="json")
        self.assertEqual(res.status_code, 401)

        self.client.force_authenticate(user=self.admin_user)
        res = self.client.post("/api/v1/publications/manual-submit/", {}, format="json")
        self.assertEqual(res.status_code, 403)

        self.client.force_authenticate(user=self.user_no_profile)
        res = self.client.post("/api/v1/publications/manual-submit/", {}, format="json")
        self.assertEqual(res.status_code, 404)

    def test_workflow_b_create_and_duplicate_detection(self):
        self.client.force_authenticate(user=self.user_a)
        payload = {
            "title": "Manual Paper Alpha",
            "doi": "https://doi.org/10.5555/ALPHA.1",
            "publication_year": 2025,
            "venue_name": "ICSE",
            "venue_type": "CONFERENCE",
            "authors": [
                {
                    "author_name": "Dr. Submitter A",
                    "author_position": 1,
                    "faculty_profile_id": str(self.fac_a.id),
                },
                {
                    "author_name": "Dr. CoAuthor B",
                    "author_position": 2,
                    "faculty_profile_id": str(self.fac_b.id),
                },
                {
                    "author_name": "External Collaborator",
                    "author_position": 3,
                },
            ],
        }
        res = self.client.post("/api/v1/publications/manual-submit/", payload, format="json")
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.data["approval_status"], ApprovalStatus.APPROVED)
        self.assertFalse(res.data["is_removed"])
        self.assertTrue(res.data["is_publicly_visible"])

        pub_id = res.data["publication"]["id"]
        pub = Publication.objects.get(pk=pub_id)
        self.assertEqual(pub.last_updated_by_id, self.user_a.id)
        self.assertEqual(pub.normalized_doi, "10.5555/alpha.1")

        # Co-author B must be PENDING, external author must have faculty=None & approval_status=None
        assoc_b = PublicationAuthor.objects.get(publication=pub, faculty=self.fac_b)
        self.assertEqual(assoc_b.approval_status, ApprovalStatus.PENDING)
        ext = PublicationAuthor.objects.get(publication=pub, author_position=3)
        self.assertIsNone(ext.faculty)
        self.assertIsNone(ext.approval_status)

        # Duplicate DOI rejected with 400 + existing_publication_id
        dup_doi_res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Different Title Same DOI",
                "doi": "doi:10.5555/alpha.1",
                "publication_year": 2025,
                "authors": [
                    {
                        "author_name": "Dr. Submitter A",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(dup_doi_res.status_code, 400)
        self.assertEqual(str(dup_doi_res.data["existing_publication_id"]), str(pub.id))

        # Duplicate normalized title + year (no DOI) is now allowed to create a separate
        # publication record for subsequent Super Admin duplicate review.
        dup_title_res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "  manual   paper alpha! ",
                "publication_year": 2025,
                "authors": [
                    {
                        "author_name": "Dr. Submitter A",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(dup_title_res.status_code, 201)
        self.assertNotEqual(str(dup_title_res.data["publication"]["id"]), str(pub.id))

    def test_workflow_b_author_validation_and_integrity_error(self):
        self.client.force_authenticate(user=self.user_a)

        # Submitter missing from authors -> 400
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "No Submitter",
                "publication_year": 2024,
                "authors": [
                    {
                        "author_name": "Dr. CoAuthor B",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_b.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res.status_code, 400)

        # Gap in positions -> 400
        res_gap = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Gap Positions",
                "publication_year": 2024,
                "authors": [
                    {
                        "author_name": "Dr. Submitter A",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    },
                    {"author_name": "Ext", "author_position": 3},
                ],
            },
            format="json",
        )
        self.assertEqual(res_gap.status_code, 400)

        # Concurrent uq_publication_normalized_doi collision -> 400
        class _FakePgError(Exception):
            pass

        pg_cause = _FakePgError("duplicate key value")
        pg_cause.diag = MagicMock(constraint_name="uq_publication_normalized_doi")
        doi_exc = IntegrityError("duplicate key value")
        doi_exc.__cause__ = pg_cause

        with patch(
            "publications.models.Publication.objects.create",
            side_effect=doi_exc,
        ):
            res_col = self.client.post(
                "/api/v1/publications/manual-submit/",
                {
                    "title": "Race Paper",
                    "doi": "10.9999/race-doi",
                    "publication_year": 2024,
                    "authors": [
                        {
                            "author_name": "Dr. Submitter A",
                            "author_position": 1,
                            "faculty_profile_id": str(self.fac_a.id),
                        }
                    ],
                },
                format="json",
            )
            self.assertEqual(res_col.status_code, 400)
            self.assertIn("doi", res_col.data)

        # Missing constraint_name (even if message contains constraint text) -> re-raised
        no_diag_exc = IntegrityError('mentions "uq_publication_normalized_doi" in message')
        with patch(
            "publications.models.Publication.objects.create",
            side_effect=no_diag_exc,
        ):
            with self.assertRaises(IntegrityError):
                self.client.post(
                    "/api/v1/publications/manual-submit/",
                    {
                        "title": "Unidentified IntegrityError",
                        "doi": "10.9999/unidentified",
                        "publication_year": 2024,
                        "authors": [
                            {
                                "author_name": "Dr. Submitter A",
                                "author_position": 1,
                                "faculty_profile_id": str(self.fac_a.id),
                            }
                        ],
                    },
                    format="json",
                )

        # Unrecognized constraint_name -> re-raised
        other_cause = _FakePgError("other constraint failed")
        other_cause.diag = MagicMock(constraint_name="some_other_constraint")
        other_exc = IntegrityError("other constraint failed")
        other_exc.__cause__ = other_cause
        with patch(
            "publications.models.Publication.objects.create",
            side_effect=other_exc,
        ):
            with self.assertRaises(IntegrityError):
                self.client.post(
                    "/api/v1/publications/manual-submit/",
                    {
                        "title": "Other Constraint Error",
                        "publication_year": 2024,
                        "authors": [
                            {
                                "author_name": "Dr. Submitter A",
                                "author_position": 1,
                                "faculty_profile_id": str(self.fac_a.id),
                            }
                        ],
                    },
                    format="json",
                )

    def test_workflow_a_reuse_existing_publication(self):
        pub = Publication.objects.create(
            title="Shared Existing Paper",
            publication_year=2024,
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.fac_a,
            author_name="Dr. Submitter A",
            author_position=1,
            approval_status=ApprovalStatus.REJECTED,
            is_removed=True,
        )
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=None,
            author_name="Dr. CoAuthor B",
            author_position=2,
            approval_status=None,
        )

        # Caller A already has REJECTED + is_removed=True -> must preserve state
        self.client.force_authenticate(user=self.user_a)
        res_existing = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(pub.id)},
            format="json",
        )
        self.assertEqual(res_existing.status_code, 200)
        self.assertEqual(res_existing.data["approval_status"], ApprovalStatus.REJECTED)
        self.assertTrue(res_existing.data["is_removed"])

        # Caller B tries to claim position 1 (owned by A) -> 400
        self.client.force_authenticate(user=self.user_b)
        res_conflict = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(pub.id), "author_position": 1},
            format="json",
        )
        self.assertEqual(res_conflict.status_code, 400)

        # Caller B links external slot at position 2 -> APPROVED, is_removed=False
        res_link_ext = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(pub.id), "author_position": 2},
            format="json",
        )
        self.assertEqual(res_link_ext.status_code, 200)
        self.assertEqual(res_link_ext.data["approval_status"], ApprovalStatus.APPROVED)
        self.assertFalse(res_link_ext.data["is_removed"])
        self.assertEqual(
            PublicationAuthor.objects.get(publication=pub, author_position=2).faculty_id,
            self.fac_b.id,
        )

        # New publication where B appends at position 2 (max + 1)
        pub2 = Publication.objects.create(
            title="Appendable Paper",
            publication_year=2024,
        )
        PublicationAuthor.objects.create(
            publication=pub2,
            faculty=self.fac_a,
            author_name="Dr. Submitter A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        # Gap position 3 -> 400
        self.assertEqual(
            self.client.post(
                "/api/v1/publications/manual-submit/",
                {
                    "existing_publication_id": str(pub2.id),
                    "author_position": 3,
                    "author_name": "Dr. CoAuthor B",
                },
                format="json",
            ).status_code,
            400,
        )
        # Sequential position 2 -> 200
        res_append = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "existing_publication_id": str(pub2.id),
                "author_position": 2,
                "author_name": "Dr. CoAuthor B",
            },
            format="json",
        )
        self.assertEqual(res_append.status_code, 200)
        self.assertEqual(res_append.data["author_position"], 2)
        self.assertEqual(res_append.data["approval_status"], ApprovalStatus.APPROVED)

    def test_manual_submit_null_and_invalid_routing(self):
        self.client.force_authenticate(user=self.user_a)

        # 1. Explicit existing_publication_id: null -> routes to Workflow B (201)
        res_null = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "existing_publication_id": None,
                "title": "Null Reuse Routes To Create",
                "publication_year": 2025,
                "authors": [
                    {
                        "author_name": "Dr. Submitter A",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_null.status_code, 201)
        created_pub_id = res_null.data["publication"]["id"]

        # 2. Omitted existing_publication_id -> routes to Workflow B (201)
        res_omitted = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Omitted Reuse Routes To Create",
                "publication_year": 2025,
                "authors": [
                    {
                        "author_name": "Dr. Submitter A",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_omitted.status_code, 201)

        # 3. Valid existing_publication_id -> routes to Workflow A (200)
        res_valid = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": created_pub_id},
            format="json",
        )
        self.assertEqual(res_valid.status_code, 200)
        self.assertEqual(str(res_valid.data["publication"]["id"]), str(created_pub_id))

        # 4. Invalid non-null existing_publication_id -> 400 (bad UUID) / 404 (missing UUID)
        res_bad_uuid = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": "not-a-uuid"},
            format="json",
        )
        self.assertEqual(res_bad_uuid.status_code, 400)

        res_missing_uuid = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": "00000000-0000-0000-0000-000000000099"},
            format="json",
        )
        self.assertEqual(res_missing_uuid.status_code, 404)


class OpenAlexPaperUrlAndProviderEdgeCaseTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.faculty_user = User.objects.create_user(
            email="edge.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        FacultyProfile.objects.create(
            user=self.faculty_user,
            department=self.dept,
            full_name="Dr. Edge Faculty",
            designation="Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.faculty_user)

    def _mock_httpx(self, fake_get):
        fake_client = MagicMock()
        fake_client.get.side_effect = fake_get
        fake_cm = MagicMock()
        fake_cm.__enter__.return_value = fake_client
        fake_cm.__exit__.return_value = False
        return patch("publications.providers.httpx.Client", return_value=fake_cm)

    def test_openalex_paper_url_fallback_variants(self):
        from publications.providers import OpenAlexClient

        client = OpenAlexClient()

        # 1. Landing URL present
        item_with_landing = client._normalize_item(
            {
                "id": "https://openalex.org/W1",
                "title": "Landing Present",
                "doi": "https://doi.org/10.1000/LANDING",
                "primary_location": {"landing_page_url": "https://publisher.example/paper/1"},
            }
        )
        self.assertEqual(item_with_landing["paper_url"], "https://publisher.example/paper/1")
        self.assertEqual(item_with_landing["source_url"], "https://openalex.org/W1")

        # 2. Landing URL absent, DOI present -> https://doi.org/<normalized_doi>
        item_doi_only = client._normalize_item(
            {
                "id": "https://openalex.org/W2",
                "title": "DOI Only",
                "doi": "DOI: 10.1000/ONLY.DOI",
                "primary_location": {},
            }
        )
        self.assertEqual(item_doi_only["paper_url"], "https://doi.org/10.1000/only.doi")
        self.assertEqual(item_doi_only["source_url"], "https://openalex.org/W2")

        # 3. Both landing URL and DOI absent -> paper_url is None
        item_neither = client._normalize_item(
            {
                "id": "https://openalex.org/W3",
                "title": "Neither URL",
                "primary_location": None,
            }
        )
        self.assertIsNone(item_neither["paper_url"])
        self.assertEqual(item_neither["source_url"], "https://openalex.org/W3")

    def test_independent_provider_clients_edge_cases(self):
        from publications.providers import CrossrefClient, OpenAlexClient

        cr = CrossrefClient()
        oa = OpenAlexClient()

        # No results (404)
        def get_404(url, params=None):
            r = MagicMock()
            r.status_code = 404
            return r

        with self._mock_httpx(get_404):
            self.assertEqual(cr.search(doi="10.1000/missing"), ([], None))
            self.assertEqual(oa.search(doi="10.1000/missing"), ([], None))

        # HTTP 503 error
        def get_503(url, params=None):
            r = MagicMock()
            r.status_code = 503
            return r

        with self._mock_httpx(get_503):
            c_res, c_warn = cr.search(query="test")
            o_res, o_warn = oa.search(query="test")
            self.assertEqual(c_res, [])
            self.assertIn("503", c_warn)
            self.assertEqual(o_res, [])
            self.assertIn("503", o_warn)

        # Connection failure
        def get_connect_err(url, params=None):
            raise httpx.ConnectError("connection refused")

        with self._mock_httpx(get_connect_err):
            c_res, c_warn = cr.search(query="test")
            o_res, o_warn = oa.search(query="test")
            self.assertEqual(c_res, [])
            self.assertIsNotNone(c_warn)
            self.assertEqual(o_res, [])
            self.assertIsNotNone(o_warn)

        # Malformed JSON
        def get_bad_json(url, params=None):
            r = MagicMock()
            r.status_code = 200
            r.json.side_effect = ValueError("Expecting value")
            return r

        with self._mock_httpx(get_bad_json):
            c_res, c_warn = cr.search(query="test")
            o_res, o_warn = oa.search(query="test")
            self.assertEqual(c_res, [])
            self.assertIn("malformed JSON", c_warn)
            self.assertEqual(o_res, [])
            self.assertIn("malformed JSON", o_warn)

        # Unexpected structure (non-dict payload)
        def get_bad_struct(url, params=None):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = ["unexpected-list"]
            return r

        with self._mock_httpx(get_bad_struct):
            c_res, c_warn = cr.search(query="test")
            o_res, o_warn = oa.search(query="test")
            self.assertEqual(c_res, [])
            self.assertIn("unexpected", c_warn)
            self.assertEqual(o_res, [])
            self.assertIn("unexpected", o_warn)

        # Incomplete/invalid item metadata filtered or defaulted safely
        def get_incomplete_items(url, params=None):
            r = MagicMock()
            r.status_code = 200
            if "crossref.org" in url:
                r.json.return_value = {
                    "message": {
                        "items": [
                            {"title": []},  # missing title -> skipped
                            {
                                "title": ["Valid Partial Crossref"],
                                "published-print": {"date-parts": [["bad-year"]]},
                                "author": ["not-a-dict", {"given": "A", "family": "B"}],
                            },
                        ]
                    }
                }
            else:
                r.json.return_value = {
                    "results": [
                        {"id": "https://openalex.org/W0"},  # missing title -> skipped
                        {
                            "id": "https://openalex.org/W9",
                            "title": "Valid Partial OpenAlex",
                            "publication_year": "not-an-int",
                            "publication_date": "invalid-date",
                            "authorships": ["bad-entry", {"author": {"display_name": "C D"}}],
                        },
                    ]
                }
            return r

        with self._mock_httpx(get_incomplete_items):
            c_res, c_warn = cr.search(query="partial")
            o_res, o_warn = oa.search(query="partial")
            self.assertIsNone(c_warn)
            self.assertEqual(len(c_res), 1)
            self.assertIsNone(c_res[0]["publication_year"])
            self.assertEqual(len(c_res[0]["authors"]), 1)

            self.assertIsNone(o_warn)
            self.assertEqual(len(o_res), 1)
            self.assertIsNone(o_res[0]["publication_year"])
            self.assertIsNone(o_res[0]["publication_date"])
            self.assertEqual(len(o_res[0]["authors"]), 1)

    def test_combined_provider_matrix_and_no_db_writes(self):
        # 1. Both providers return no results
        def both_empty(url, params=None):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = (
                {"message": {"items": []}} if "crossref.org" in url else {"results": []}
            )
            return r

        with self._mock_httpx(both_empty):
            res = self.client.post(
                "/api/v1/publications/enrichment/search/",
                {"query": "nonexistent paper"},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["candidates"], [])
        self.assertEqual(res.data["warnings"], [])

        # 2. Crossref HTTP 500 while OpenAlex succeeds
        def crossref_http_err(url, params=None):
            r = MagicMock()
            if "crossref.org" in url:
                r.status_code = 500
                return r
            r.status_code = 200
            r.json.return_value = {
                "results": [{"id": "https://openalex.org/W1", "title": "OA Only"}]
            }
            return r

        with self._mock_httpx(crossref_http_err):
            res = self.client.post(
                "/api/v1/publications/enrichment/search/",
                {"query": "OA Only"},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.data["candidates"]), 1)
        self.assertEqual(res.data["candidates"][0]["metadata_source"], MetadataSource.OPENALEX)
        self.assertEqual(len(res.data["warnings"]), 1)
        self.assertEqual(res.data["warnings"][0]["provider"], MetadataSource.CROSSREF)

        # 3. OpenAlex malformed JSON while Crossref succeeds
        def openalex_bad_json(url, params=None):
            r = MagicMock()
            r.status_code = 200
            if "crossref.org" in url:
                r.json.return_value = {"message": {"items": [{"title": ["CR Only"]}]}}
                return r
            r.json.side_effect = ValueError("bad json")
            return r

        with self._mock_httpx(openalex_bad_json):
            res = self.client.post(
                "/api/v1/publications/enrichment/search/",
                {"query": "CR Only"},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.data["candidates"]), 1)
        self.assertEqual(res.data["candidates"][0]["metadata_source"], MetadataSource.CROSSREF)
        self.assertEqual(len(res.data["warnings"]), 1)
        self.assertEqual(res.data["warnings"][0]["provider"], MetadataSource.OPENALEX)

        # 4. Both providers fail -> controlled 200 with 2 warnings and empty candidates
        def both_fail(url, params=None):
            if "crossref.org" in url:
                raise httpx.TimeoutException("timeout")
            r = MagicMock()
            r.status_code = 502
            return r

        with self._mock_httpx(both_fail):
            res = self.client.post(
                "/api/v1/publications/enrichment/search/",
                {"query": "both fail"},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["candidates"], [])
        self.assertEqual(len(res.data["warnings"]), 2)
        self.assertEqual(Publication.objects.count(), 0)


class DiscoveryPreviewTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="disc.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Dr. Discovery A",
            designation="Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.user_a)

    def test_bibtex_preview_parsing_and_zero_db_writes(self):
        bibtex_payload = """
@article{p1,
  title = {{Brace Protected} Research Paper},
  author = {Dr. Discovery A and {van der Berg}, Alice and Bob Smith},
  year = {2024},
  journal = {IEEE Transactions on Software},
  publisher = {IEEE},
  doi = {https://doi.org/10.1109/TSE.2024.1},
  url = {https://ieeexplore.ieee.org/document/1},
  abstract = {Sample abstract.},
  keywords = {AI, Software Engineering; Testing}
}
@inproceedings{p2,
  title = {Conference Work},
  author = {Bob Smith and Dr. Discovery A},
  year = {2023},
  booktitle = {ICSE 2023}
}
@incollection{p3,
  title = {Chapter Work},
  author = {Dr. Discovery A},
  year = {2022},
  booktitle = {Handbook of CS}
}
@book{p4,
  title = {Book Work},
  author = {Dr. Discovery A},
  year = {2021}
}
@misc{p5,
  title = {},
  author = {Dr. Discovery A},
  year = {not-a-year}
}
"""
        res = self.client.post(
            "/api/v1/discovery/preview/",
            {"bibtex": bibtex_payload},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["summary"]["total"], 5)
        self.assertEqual(res.data["summary"]["NEW"], 4)
        self.assertEqual(res.data["summary"]["INVALID"], 1)

        items = res.data["items"]
        self.assertEqual(items[0]["record"]["venue_type"], "JOURNAL")
        self.assertEqual(
            [a["author_name"] for a in items[0]["record"]["authors"]],
            ["Dr. Discovery A", "van der Berg, Alice", "Bob Smith"],
        )
        self.assertEqual(items[0]["record"]["keywords"], ["AI", "Software Engineering", "Testing"])
        self.assertEqual(items[1]["record"]["venue_type"], "CONFERENCE")
        self.assertEqual(items[2]["record"]["venue_type"], "BOOK_CHAPTER")
        self.assertEqual(items[3]["record"]["venue_type"], "OTHER")
        self.assertEqual(items[4]["classification"], "INVALID")
        self.assertEqual(Publication.objects.count(), 0)
        self.assertEqual(PublicationAuthor.objects.count(), 0)

    def test_preview_malformed_bibtex_and_ambiguous_input(self):
        # Both bibtex and records -> 400
        res_both = self.client.post(
            "/api/v1/discovery/preview/",
            {"bibtex": "@misc{a, title={X}, year={2024}}", "records": [{"title": "X", "publication_year": 2024}]},
            format="json",
        )
        self.assertEqual(res_both.status_code, 400)

        # Malformed BibTeX with no valid entries -> INVALID item, no crash
        res_malformed = self.client.post(
            "/api/v1/discovery/preview/",
            {"bibtex": "not a valid bibtex entry"},
            format="json",
        )
        self.assertEqual(res_malformed.status_code, 200)
        self.assertEqual(res_malformed.data["summary"]["INVALID"], 1)

    def test_json_preview_classification_and_multiple_title_year_candidates(self):
        pub_doi = Publication.objects.create(
            title="Existing DOI Paper",
            doi="10.1000/EXISTING.DOI",
            publication_year=2024,
        )
        pub_ty_1 = Publication.objects.create(
            title="Ambiguous Title",
            publication_year=2023,
            venue_name="Workshop A",
        )
        pub_ty_2 = Publication.objects.create(
            title="Ambiguous Title!",
            publication_year=2023,
            venue_name="Journal B",
        )

        records = [
            {"title": "Different Title", "doi": "doi:10.1000/existing.doi", "publication_year": 2024, "authors": ["Dr. Discovery A"]},
            {"title": "  ambiguous title ", "publication_year": 2023, "authors": ["Dr. Discovery A"]},
            {"title": "Brand New Paper", "publication_year": 2025, "authors": ["Dr. Discovery A"]},
            {"title": "", "publication_year": 0},
        ]
        res = self.client.post("/api/v1/discovery/preview/", {"records": records}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["summary"]["EXACT_DOI_MATCH"], 1)
        self.assertEqual(res.data["summary"]["FUZZY_DUPLICATE_CANDIDATE"], 1)
        self.assertEqual(res.data["summary"]["NEW"], 1)
        self.assertEqual(res.data["summary"]["INVALID"], 1)
        self.assertEqual(res.data["items"][0]["candidate_publication_ids"], [str(pub_doi.id)])
        self.assertEqual(
            set(res.data["items"][1]["candidate_publication_ids"]),
            {str(pub_ty_1.id), str(pub_ty_2.id)},
        )
        self.assertEqual(Publication.objects.count(), 3)


class DiscoveryImportTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="imp.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Dr. Importer A",
            designation="Professor",
        )
        self.user_b = User.objects.create_user(
            email="imp.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b,
            department=self.dept,
            full_name="Dr. CoAuthor B",
            designation="Associate Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.user_a)

    def test_import_new_publication_pending_and_no_name_inference(self):
        # 1. Without explicit author_positions confirmation, item is SKIPPED (no name inference)
        res_skip = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Discovered Paper",
                        "publication_year": 2025,
                        "authors": ["Dr. Importer A", "External Author"],
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res_skip.status_code, 200)
        self.assertEqual(res_skip.data["skipped_unconfirmed_candidates"], 1)
        self.assertEqual(Publication.objects.count(), 0)

        # 2. With explicit author_positions + explicit coauthor faculty_profile_id
        res = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Discovered Paper",
                        "doi": "10.7777/DISC.1",
                        "publication_year": 2025,
                        "paper_url": "https://publisher.example/disc1",
                        "authors": [
                            {"author_name": "Dr. Importer A", "author_position": 1},
                            {
                                "author_name": "Dr. CoAuthor B",
                                "author_position": 2,
                                "faculty_profile_id": str(self.fac_b.id),
                            },
                            {"author_name": "External Author", "author_position": 3},
                        ],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["created_publications"], 1)
        self.assertEqual(res.data["created_pending_associations"], 2)

        pub = Publication.objects.get()
        self.assertEqual(pub.metadata_source, MetadataSource.GOOGLE_SCHOLAR)
        self.assertEqual(pub.source_url, "")
        self.assertEqual(pub.paper_url, "https://publisher.example/disc1")

        assoc_a = PublicationAuthor.objects.get(publication=pub, faculty=self.fac_a)
        assoc_b = PublicationAuthor.objects.get(publication=pub, faculty=self.fac_b)
        ext = PublicationAuthor.objects.get(publication=pub, author_position=3)
        self.assertEqual(assoc_a.approval_status, ApprovalStatus.PENDING)
        self.assertEqual(assoc_b.approval_status, ApprovalStatus.PENDING)
        self.assertIsNone(ext.faculty)
        self.assertIsNone(ext.approval_status)

        # New PENDING association must NOT be publicly visible on fac_a's profile
        pub_res = self.client.get(f"/api/v1/faculty/{self.fac_a.id}/publications/")
        self.assertEqual(pub_res.status_code, 200)
        self.assertEqual(pub_res.data["count"], 0)

    def test_import_exact_doi_and_title_year_confirmation(self):
        pub_doi = Publication.objects.create(
            title="Original Canonical Title",
            doi="10.8888/CANON.1",
            publication_year=2024,
            venue_name="Original Venue",
        )
        PublicationAuthor.objects.create(
            publication=pub_doi,
            faculty=None,
            author_name="Dr. Importer A",
            author_position=1,
            approval_status=None,
        )

        pub_ty = Publication.objects.create(
            title="Candidate Match Paper",
            publication_year=2023,
        )
        PublicationAuthor.objects.create(
            publication=pub_ty,
            faculty=None,
            author_name="Dr. Importer A",
            author_position=1,
            approval_status=None,
        )

        # Discrepant exact DOI is blocked (CONFIRMATION_REQUIRED) without overwriting metadata;
        # unconfirmed FUZZY_DUPLICATE_CANDIDATE is skipped.
        res_discrepant = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Attempted Overwrite Title",
                        "doi": "https://doi.org/10.8888/canon.1",
                        "publication_year": 2020,
                        "venue_name": "Wrong Venue",
                        "authors": ["Dr. Importer A"],
                    },
                    {"title": "Candidate Match Paper", "publication_year": 2023, "authors": ["Dr. Importer A", "Extra Author"]},
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_discrepant.status_code, 200)
        self.assertEqual(res_discrepant.data["reused_publications"], 0)
        self.assertEqual(res_discrepant.data["skipped_unconfirmed_candidates"], 2)
        self.assertEqual(res_discrepant.data["items"][0]["action"], "CONFIRMATION_REQUIRED")
        pub_doi.refresh_from_db()
        self.assertEqual(pub_doi.title, "Original Canonical Title")
        self.assertEqual(pub_doi.venue_name, "Original Venue")

        # Clean exact DOI match is reused safely without overwriting metadata
        res = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Original Canonical Title",
                        "doi": "https://doi.org/10.8888/canon.1",
                        "publication_year": 2024,
                        "venue_name": "Original Venue",
                        "authors": ["Dr. Importer A"],
                    },
                    {"title": "Candidate Match Paper", "publication_year": 2023, "authors": ["Dr. Importer A", "Extra Author"]},
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["reused_publications"], 1)
        self.assertEqual(res.data["skipped_unconfirmed_candidates"], 1)
        pub_doi.refresh_from_db()
        self.assertEqual(pub_doi.title, "Original Canonical Title")
        self.assertEqual(pub_doi.venue_name, "Original Venue")
        self.assertEqual(
            PublicationAuthor.objects.get(publication=pub_doi, faculty=self.fac_a).approval_status,
            ApprovalStatus.PENDING,
        )

        # Invalid confirmed_matches candidate ID -> 400
        unrelated_pub = Publication.objects.create(title="Unrelated", publication_year=2021)
        res_bad_match = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [{"title": "Candidate Match Paper", "publication_year": 2023, "authors": ["Dr. Importer A", "Extra Author"]}],
                "confirmed_matches": {"0": str(unrelated_pub.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_bad_match.status_code, 400)

        # Valid confirmed_matches candidate ID on FUZZY_DUPLICATE_CANDIDATE -> REUSED_CONFIRMED_FUZZY
        res_good_match = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [{"title": "Candidate Match Paper", "publication_year": 2023, "authors": ["Dr. Importer A", "Extra Author"]}],
                "confirmed_matches": {"0": str(pub_ty.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_good_match.status_code, 200)
        self.assertEqual(res_good_match.data["items"][0]["action"], "REUSED_CONFIRMED_FUZZY")


class DiscoveryStatePreservationAndSecurityTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="pres.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Dr. Preserve A",
            designation="Professor",
        )
        self.dept_admin = User.objects.create_user(
            email="pres.dadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.super_admin = User.objects.create_user(
            email="pres.sadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.SUPER_ADMIN,
        )
        self.no_profile_fac = User.objects.create_user(
            email="pres.noprof@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.client = APIClient()

    def test_security_matrix_and_invalid_author_position(self):
        payload = {"records": [{"title": "Sec Paper", "publication_year": 2025, "authors": ["A"]}]}
        for endpoint in ("/api/v1/discovery/preview/", "/api/v1/discovery/import/"):
            self.client.force_authenticate(user=None)
            self.assertEqual(self.client.post(endpoint, payload, format="json").status_code, 401)

            self.client.force_authenticate(user=self.dept_admin)
            self.assertEqual(self.client.post(endpoint, payload, format="json").status_code, 403)

            self.client.force_authenticate(user=self.super_admin)
            self.assertEqual(self.client.post(endpoint, payload, format="json").status_code, 403)

            self.client.force_authenticate(user=self.no_profile_fac)
            self.assertEqual(self.client.post(endpoint, payload, format="json").status_code, 404)

        self.client.force_authenticate(user=self.user_a)
        res_oob = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [{"title": "Sec Paper", "publication_year": 2025, "authors": ["Dr. Preserve A"]}],
                "author_positions": {"0": 5},
            },
            format="json",
        )
        self.assertEqual(res_oob.status_code, 200)
        self.assertEqual(res_oob.data["errors"], 1)
        self.assertEqual(res_oob.data["items"][0]["action"], "ERROR")
        self.assertEqual(Publication.objects.count(), 0)

    def test_state_preservation_and_idempotency_across_all_states(self):
        self.client.force_authenticate(user=self.user_a)
        states = [
            ("10.9001/approved", ApprovalStatus.APPROVED, False),
            ("10.9001/rejected", ApprovalStatus.REJECTED, False),
            ("10.9001/pending", ApprovalStatus.PENDING, False),
            ("10.9001/removed", ApprovalStatus.APPROVED, True),
        ]
        for idx, (doi, status_val, removed_val) in enumerate(states):
            pub = Publication.objects.create(title=f"State Pub {idx}", doi=doi, publication_year=2024)
            PublicationAuthor.objects.create(
                publication=pub,
                faculty=self.fac_a,
                author_name=f"Preserved Name {idx}",
                author_position=1,
                approval_status=status_val,
                is_removed=removed_val,
            )

        records = [
            {"title": f"State Pub {idx}", "doi": doi, "publication_year": 2024, "authors": [f"Preserved Name {idx}"]}
            for idx, (doi, _, _) in enumerate(states)
        ]
        for _ in range(2):
            res = self.client.post(
                "/api/v1/discovery/import/",
                {"records": records, "author_positions": {"0": 1, "1": 1, "2": 1, "3": 1}},
                format="json",
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.data["preserved_existing_associations"], 4)
            self.assertEqual(res.data["created_pending_associations"], 0)

        for idx, (doi, status_val, removed_val) in enumerate(states):
            assoc = PublicationAuthor.objects.get(
                publication__normalized_doi=doi,
                faculty=self.fac_a,
            )
            self.assertEqual(assoc.approval_status, status_val)
            self.assertEqual(assoc.is_removed, removed_val)
            self.assertEqual(assoc.author_name, f"Preserved Name {idx}")
            self.assertEqual(assoc.author_position, 1)

    def test_per_item_transaction_isolation_and_constraint_handling(self):
        self.client.force_authenticate(user=self.user_a)

        # Valid item 0 + invalid item 1 -> item 0 persists, item 1 reports error
        res_batch = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {"title": "Valid Batch Item", "publication_year": 2025, "authors": ["Dr. Preserve A"]},
                    {"title": "", "publication_year": 0},
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_batch.status_code, 200)
        self.assertEqual(res_batch.data["created_publications"], 1)
        self.assertEqual(res_batch.data["errors"], 1)
        self.assertEqual(Publication.objects.filter(title="Valid Batch Item").count(), 1)

        # Exact constraint_name handling vs unrecognized IntegrityError re-raise
        class _FakePgError(Exception):
            pass

        doi_cause = _FakePgError("doi race")
        doi_cause.diag = MagicMock(constraint_name="uq_publication_normalized_doi")
        doi_exc = IntegrityError("doi race")
        doi_exc.__cause__ = doi_cause

        with patch("publications.discovery.Publication.objects.create", side_effect=doi_exc):
            res_race = self.client.post(
                "/api/v1/discovery/import/",
                {
                    "records": [
                        {
                            "title": "Race Import",
                            "doi": "10.9999/not-yet-in-db",
                            "publication_year": 2025,
                            "authors": ["Dr. Preserve A"],
                        }
                    ],
                    "author_positions": {"0": 1},
                },
                format="json",
            )
            self.assertEqual(res_race.status_code, 200)
            self.assertEqual(res_race.data["errors"], 1)

        unknown_cause = _FakePgError("unknown")
        unknown_cause.diag = MagicMock(constraint_name="unexpected_constraint")
        unknown_exc = IntegrityError("unknown")
        unknown_exc.__cause__ = unknown_cause
        with patch("publications.discovery.Publication.objects.create", side_effect=unknown_exc):
            with self.assertRaises(IntegrityError):
                self.client.post(
                    "/api/v1/discovery/import/",
                    {
                        "records": [
                            {
                                "title": "Unknown Error Import",
                                "publication_year": 2025,
                                "authors": ["Dr. Preserve A"],
                            }
                        ],
                        "author_positions": {"0": 1},
                    },
                    format="json",
                )


class Module6HardeningRegressionTests(TestCase):
    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="hard.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Dr. Hardening A",
            designation="Professor",
        )
        self.user_b = User.objects.create_user(
            email="hard.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b,
            department=self.dept,
            full_name="Dr. Hardening B",
            designation="Assistant Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.user_a)

    def test_field_length_boundaries_across_discovery_and_manual(self):
        # Exactly max lengths accepted (200 author_name, 200 publisher, 350 venue_name)
        res_ok_json = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Exact Max Length Paper",
                        "publication_year": 2025,
                        "publisher": "P" * 200,
                        "venue_name": "V" * 350,
                        "authors": ["A" * 200],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_ok_json.status_code, 200)
        self.assertEqual(res_ok_json.data["created_publications"], 1)

        # Max + 1 rejected per-item in JSON preview/import without DataError
        res_bad_json = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Oversized Author",
                        "publication_year": 2025,
                        "authors": ["A" * 201],
                    },
                    {
                        "title": "Oversized Publisher",
                        "publication_year": 2025,
                        "publisher": "P" * 201,
                        "authors": ["Valid Author"],
                    },
                    {
                        "title": "Oversized Venue",
                        "publication_year": 2025,
                        "venue_name": "V" * 351,
                        "authors": ["Valid Author"],
                    },
                ],
                "author_positions": {"0": 1, "1": 1, "2": 1},
            },
            format="json",
        )
        self.assertEqual(res_bad_json.status_code, 200)
        self.assertEqual(res_bad_json.data["errors"], 3)
        self.assertEqual(res_bad_json.data["created_publications"], 0)

        # BibTeX max+1 rejected in preview
        bib_bad = (
            f"@article{{b1, title={{Bib Oversized}}, year={{2025}}, "
            f"author={{{'A' * 201}}}, publisher={{{'P' * 201}}}, journal={{{'V' * 351}}}}}"
        )
        res_bib = self.client.post(
            "/api/v1/discovery/preview/", {"bibtex": bib_bad}, format="json"
        )
        self.assertEqual(res_bib.status_code, 200)
        self.assertEqual(res_bib.data["summary"]["INVALID"], 1)
        self.assertGreaterEqual(len(res_bib.data["items"][0]["errors"]), 3)

        # Manual submit serializer max+1 rejected with 400; exact max accepted with 201
        res_man_bad = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Manual Oversized",
                "publication_year": 2025,
                "publisher": "P" * 201,
                "venue_name": "V" * 351,
                "authors": [
                    {
                        "author_name": "A" * 201,
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_man_bad.status_code, 400)

        res_man_ok = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Manual Exact Max",
                "publication_year": 2025,
                "publisher": "P" * 200,
                "venue_name": "V" * 350,
                "authors": [
                    {
                        "author_name": "A" * 200,
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_a.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_man_ok.status_code, 201)

    def test_batch_prevalidation_zero_writes_and_confirmation_map_indices(self):
        pub_ty = Publication.objects.create(title="Confirm Target", publication_year=2024)
        unrelated = Publication.objects.create(title="Other Target", publication_year=2020)

        # Out-of-range, negative, malformed indices, wrong value type, invalid candidate -> 400 & zero writes
        bad_payloads = [
            {
                "records": [{"title": "Should Not Commit", "publication_year": 2025, "authors": ["Dr. Hardening A"]}],
                "author_positions": {"0": 1, "5": 1},
            },
            {
                "records": [{"title": "Should Not Commit", "publication_year": 2025, "authors": ["Dr. Hardening A"]}],
                "author_positions": {"-1": 1},
            },
            {
                "records": [{"title": "Should Not Commit", "publication_year": 2025, "authors": ["Dr. Hardening A"]}],
                "author_positions": {"abc": 1},
            },
            {
                "records": [{"title": "Should Not Commit", "publication_year": 2025, "authors": ["Dr. Hardening A"]}],
                "author_positions": {"0": True},
            },
            {
                "records": [
                    {"title": "Should Not Commit", "publication_year": 2025, "authors": ["Dr. Hardening A"]},
                    {"title": "Confirm Target", "publication_year": 2024},
                ],
                "author_positions": {"0": 1, "1": 1},
                "confirmed_matches": {"1": str(unrelated.id)},
            },
            {
                "records": [
                    {"title": "Should Not Commit", "publication_year": 2025, "authors": ["Dr. Hardening A"]},
                    {
                        "title": "Malformed Faculty UUID",
                        "publication_year": 2025,
                        "authors": [{"author_name": "X", "author_position": 1, "faculty_profile_id": "bad-uuid"}],
                    },
                ],
                "author_positions": {"0": 1},
            },
        ]
        for payload in bad_payloads:
            res = self.client.post("/api/v1/discovery/import/", payload, format="json")
            self.assertEqual(res.status_code, 400, msg=f"Expected 400 for {payload}")
            self.assertEqual(Publication.objects.filter(title="Should Not Commit").count(), 0)
            self.assertEqual(Publication.objects.count(), 2)

        # Item-level author-position error on item 1 must NOT roll back item 0
        res_partial = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {"title": "Item 0 Persists", "publication_year": 2025, "authors": ["Dr. Hardening A"]},
                    {"title": "Item 1 Fails Pos", "publication_year": 2025, "authors": ["Dr. Hardening A"]},
                ],
                "author_positions": {"0": 1, "1": 9},
            },
            format="json",
        )
        self.assertEqual(res_partial.status_code, 200)
        self.assertEqual(res_partial.data["created_publications"], 1)
        self.assertEqual(res_partial.data["errors"], 1)
        self.assertEqual(Publication.objects.filter(title="Item 0 Persists").count(), 1)
        self.assertEqual(Publication.objects.filter(title="Item 1 Fails Pos").count(), 0)
        self.assertEqual(pub_ty.authors.count(), 0)

    def test_author_identity_via_explicit_faculty_id_and_faculty_id_validation(self):
        # 1. NEW record with explicit importer faculty_profile_id (no author_positions map needed)
        res_new = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Explicit Importer ID New",
                        "publication_year": 2025,
                        "authors": [
                            {"author_name": "External First", "author_position": 1},
                            {
                                "author_name": "Dr. Hardening A",
                                "author_position": 2,
                                "faculty_profile_id": str(self.fac_a.id),
                            },
                        ],
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res_new.status_code, 200)
        self.assertEqual(res_new.data["created_publications"], 1)
        new_pub = Publication.objects.get(title="Explicit Importer ID New")
        self.assertEqual(
            PublicationAuthor.objects.get(publication=new_pub, faculty=self.fac_a).author_position,
            2,
        )

        # 2. Existing DOI match with explicit importer faculty_profile_id
        pub_doi = Publication.objects.create(
            title="Existing DOI Explicit ID", doi="10.4321/EXPLICIT", publication_year=2024
        )
        PublicationAuthor.objects.create(
            publication=pub_doi, faculty=None, author_name="Dr. Hardening A", author_position=1
        )
        res_doi = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Existing DOI Explicit ID",
                        "doi": "10.4321/EXPLICIT",
                        "publication_year": 2024,
                        "authors": [
                            {
                                "author_name": "Dr. Hardening A",
                                "author_position": 1,
                                "faculty_profile_id": str(self.fac_a.id),
                            }
                        ],
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res_doi.status_code, 200)
        self.assertEqual(res_doi.data["items"][0]["action"], "REUSED_EXACT_DOI")

        # 3. Confirmed FUZZY_DUPLICATE_CANDIDATE with explicit importer faculty_profile_id
        pub_ty = Publication.objects.create(title="Existing TY Explicit ID", publication_year=2023, venue_name="IEEE Conf")
        PublicationAuthor.objects.create(
            publication=pub_ty, faculty=None, author_name="Dr. Hardening A", author_position=1
        )
        res_ty = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Existing TY Explicit ID",
                        "publication_year": 2023,
                        "venue_name": "Different Venue",
                        "authors": [
                            {
                                "author_name": "Dr. Hardening A",
                                "author_position": 1,
                                "faculty_profile_id": str(self.fac_a.id),
                            }
                        ],
                    }
                ],
                "confirmed_matches": {"0": str(pub_ty.id)},
            },
            format="json",
        )
        self.assertEqual(res_ty.status_code, 200)
        self.assertEqual(res_ty.data["items"][0]["action"], "REUSED_CONFIRMED_FUZZY")

        # 4. Duplicate faculty IDs, conflicting position, and impersonation -> item ERRORs
        res_bad_ids = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Duplicate Faculty ID",
                        "publication_year": 2025,
                        "authors": [
                            {
                                "author_name": "Dr. Hardening A",
                                "author_position": 1,
                                "faculty_profile_id": str(self.fac_a.id),
                            },
                            {
                                "author_name": "Dr. Hardening A Again",
                                "author_position": 2,
                                "faculty_profile_id": str(self.fac_a.id),
                            },
                        ],
                    },
                    {
                        "title": "Conflicting Position",
                        "publication_year": 2025,
                        "authors": [
                            {"author_name": "Ext", "author_position": 1},
                            {
                                "author_name": "Dr. Hardening A",
                                "author_position": 2,
                                "faculty_profile_id": str(self.fac_a.id),
                            },
                        ],
                    },
                    {
                        "title": "Impersonation Attempt",
                        "publication_year": 2025,
                        "authors": [
                            {
                                "author_name": "Dr. Hardening B",
                                "author_position": 1,
                                "faculty_profile_id": str(self.fac_b.id),
                            }
                        ],
                    },
                ],
                "author_positions": {"1": 1, "2": 1},
            },
            format="json",
        )
        self.assertEqual(res_bad_ids.status_code, 200)
        self.assertEqual(res_bad_ids.data["errors"], 3)
        self.assertEqual(res_bad_ids.data["created_publications"], 0)


class Module7PublicationSearchAndFilterTests(TestCase):
    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")
        self.dept_inactive = Department.objects.create(
            code="MECH", name="Mechanical Engineering", is_active=False
        )

        self.user_ce = User.objects.create_user(
            email="m7.ce@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_ce = FacultyProfile.objects.create(
            user=self.user_ce,
            department=self.dept_ce,
            full_name="Dr. CE Researcher",
            designation="Professor",
        )
        self.user_it = User.objects.create_user(
            email="m7.it@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_it = FacultyProfile.objects.create(
            user=self.user_it,
            department=self.dept_it,
            full_name="Dr. IT Researcher",
            designation="Associate Professor",
        )
        self.user_inactive = User.objects.create_user(
            email="m7.inact@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
            is_active=False,
        )
        self.fac_inactive_user = FacultyProfile.objects.create(
            user=self.user_inactive,
            department=self.dept_ce,
            full_name="Dr. Disabled User",
            designation="Professor",
        )
        self.user_inact_prof = User.objects.create_user(
            email="m7.inactprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_inactive_prof = FacultyProfile.objects.create(
            user=self.user_inact_prof,
            department=self.dept_ce,
            full_name="Dr. Inactive Profile",
            designation="Professor",
            is_active=False,
        )
        self.user_inact_dept = User.objects.create_user(
            email="m7.inactdept@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_inactive_dept = FacultyProfile.objects.create(
            user=self.user_inact_dept,
            department=self.dept_inactive,
            full_name="Dr. Inactive Dept",
            designation="Professor",
        )

        self.pub1 = Publication.objects.create(
            title="Graph Neural Networks for Security",
            doi="10.1000/GNN.2024",
            publication_year=2024,
            venue_type="JOURNAL",
        )
        PublicationAuthor.objects.create(
            publication=self.pub1,
            faculty=self.fac_ce,
            author_name="Dr. CE Researcher",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        self.pub2 = Publication.objects.create(
            title="Cloud Native Compilers",
            doi="10.1000/CLOUD.2022",
            publication_year=2022,
            venue_type="CONFERENCE",
        )
        PublicationAuthor.objects.create(
            publication=self.pub2,
            faculty=self.fac_it,
            author_name="Dr. IT Researcher",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # Pending, rejected, removed, and inactive faculty/user/dept associations
        self.pub_hidden = Publication.objects.create(
            title="Hidden Association Paper",
            publication_year=2023,
            venue_type="JOURNAL",
        )
        PublicationAuthor.objects.create(
            publication=self.pub_hidden,
            faculty=self.fac_ce,
            author_name="Dr. CE Researcher",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_hidden,
            faculty=self.fac_it,
            author_name="Dr. IT Researcher",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_hidden,
            faculty=self.fac_inactive_user,
            author_name="Dr. Disabled User",
            author_position=3,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_hidden,
            faculty=self.fac_inactive_prof,
            author_name="Dr. Inactive Profile",
            author_position=4,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_hidden,
            faculty=self.fac_inactive_dept,
            author_name="Dr. Inactive Dept",
            author_position=5,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        self.client = APIClient()

    def test_search_q_year_venue_and_validation_errors(self):
        # No filters returns only the 2 publicly visible publications (pub_hidden is excluded)
        res_all = self.client.get("/api/v1/publications/")
        self.assertEqual(res_all.status_code, 200)
        self.assertEqual(res_all.data["count"], 2)
        self.assertEqual(
            [p["id"] for p in res_all.data["results"]],
            [str(self.pub1.id), str(self.pub2.id)],
        )

        # q by title, doi, and author_name
        self.assertEqual(
            [p["id"] for p in self.client.get("/api/v1/publications/?q=neural").data["results"]],
            [str(self.pub1.id)],
        )
        self.assertEqual(
            [p["id"] for p in self.client.get("/api/v1/publications/?q=10.1000/cloud").data["results"]],
            [str(self.pub2.id)],
        )
        self.assertEqual(
            [p["id"] for p in self.client.get("/api/v1/publications/?q=IT Researcher").data["results"]],
            [str(self.pub2.id)],
        )

        # Exact year and year range
        self.assertEqual(
            [p["id"] for p in self.client.get("/api/v1/publications/?year=2022").data["results"]],
            [str(self.pub2.id)],
        )
        self.assertEqual(
            [p["id"] for p in self.client.get("/api/v1/publications/?year_from=2023&year_to=2024").data["results"]],
            [str(self.pub1.id)],
        )

        # Venue type
        self.assertEqual(
            [p["id"] for p in self.client.get("/api/v1/publications/?venue_type=CONFERENCE").data["results"]],
            [str(self.pub2.id)],
        )

        # Invalid parameters -> 400
        for bad_url in (
            "/api/v1/publications/?year=abc",
            "/api/v1/publications/?year=0",
            "/api/v1/publications/?year=2024&year_from=2020",
            "/api/v1/publications/?year_from=2025&year_to=2020",
            "/api/v1/publications/?venue_type=INVALID_TYPE",
            "/api/v1/publications/?faculty=not-a-uuid",
        ):
            self.assertEqual(self.client.get(bad_url).status_code, 400, msg=bad_url)

    def test_department_and_faculty_filters_enforce_visibility_and_active_state(self):
        # Department by code and UUID only matches pub1 (pub_hidden is PENDING for CE, inactive user/prof for CE)
        res_ce_code = self.client.get("/api/v1/publications/?department=CE")
        self.assertEqual([p["id"] for p in res_ce_code.data["results"]], [str(self.pub1.id)])

        res_ce_uuid = self.client.get(f"/api/v1/publications/?department={self.dept_ce.id}")
        self.assertEqual([p["id"] for p in res_ce_uuid.data["results"]], [str(self.pub1.id)])

        # IT filter matches pub2 only (pub_hidden has is_removed=True for IT)
        res_it = self.client.get("/api/v1/publications/?department=IT")
        self.assertEqual([p["id"] for p in res_it.data["results"]], [str(self.pub2.id)])

        # Inactive department returns empty
        self.assertEqual(self.client.get("/api/v1/publications/?department=MECH").data["results"], [])

        # Faculty filter matches APPROVED & non-removed & active faculty/user/dept only
        res_fac_ce = self.client.get(f"/api/v1/publications/?faculty={self.fac_ce.id}")
        self.assertEqual([p["id"] for p in res_fac_ce.data["results"]], [str(self.pub1.id)])

        # Inactive faculty/user/dept and nonexistent faculty return empty
        for fac_id in (
            self.fac_inactive_user.id,
            self.fac_inactive_prof.id,
            self.fac_inactive_dept.id,
            "00000000-0000-0000-0000-000000000099",
        ):
            res = self.client.get(f"/api/v1/publications/?faculty={fac_id}")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.data["results"], [])

        # Combined filters + pagination compatibility
        res_combo = self.client.get("/api/v1/publications/?department=CE&venue_type=JOURNAL&year_from=2024")
        self.assertEqual(res_combo.status_code, 200)
        self.assertEqual(res_combo.data["count"], 1)
        self.assertEqual(res_combo.data["results"][0]["id"], str(self.pub1.id))

    def test_combined_department_and_faculty_filter_matches_same_association(self):
        coauthored_pub = Publication.objects.create(
            title="Joint CE and IT Research",
            publication_year=2025,
            venue_type="JOURNAL",
        )
        PublicationAuthor.objects.create(
            publication=coauthored_pub,
            faculty=self.fac_ce,
            author_name="Dr. CE Researcher",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=coauthored_pub,
            faculty=self.fac_it,
            author_name="Dr. IT Researcher",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # 1. department=CE returns the publication
        res_ce = self.client.get("/api/v1/publications/?department=CE")
        self.assertIn(str(coauthored_pub.id), [p["id"] for p in res_ce.data["results"]])

        # 2. faculty=<Faculty A UUID> returns the publication
        res_fac_a = self.client.get(f"/api/v1/publications/?faculty={self.fac_ce.id}")
        self.assertIn(str(coauthored_pub.id), [p["id"] for p in res_fac_a.data["results"]])

        # 3. department=CE&faculty=<Faculty A UUID> returns the publication
        res_ce_a = self.client.get(
            f"/api/v1/publications/?department=CE&faculty={self.fac_ce.id}"
        )
        self.assertIn(
            str(coauthored_pub.id),
            [p["id"] for p in res_ce_a.data["results"]],
        )

        # 4. department=IT&faculty=<Faculty B UUID> returns the publication
        res_it_b = self.client.get(
            f"/api/v1/publications/?department=IT&faculty={self.fac_it.id}"
        )
        self.assertIn(
            str(coauthored_pub.id),
            [p["id"] for p in res_it_b.data["results"]],
        )

        # 5. department=CE&faculty=<Faculty B UUID> returns zero results
        res_ce_b = self.client.get(
            f"/api/v1/publications/?department=CE&faculty={self.fac_it.id}"
        )
        self.assertEqual(res_ce_b.status_code, 200)
        self.assertEqual(res_ce_b.data["results"], [])

        # 6. department=IT&faculty=<Faculty A UUID> returns zero results
        res_it_a = self.client.get(
            f"/api/v1/publications/?department=IT&faculty={self.fac_ce.id}"
        )
        self.assertEqual(res_it_a.status_code, 200)
        self.assertEqual(res_it_a.data["results"], [])

    def test_normalized_title_length_validation_across_discovery_manual_and_update(self):
        self.client.force_authenticate(user=self.user_ce)

        exact_512 = "a" * 512
        over_512 = "a" * 513
        nfkd_expanding = "ﬃ" * 200  # 200 raw chars -> 600 normalized chars ("ffi" * 200)

        # 1 & 2. Exact 512 normalized chars accepted in discovery import & manual submit
        res_disc_512 = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": exact_512,
                        "publication_year": 2025,
                        "authors": ["Dr. CE Researcher"],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_disc_512.status_code, 200)
        self.assertEqual(res_disc_512.data["created_publications"], 1)

        res_man_512 = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "B" * 512,
                "publication_year": 2024,
                "authors": [
                    {
                        "author_name": "Dr. CE Researcher",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_ce.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_man_512.status_code, 201)

        # 3 & 4. Over-512 and NFKD-expanding (<512 raw, >512 normalized) rejected in preview
        res_preview = self.client.post(
            "/api/v1/discovery/preview/",
            {
                "records": [
                    {"title": over_512, "publication_year": 2025, "authors": ["Dr. CE Researcher"]},
                    {"title": nfkd_expanding, "publication_year": 2025, "authors": ["Dr. CE Researcher"]},
                ]
            },
            format="json",
        )
        self.assertEqual(res_preview.status_code, 200)
        self.assertEqual(res_preview.data["summary"]["INVALID"], 2)

        # 5 & 6. Rejected per-item in discovery import without creating publications
        before_count = Publication.objects.count()
        res_disc_bad = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {"title": over_512, "publication_year": 2025, "authors": ["Dr. CE Researcher"]},
                    {"title": nfkd_expanding, "publication_year": 2025, "authors": ["Dr. CE Researcher"]},
                ],
                "author_positions": {"0": 1, "1": 1},
            },
            format="json",
        )
        self.assertEqual(res_disc_bad.status_code, 200)
        self.assertEqual(res_disc_bad.data["errors"], 2)
        self.assertEqual(res_disc_bad.data["created_publications"], 0)
        self.assertEqual(Publication.objects.count(), before_count)

        # 7. Manual submission and metadata PATCH reject both oversized and NFKD-expanding titles
        for bad_title in (over_512, nfkd_expanding):
            res_man_bad = self.client.post(
                "/api/v1/publications/manual-submit/",
                {
                    "title": bad_title,
                    "publication_year": 2025,
                    "authors": [
                        {
                            "author_name": "Dr. CE Researcher",
                            "author_position": 1,
                            "faculty_profile_id": str(self.fac_ce.id),
                        }
                    ],
                },
                format="json",
            )
            self.assertEqual(res_man_bad.status_code, 400)

            admin_user = User.objects.filter(role=UserRole.SUPER_ADMIN).first() or User.objects.create_user(
                email="m7.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
            )
            self.client.force_authenticate(user=admin_user)
            res_patch_bad = self.client.patch(
                f"/api/v1/publications/{self.pub1.id}/",
                {"title": bad_title},
                format="json",
            )
            self.assertEqual(res_patch_bad.status_code, 400)
            self.client.force_authenticate(user=self.user_ce)

        self.pub1.refresh_from_db()
        self.assertEqual(self.pub1.title, "Graph Neural Networks for Security")

    def test_manual_submit_source_url_null_empty_valid_and_invalid(self):
        self.client.force_authenticate(user=self.user_ce)

        for title, src_val, expected_stored in [
            ("Null Source URL Quantum Networking", None, ""),
            ("Empty Source URL Distributed Storage", "", ""),
            (
                "Scholar Source URL Graph Learning",
                "https://scholar.google.com/citations?view_op=view_citation",
                "https://scholar.google.com/citations?view_op=view_citation",
            ),
        ]:
            payload = {
                "title": title,
                "publication_year": 2025,
                "source_url": src_val,
                "authors": [
                    {
                        "author_name": "Dr. CE Researcher",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_ce.id),
                    }
                ],
            }
            res = self.client.post("/api/v1/publications/manual-submit/", payload, format="json")
            self.assertEqual(res.status_code, 201)
            self.assertEqual(res.data["publication"]["source_url"], expected_stored)

        # Omitted source_url -> ""
        res_omitted = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Source URL Omitted",
                "publication_year": 2025,
                "authors": [
                    {
                        "author_name": "Dr. CE Researcher",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_ce.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_omitted.status_code, 201)
        self.assertEqual(res_omitted.data["publication"]["source_url"], "")

        # Invalid URL -> 400
        res_invalid = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Source URL Invalid",
                "publication_year": 2025,
                "source_url": "not-a-valid-url",
                "authors": [
                    {
                        "author_name": "Dr. CE Researcher",
                        "author_position": 1,
                        "faculty_profile_id": str(self.fac_ce.id),
                    }
                ],
            },
            format="json",
        )
        self.assertEqual(res_invalid.status_code, 400)

    def test_discovery_rejects_missing_empty_or_blank_authors(self):
        self.client.force_authenticate(user=self.user_ce)

        # BibTeX without author or with empty author -> INVALID in preview and ERROR in import
        bib_missing_author = """
@article{noauth, title={No Author Bib}, year={2025}}
@article{emptyauth, title={Empty Author Bib}, author={}, year={2025}}
@article{validauth, title={Valid Multi Author Bib}, author={Dr. CE Researcher and Jane Doe}, year={2025}}
"""
        res_bib_prev = self.client.post(
            "/api/v1/discovery/preview/", {"bibtex": bib_missing_author}, format="json"
        )
        self.assertEqual(res_bib_prev.status_code, 200)
        self.assertEqual(res_bib_prev.data["summary"]["INVALID"], 2)
        self.assertEqual(res_bib_prev.data["summary"]["NEW"], 1)

        # Structured JSON with missing authors, empty authors [], blank author -> INVALID
        before_count = Publication.objects.count()
        bad_records = [
            {"title": "Missing Authors", "publication_year": 2025},
            {"title": "Empty Authors", "publication_year": 2025, "authors": []},
            {"title": "Blank Author", "publication_year": 2025, "authors": ["   "]},
        ]
        res_json_prev = self.client.post(
            "/api/v1/discovery/preview/", {"records": bad_records}, format="json"
        )
        self.assertEqual(res_json_prev.status_code, 200)
        self.assertEqual(res_json_prev.data["summary"]["INVALID"], 3)

        res_json_imp = self.client.post(
            "/api/v1/discovery/import/",
            {"records": bad_records, "author_positions": {"0": 1, "1": 1, "2": 1}},
            format="json",
        )
        self.assertEqual(res_json_imp.status_code, 200)
        self.assertEqual(res_json_imp.data["errors"], 3)
        self.assertEqual(res_json_imp.data["created_publications"], 0)
        self.assertEqual(Publication.objects.count(), before_count)

    def test_repository_search_normalizes_title_and_doi_queries(self):
        # Title punctuation & case variation
        self.assertEqual(
            [
                p["id"]
                for p in self.client.get(
                    "/api/v1/publications/?q=  GRAPH-NEURAL:   networks!! "
                ).data["results"]
            ],
            [str(self.pub1.id)],
        )
        # DOI resolver URL & doi: prefix
        for doi_q in (
            "https://doi.org/10.1000/GNN.2024",
            "http://dx.doi.org/10.1000/gnn.2024",
            "doi: 10.1000/GNN.2024",
            "10.1000/gnn.2024",
        ):
            res = self.client.get(f"/api/v1/publications/?q={doi_q}")
            self.assertEqual(res.status_code, 200)
            self.assertEqual([p["id"] for p in res.data["results"]], [str(self.pub1.id)])

        # Author name & combined department/faculty still work
        res_author = self.client.get(
            f"/api/v1/publications/?q=Dr. CE Researcher&department=CE&faculty={self.fac_ce.id}"
        )
        self.assertEqual(res_author.status_code, 200)
        self.assertEqual([p["id"] for p in res_author.data["results"]], [str(self.pub1.id)])

    def test_request_wide_nonexistent_faculty_id_and_canonical_index_aliases(self):
        self.client.force_authenticate(user=self.user_ce)
        pub_doi = Publication.objects.create(
            title="DOI Reuse Target", doi="10.9090/PREVAL", publication_year=2024
        )
        PublicationAuthor.objects.create(
            publication=pub_doi, faculty=None, author_name="Dr. Hardening A", author_position=1
        )
        pub_ty = Publication.objects.create(
            title="TY Reuse Target", publication_year=2023
        )
        PublicationAuthor.objects.create(
            publication=pub_ty, faculty=None, author_name="Slot 1", author_position=1
        )

        initial_pub_count = Publication.objects.count()
        initial_author_count = PublicationAuthor.objects.count()
        ghost_uuid = "00000000-0000-0000-0000-000000000099"

        # 1. Earlier valid record + later nonexistent faculty UUID -> 400 & zero DB writes
        res_new_ghost = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Earlier Valid Record",
                        "publication_year": 2025,
                        "authors": ["Dr. Hardening A"],
                    },
                    {
                        "title": "Later Ghost Faculty Record",
                        "publication_year": 2025,
                        "authors": [
                            {"author_name": "Dr. Hardening A", "author_position": 1},
                            {
                                "author_name": "Ghost",
                                "author_position": 2,
                                "faculty_profile_id": ghost_uuid,
                            },
                        ],
                    },
                ],
                "author_positions": {"0": 1, "1": 1},
            },
            format="json",
        )
        self.assertEqual(res_new_ghost.status_code, 400)
        self.assertEqual(Publication.objects.count(), initial_pub_count)
        self.assertEqual(PublicationAuthor.objects.count(), initial_author_count)

        # 2. Nonexistent faculty UUID on EXACT_DOI_MATCH and TITLE_YEAR_CANDIDATE -> 400 & zero writes
        res_doi_ghost = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "DOI Reuse Target",
                        "doi": "10.9090/PREVAL",
                        "publication_year": 2024,
                        "authors": [
                            {
                                "author_name": "Ghost",
                                "author_position": 1,
                                "faculty_profile_id": ghost_uuid,
                            }
                        ],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_doi_ghost.status_code, 400)
        self.assertEqual(PublicationAuthor.objects.count(), initial_author_count)

        res_ty_ghost = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "TY Reuse Target",
                        "publication_year": 2023,
                        "authors": [
                            {
                                "author_name": "Ghost",
                                "author_position": 1,
                                "faculty_profile_id": ghost_uuid,
                            }
                        ],
                    }
                ],
                "confirmed_matches": {"0": str(pub_ty.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_ty_ghost.status_code, 400)
        self.assertEqual(PublicationAuthor.objects.count(), initial_author_count)

        # 3. Duplicate canonical index aliases ("0" and "00") in author_positions & confirmed_matches -> 400
        res_dup_pos_alias = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Alias Test",
                        "publication_year": 2025,
                        "authors": ["Dr. Hardening A"],
                    }
                ],
                "author_positions": {"0": 1, "00": 1},
            },
            format="json",
        )
        self.assertEqual(res_dup_pos_alias.status_code, 400)
        self.assertEqual(Publication.objects.count(), initial_pub_count)

        res_dup_match_alias = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [{"title": "TY Reuse Target", "publication_year": 2023}],
                "confirmed_matches": {"0": str(pub_ty.id), "00": str(pub_ty.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_dup_match_alias.status_code, 400)
        self.assertEqual(PublicationAuthor.objects.count(), initial_author_count)


class Fix1PublicPublicationVisibilityRegressionTests(TestCase):
    """Regression tests for Fix 1: strict public visibility on publication list and detail."""

    def setUp(self):
        self.dept_active = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        self.dept_inactive = Department.objects.create(code="ME", name="Mechanical Engineering", is_active=False)

        self.user_a = User.objects.create_user(email="vis.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_b = User.objects.create_user(email="vis.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.user_inactive = User.objects.create_user(
            email="vis.inactive@ddu.ac.in", password="Password123!", role=UserRole.FACULTY, is_active=False
        )
        self.user_inactive_prof = User.objects.create_user(
            email="vis.inprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_inactive_dept = User.objects.create_user(
            email="vis.indept@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )

        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept_active, full_name="Dr. Visible A", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept_active, full_name="Dr. Visible B", designation="Associate Professor"
        )
        self.fac_inactive_user = FacultyProfile.objects.create(
            user=self.user_inactive,
            department=self.dept_active,
            full_name="Dr. Inactive User",
            designation="Professor",
            is_active=True,
        )
        self.fac_inactive_prof = FacultyProfile.objects.create(
            user=self.user_inactive_prof,
            department=self.dept_active,
            full_name="Dr. Inactive Profile",
            designation="Professor",
            is_active=False,
        )
        self.fac_inactive_dept = FacultyProfile.objects.create(
            user=self.user_inactive_dept,
            department=self.dept_inactive,
            full_name="Dr. Inactive Dept",
            designation="Professor",
            is_active=True,
        )
        self.client = APIClient()

    def _assert_hidden(self, pub):
        list_res = self.client.get("/api/v1/publications/")
        self.assertEqual(list_res.status_code, 200)
        self.assertNotIn(str(pub.id), [item["id"] for item in list_res.data["results"]])
        detail_res = self.client.get(f"/api/v1/publications/{pub.id}/")
        self.assertEqual(detail_res.status_code, 404)

    def _assert_visible(self, pub):
        list_res = self.client.get("/api/v1/publications/")
        self.assertEqual(list_res.status_code, 200)
        self.assertIn(str(pub.id), [item["id"] for item in list_res.data["results"]])
        detail_res = self.client.get(f"/api/v1/publications/{pub.id}/")
        self.assertEqual(detail_res.status_code, 200)
        self.assertEqual(detail_res.data["id"], str(pub.id))

    def test_single_non_qualifying_states_are_hidden_from_list_and_detail(self):
        # 1. Pending only
        pub_pending = Publication.objects.create(title="Pending Only", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_pending,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        self._assert_hidden(pub_pending)

        # 2. Rejected only
        pub_rejected = Publication.objects.create(title="Rejected Only", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_rejected,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.REJECTED,
            is_removed=False,
        )
        self._assert_hidden(pub_rejected)

        # 3. Removed only
        pub_removed = Publication.objects.create(title="Removed Only", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_removed,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        self._assert_hidden(pub_removed)

        # 4. Inactive faculty profile
        pub_inprof = Publication.objects.create(title="Inactive Prof Only", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_inprof,
            faculty=self.fac_inactive_prof,
            author_name="Dr. Inactive Profile",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self._assert_hidden(pub_inprof)

        # 5. Inactive user account
        pub_inuser = Publication.objects.create(title="Inactive User Only", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_inuser,
            faculty=self.fac_inactive_user,
            author_name="Dr. Inactive User",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self._assert_hidden(pub_inuser)

        # 6. Inactive department
        pub_indept = Publication.objects.create(title="Inactive Dept Only", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_indept,
            faculty=self.fac_inactive_dept,
            author_name="Dr. Inactive Dept",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self._assert_hidden(pub_indept)

    def test_mixed_and_multiple_non_qualifying_visibility_rules(self):
        # 7. One approved + one pending -> visible
        pub_app_pend = Publication.objects.create(title="Approved Plus Pending", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_app_pend,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub_app_pend,
            faculty=self.fac_b,
            author_name="Dr. Visible B",
            author_position=2,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        self._assert_visible(pub_app_pend)

        # 8. One approved + one removed -> visible
        pub_app_rem = Publication.objects.create(title="Approved Plus Removed", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_app_rem,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub_app_rem,
            faculty=self.fac_b,
            author_name="Dr. Visible B",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        self._assert_visible(pub_app_rem)

        # 9. Multiple non-qualifying associations -> hidden
        pub_multi_bad = Publication.objects.create(title="Multiple Non Qualifying", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_multi_bad,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub_multi_bad,
            faculty=self.fac_b,
            author_name="Dr. Visible B",
            author_position=2,
            approval_status=ApprovalStatus.REJECTED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub_multi_bad,
            faculty=self.fac_inactive_prof,
            author_name="Dr. Inactive Profile",
            author_position=3,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self._assert_hidden(pub_multi_bad)

    def test_visibility_transitions_on_approve_remove_and_reject(self):
        pub = Publication.objects.create(title="Transition Paper", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        # Initially hidden
        self._assert_hidden(pub)

        # Approve -> becomes visible
        self.client.force_authenticate(user=self.user_a)
        approve_res = self.client.post(f"/api/v1/publications/{pub.id}/association/approve/")
        self.assertEqual(approve_res.status_code, 200)
        self.client.force_authenticate(user=None)
        self._assert_visible(pub)

        # Remove last active approved association -> becomes hidden
        self.client.force_authenticate(user=self.user_a)
        remove_res = self.client.post(f"/api/v1/publications/{pub.id}/association/remove/")
        self.assertEqual(remove_res.status_code, 200)
        self.client.force_authenticate(user=None)
        self._assert_hidden(pub)

        # Restore -> visible again, then reject -> hidden again
        self.client.force_authenticate(user=self.user_a)
        restore_res = self.client.post(f"/api/v1/publications/{pub.id}/association/restore/")
        self.assertEqual(restore_res.status_code, 200)
        self.client.force_authenticate(user=None)
        self._assert_visible(pub)

        # Rejecting a pending publication keeps it hidden
        pub_pend = Publication.objects.create(title="Pending Then Rejected", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_pend,
            faculty=self.fac_a,
            author_name="Dr. Visible A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        self._assert_hidden(pub_pend)
        self.client.force_authenticate(user=self.user_a)
        reject_res = self.client.post(f"/api/v1/publications/{pub_pend.id}/association/reject/")
        self.assertEqual(reject_res.status_code, 200)
        self.client.force_authenticate(user=None)
        self._assert_hidden(pub_pend)


class Fix2ManualReuseAuthorPositionIntegrityTests(TestCase):
    """Regression tests for Fix 2: manual reuse author-position integrity."""

    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_alice = User.objects.create_user(
            email="alice.sharma@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_bob = User.objects.create_user(
            email="bob.mehta@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_anil = User.objects.create_user(
            email="anil.sharma@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )

        self.fac_alice = FacultyProfile.objects.create(
            user=self.user_alice, department=self.dept, full_name="Alice Sharma", designation="Professor"
        )
        self.fac_bob = FacultyProfile.objects.create(
            user=self.user_bob, department=self.dept, full_name="Bob Mehta", designation="Associate Professor"
        )
        self.fac_anil = FacultyProfile.objects.create(
            user=self.user_anil, department=self.dept, full_name="Anil Sharma", designation="Assistant Professor"
        )

        self.pub = Publication.objects.create(
            title="Distributed Ledger Protocols",
            doi="10.1000/ledger.2025",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        self.slot_bob = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=None,
        )
        self.slot_alice = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Alice Sharma",
            author_position=2,
            approval_status=None,
        )
        self.client = APIClient()

    def _snapshot(self):
        return list(
            PublicationAuthor.objects.filter(publication=self.pub)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )

    def test_matching_name_and_position_links_successfully(self):
        self.client.force_authenticate(user=self.user_alice)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 2, "author_name": "Dr. Alice Sharma"},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.slot_alice.refresh_from_db()
        self.assertEqual(self.slot_alice.faculty_id, self.fac_alice.id)
        self.assertEqual(self.slot_alice.author_name, "Alice Sharma")
        self.assertEqual(self.slot_alice.approval_status, ApprovalStatus.APPROVED)
        self.assertFalse(self.slot_alice.is_removed)

    def test_wrong_name_at_existing_position_is_rejected_without_db_mutation(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_alice)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 1, "author_name": "Alice Sharma"},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_same_surname_different_full_name_is_rejected(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_anil)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 2, "author_name": "Anil Sharma"},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_matching_caller_profile_name_at_different_position_is_rejected(self):
        # Caller is Alice Sharma, selects position 1 (Bob Mehta) without passing author_name
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_alice)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 1},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_slot_already_linked_to_another_faculty_is_rejected(self):
        self.slot_bob.faculty = self.fac_bob
        self.slot_bob.approval_status = ApprovalStatus.APPROVED
        self.slot_bob.save(update_fields=["faculty", "approval_status"])
        before = self._snapshot()

        self.client.force_authenticate(user=self.user_alice)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 1, "author_name": "Bob Mehta"},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_existing_caller_association_preserved_across_all_states(self):
        for initial_status, initial_removed in (
            (ApprovalStatus.APPROVED, False),
            (ApprovalStatus.PENDING, False),
            (ApprovalStatus.REJECTED, False),
            (ApprovalStatus.APPROVED, True),
        ):
            self.slot_alice.faculty = self.fac_alice
            self.slot_alice.approval_status = initial_status
            self.slot_alice.is_removed = initial_removed
            self.slot_alice.save(update_fields=["faculty", "approval_status", "is_removed"])
            before = self._snapshot()

            self.client.force_authenticate(user=self.user_alice)
            res = self.client.post(
                "/api/v1/publications/manual-submit/",
                {"existing_publication_id": str(self.pub.id), "author_position": 2, "author_name": "Alice Sharma"},
                format="json",
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(self._snapshot(), before)

    def test_next_sequential_append_succeeds_and_non_sequential_append_rejected(self):
        # Non-sequential append (position 4 when max is 2) -> 400
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_anil)
        bad_res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 4, "author_name": "Anil Sharma"},
            format="json",
        )
        self.assertEqual(bad_res.status_code, 400)
        self.assertEqual(self._snapshot(), before)

        # Next sequential append (position 3 when max is 2) -> 200
        ok_res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 3, "author_name": "Anil Sharma"},
            format="json",
        )
        self.assertEqual(ok_res.status_code, 200)
        appended = PublicationAuthor.objects.get(publication=self.pub, author_position=3)
        self.assertEqual(appended.faculty_id, self.fac_anil.id)
        self.assertEqual(appended.author_name, "Anil Sharma")
        self.assertEqual(appended.approval_status, ApprovalStatus.APPROVED)


class AuthorNameMatchingForSlotLinkingTests(TestCase):
    """Regression tests for honorific, middle-initial, and punctuation handling during slot linking."""

    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_bhavika = User.objects.create_user(
            email="bhavika.gambhava@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_jatayu = User.objects.create_user(
            email="jatayu.baxi@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_brijesh = User.objects.create_user(
            email="brijesh.bhatt@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )

        self.fac_bhavika = FacultyProfile.objects.create(
            user=self.user_bhavika,
            department=self.dept,
            full_name="Dr. Bhavika M. Gambhava",
            designation="Assistant Professor",
        )
        self.fac_jatayu = FacultyProfile.objects.create(
            user=self.user_jatayu,
            department=self.dept,
            full_name="Prof. Jatayu H. Baxi",
            designation="Professor",
        )
        self.fac_brijesh = FacultyProfile.objects.create(
            user=self.user_brijesh,
            department=self.dept,
            full_name="Brijesh Bhatt",
            designation="Professor",
        )

        self.pub = Publication.objects.create(
            title="Federated Graph Analytics",
            doi="10.1000/fga.2025",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        self.slot_1 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Jatayu Baxi",
            author_position=1,
            approval_status=None,
        )
        self.slot_2 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Brijesh Bhatt",
            author_position=2,
            approval_status=None,
        )
        self.slot_3 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Bhavika Gambhava",
            author_position=3,
            approval_status=None,
        )
        self.slot_4 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Bhavika Patel",
            author_position=4,
            approval_status=None,
        )
        self.slot_5 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Brijesh Gambhava",
            author_position=5,
            approval_status=None,
        )
        self.slot_6 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Bhavika R. Gambhava",
            author_position=6,
            approval_status=None,
        )
        self.client = APIClient()

    def _snapshot(self):
        return list(
            PublicationAuthor.objects.filter(publication=self.pub)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )

    def test_slot_matching_helper_handles_honorifics_and_middle_initials(self):
        from .author_matching import author_names_match_for_slot, normalize_person_name

        self.assertEqual(normalize_person_name("Professor Jatayu H. Baxi"), "jatayu h baxi")
        self.assertTrue(author_names_match_for_slot("Dr. Bhavika M. Gambhava", "Bhavika Gambhava"))
        self.assertTrue(author_names_match_for_slot("Prof. Jatayu H. Baxi", "Jatayu Baxi"))
        self.assertTrue(author_names_match_for_slot("Professor   Jatayu  H.  Baxi", "Jatayu Baxi"))
        self.assertTrue(author_names_match_for_slot("Brijesh Bhatt", "Brijesh Bhatt"))
        self.assertFalse(author_names_match_for_slot("Dr. Bhavika M. Gambhava", "Brijesh Gambhava"))
        self.assertFalse(author_names_match_for_slot("Dr. Bhavika M. Gambhava", "Bhavika Patel"))
        self.assertFalse(author_names_match_for_slot("Dr. Bhavika M. Gambhava", "Bhavika R. Gambhava"))
        self.assertFalse(author_names_match_for_slot("B. Bhatt", "Brijesh Bhatt"))

    def test_honorific_and_middle_initial_links_faculty_and_preserves_canonical_name(self):
        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "existing_publication_id": str(self.pub.id),
                "author_position": 3,
                "author_name": "Dr. Bhavika M. Gambhava",
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.slot_3.refresh_from_db()
        self.fac_bhavika.refresh_from_db()
        self.assertEqual(self.slot_3.faculty_id, self.fac_bhavika.id)
        self.assertEqual(self.slot_3.approval_status, ApprovalStatus.APPROVED)
        self.assertFalse(self.slot_3.is_removed)
        self.assertEqual(self.slot_3.author_name, "Bhavika Gambhava")
        self.assertEqual(self.fac_bhavika.full_name, "Dr. Bhavika M. Gambhava")

    def test_prof_and_middle_initial_without_submitted_author_name_links_successfully(self):
        self.client.force_authenticate(user=self.user_jatayu)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 1},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.slot_1.refresh_from_db()
        self.assertEqual(self.slot_1.faculty_id, self.fac_jatayu.id)
        self.assertEqual(self.slot_1.author_name, "Jatayu Baxi")
        self.assertEqual(self.slot_1.approval_status, ApprovalStatus.APPROVED)

    def test_exact_name_without_initials_links_successfully(self):
        self.client.force_authenticate(user=self.user_brijesh)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "existing_publication_id": str(self.pub.id),
                "author_position": 2,
                "author_name": "Brijesh Bhatt",
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.slot_2.refresh_from_db()
        self.assertEqual(self.slot_2.faculty_id, self.fac_brijesh.id)
        self.assertEqual(self.slot_2.author_name, "Brijesh Bhatt")

    def test_different_first_name_same_surname_is_rejected(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 5},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_same_first_name_different_surname_is_rejected(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 4},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_conflicting_middle_initial_is_rejected(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 6},
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


    def test_wrong_author_position_is_rejected(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "existing_publication_id": str(self.pub.id),
                "author_position": 1,
                "author_name": "Dr. Bhavika M. Gambhava",
            },
            format="json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(self._snapshot(), before)


class AuthorPositionSelfCorrectionTests(TestCase):
    """Regression tests for Option B faculty self-correction of unclaimed author positions."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_bhavika = User.objects.create_user(
            email="bhavika.g@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_other = User.objects.create_user(
            email="jatayu.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_unlinked = User.objects.create_user(
            email="brijesh.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_admin = User.objects.create_user(
            email="admin@ddu.ac.in", password="Password123!", role=UserRole.DEPT_ADMIN, department=self.dept
        )

        self.fac_bhavika = FacultyProfile.objects.create(
            user=self.user_bhavika,
            department=self.dept,
            full_name="Dr. Bhavika M. Gambhava",
            designation="Assistant Professor",
        )
        self.fac_other = FacultyProfile.objects.create(
            user=self.user_other,
            department=self.dept,
            full_name="Prof. Jatayu H. Baxi",
            designation="Professor",
        )
        self.fac_unlinked = FacultyProfile.objects.create(
            user=self.user_unlinked,
            department=self.dept,
            full_name="Brijesh Bhatt",
            designation="Professor",
        )

        self.pub = Publication.objects.create(
            title="Graph Neural Architectures",
            doi="10.1000/gna.2025",
            publication_year=2025,
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )
        self.slot_1 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Jatayu Baxi",
            author_position=1,
            approval_status=None,
        )
        self.slot_2 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_bhavika,
            author_name="External Coauthor",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self.slot_3 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Bhavika Gambhava",
            author_position=3,
            approval_status=None,
        )
        self.slot_4 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Different Person",
            author_position=4,
            approval_status=None,
        )
        self.client = APIClient()

    def _snapshot(self):
        return list(
            PublicationAuthor.objects.filter(publication=self.pub)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )

    def _url(self, pub_id=None):
        return f"/api/v1/publications/{pub_id or self.pub.id}/association/correct-position/"

    def test_successful_correction_and_canonical_data_preservation(self):
        old_slot2_id = self.slot_2.id
        old_slot3_id = self.slot_3.id
        pub_count_before = Publication.objects.count()
        author_count_before = PublicationAuthor.objects.filter(publication=self.pub).count()

        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(self._url(), {"author_position": 3}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["author_position"], 3)
        self.assertEqual(res.data["approval_status"], ApprovalStatus.APPROVED)
        self.assertFalse(res.data["is_removed"])
        self.assertEqual(len(res.data["author_slots"]), 4)

        self.slot_2.refresh_from_db()
        self.slot_3.refresh_from_db()

        self.assertIsNone(self.slot_2.faculty_id)
        self.assertIsNone(self.slot_2.approval_status)
        self.assertFalse(self.slot_2.is_removed)
        self.assertEqual(self.slot_2.author_name, "External Coauthor")
        self.assertEqual(self.slot_2.author_position, 2)
        self.assertEqual(self.slot_2.id, old_slot2_id)

        self.assertEqual(self.slot_3.faculty_id, self.fac_bhavika.id)
        self.assertEqual(self.slot_3.approval_status, ApprovalStatus.APPROVED)
        self.assertFalse(self.slot_3.is_removed)
        self.assertEqual(self.slot_3.author_name, "Bhavika Gambhava")
        self.assertEqual(self.slot_3.author_position, 3)
        self.assertEqual(self.slot_3.id, old_slot3_id)

        self.assertEqual(Publication.objects.count(), pub_count_before)
        self.assertEqual(PublicationAuthor.objects.filter(publication=self.pub).count(), author_count_before)

        # No-op when already at target position
        noop = self.client.post(self._url(), {"author_position": 3}, format="json")
        self.assertEqual(noop.status_code, 200)
        self.assertEqual(noop.data["author_position"], 3)

    def test_approval_status_and_removed_state_preserved(self):
        for status_val, removed_val in (
            (ApprovalStatus.APPROVED, False),
            (ApprovalStatus.PENDING, False),
            (ApprovalStatus.REJECTED, False),
            (ApprovalStatus.APPROVED, True),
            (ApprovalStatus.PENDING, True),
        ):
            self.slot_3.faculty = None
            self.slot_3.approval_status = None
            self.slot_3.is_removed = False
            self.slot_3.save(update_fields=["faculty", "approval_status", "is_removed"])

            self.slot_2.faculty = self.fac_bhavika
            self.slot_2.approval_status = status_val
            self.slot_2.is_removed = removed_val
            self.slot_2.save(update_fields=["faculty", "approval_status", "is_removed"])

            self.client.force_authenticate(user=self.user_bhavika)
            res = self.client.post(self._url(), {"author_position": 3}, format="json")
            self.assertEqual(res.status_code, 200)
            self.slot_3.refresh_from_db()
            self.assertEqual(self.slot_3.faculty_id, self.fac_bhavika.id)
            self.assertEqual(self.slot_3.approval_status, status_val)
            self.assertEqual(self.slot_3.is_removed, removed_val)

    def test_position_correction_succeeds_after_faculty_name_change(self):
        # Faculty profile name changed (e.g., after marriage) from canonical slot_4 author_name
        self.fac_bhavika.full_name = "Dr. Bhavika NewSurname"
        self.fac_bhavika.save(update_fields=["full_name"])

        self.client.force_authenticate(user=self.user_bhavika)
        res = self.client.post(self._url(), {"author_position": 4}, format="json")
        self.assertEqual(res.status_code, 200)
        self.slot_2.refresh_from_db()
        self.slot_4.refresh_from_db()
        self.assertIsNone(self.slot_2.faculty_id)
        self.assertEqual(self.slot_4.faculty_id, self.fac_bhavika.id)
        self.assertEqual(self.slot_4.author_name, "Different Person")
        self.assertEqual(self.slot_4.approval_status, ApprovalStatus.APPROVED)

    def test_occupied_position_returns_409_across_all_states(self):
        for occ_status, occ_removed in (
            (ApprovalStatus.PENDING, False),
            (ApprovalStatus.APPROVED, False),
            (ApprovalStatus.REJECTED, False),
            (ApprovalStatus.APPROVED, True),
        ):
            self.slot_1.faculty = self.fac_other
            self.slot_1.approval_status = occ_status
            self.slot_1.is_removed = occ_removed
            self.slot_1.save(update_fields=["faculty", "approval_status", "is_removed"])
            before = self._snapshot()

            self.client.force_authenticate(user=self.user_bhavika)
            res = self.client.post(self._url(), {"author_position": 1}, format="json")
            self.assertEqual(res.status_code, 409)
            self.assertEqual(self._snapshot(), before)

    def test_invalid_inputs_rejected(self):
        before = self._snapshot()
        self.client.force_authenticate(user=self.user_bhavika)
        for payload in (
            {},
            {"author_position": 0},
            {"author_position": -1},
            {"author_position": 99},
            {"author_position": "abc"},
            {"author_position": True},
        ):
            res = self.client.post(self._url(), payload, format="json")
            self.assertEqual(res.status_code, 400)
            self.assertEqual(self._snapshot(), before)

    def test_authorization_and_ownership_enforced(self):
        # Unauthenticated
        res_anon = self.client.post(self._url(), {"author_position": 3}, format="json")
        self.assertEqual(res_anon.status_code, 401)

        # Non-faculty role
        self.client.force_authenticate(user=self.user_admin)
        res_admin = self.client.post(self._url(), {"author_position": 3}, format="json")
        self.assertEqual(res_admin.status_code, 403)

        # Unrelated faculty member (not associated with publication)
        self.client.force_authenticate(user=self.user_unlinked)
        res_unlinked = self.client.post(self._url(), {"author_position": 3}, format="json")
        self.assertEqual(res_unlinked.status_code, 404)

        # Attempting to spoof another faculty_profile_id is ignored / cannot modify someone else's slot
        self.slot_1.faculty = self.fac_other
        self.slot_1.approval_status = ApprovalStatus.PENDING
        self.slot_1.save(update_fields=["faculty", "approval_status"])
        snap_with_other = self._snapshot()

        self.client.force_authenticate(user=self.user_unlinked)
        res_spoof = self.client.post(
            self._url(),
            {"author_position": 3, "faculty_profile_id": str(self.fac_bhavika.id)},
            format="json",
        )
        self.assertEqual(res_spoof.status_code, 404)
        self.assertEqual(self._snapshot(), snap_with_other)


class AuthorPositionConcurrencyTests(TransactionTestCase):
    """Transaction-aware concurrency tests for PostgreSQL row locking on position correction."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="alice.c@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_b = User.objects.create_user(
            email="alice.d@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept, full_name="Alice Patel", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept, full_name="Alice Patel", designation="Assistant Professor"
        )
        self.pub = Publication.objects.create(
            title="Concurrent Slot Resolution",
            doi="10.1000/csr.2025",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_a,
            author_name="Wrong A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_b,
            author_name="Wrong B",
            author_position=2,
            approval_status=ApprovalStatus.PENDING,
        )
        self.target_slot = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Alice Patel",
            author_position=3,
            approval_status=None,
        )

    def test_concurrent_claims_on_same_unclaimed_slot_yield_one_200_and_one_409(self):
        import threading

        barrier = threading.Barrier(2)
        statuses: list[int] = []
        lock = threading.Lock()

        def worker(user):
            connections.close_all()
            client = APIClient()
            client.force_authenticate(user=user)
            try:
                barrier.wait(timeout=10)
                res = client.post(
                    f"/api/v1/publications/{self.pub.id}/association/correct-position/",
                    {"author_position": 3},
                    format="json",
                )
                with lock:
                    statuses.append(res.status_code)
            finally:
                connections.close_all()

        t1 = threading.Thread(target=worker, args=(self.user_a,))
        t2 = threading.Thread(target=worker, args=(self.user_b,))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertEqual(sorted(statuses), [200, 409])
        self.target_slot.refresh_from_db()
        self.assertIn(self.target_slot.faculty_id, {self.fac_a.id, self.fac_b.id})


class Batch1AssociationLifecycleAndSuppressionTests(TestCase):
    """Comprehensive tests for Batch 1: Unclaim, Reject-release, Hide, Restore, and Rediscovery Suppression."""

    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="author.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_b = User.objects.create_user(
            email="author.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_x = User.objects.create_user(
            email="author.x@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )

        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept, full_name="Author A", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept, full_name="Author B", designation="Associate Professor"
        )
        self.fac_x = FacultyProfile.objects.create(
            user=self.user_x, department=self.dept, full_name="Author B", designation="Assistant Professor"
        )

        self.pub = Publication.objects.create(
            title="Unified Lifecycle Study",
            doi="10.1000/uls.2026",
            publication_year=2026,
            metadata_source=MetadataSource.OPENALEX,
        )
        self.slot_1 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_a,
            author_name="Author A",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self.slot_2 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_x,
            author_name="Author B",
            author_position=2,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        self.slot_3 = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Author C",
            author_position=3,
            approval_status=None,
            is_removed=False,
        )
        self.client = APIClient()

    def test_1_to_3_reject_pending_releases_slot_and_allows_correct_faculty_claim(self):
        self.client.force_authenticate(user=self.user_x)
        res = self.client.post(f"/api/v1/publications/{self.pub.id}/association/reject/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["action"], "REJECTED_AND_RELEASED")

        self.slot_2.refresh_from_db()
        self.assertIsNone(self.slot_2.faculty_id)
        self.assertIsNone(self.slot_2.approval_status)
        self.assertFalse(self.slot_2.is_removed)
        self.assertEqual(self.slot_2.updated_by_id, self.user_x.id)
        self.assertEqual(
            self.slot_2.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_x.id), "action": "REJECTED"}],
        )

        # Real Author B can now claim released position 2
        self.client.force_authenticate(user=self.user_b)
        claim_res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 2},
            format="json",
        )
        self.assertEqual(claim_res.status_code, 200)
        self.slot_2.refresh_from_db()
        self.assertEqual(self.slot_2.faculty_id, self.fac_b.id)
        self.assertEqual(self.slot_2.approval_status, ApprovalStatus.APPROVED)
        # X's suppression entry remains intact on slot_2
        self.assertEqual(
            self.slot_2.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_x.id), "action": "REJECTED"}],
        )

    def test_4_to_6_unclaim_works_for_approved_legacy_rejected_and_hidden(self):
        for initial_status, initial_removed in (
            (ApprovalStatus.APPROVED, False),
            (ApprovalStatus.REJECTED, False),
            (ApprovalStatus.APPROVED, True),
        ):
            self.slot_2.faculty = self.fac_x
            self.slot_2.approval_status = initial_status
            self.slot_2.is_removed = initial_removed
            self.slot_2.unclaimed_faculty_ids = []
            self.slot_2.save(
                update_fields=["faculty", "approval_status", "is_removed", "unclaimed_faculty_ids"]
            )

            self.client.force_authenticate(user=self.user_x)
            res = self.client.post(f"/api/v1/publications/{self.pub.id}/association/unclaim/")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.data["action"], "UNCLAIMED")

            self.slot_2.refresh_from_db()
            self.assertIsNone(self.slot_2.faculty_id)
            self.assertIsNone(self.slot_2.approval_status)
            self.assertFalse(self.slot_2.is_removed)
            self.assertEqual(self.slot_2.updated_by_id, self.user_x.id)
            self.assertEqual(
                self.slot_2.unclaimed_faculty_ids,
                [{"faculty_id": str(self.fac_x.id), "action": "UNCLAIMED"}],
            )

    def test_7_to_11_ownership_hide_restore_and_unclaim_isolation(self):
        # X approves slot_2
        self.client.force_authenticate(user=self.user_x)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/").status_code, 200)

        # Unrelated faculty B cannot unclaim or hide X's association
        self.client.force_authenticate(user=self.user_b)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/unclaim/").status_code, 404)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/remove/").status_code, 404)

        # X hides (removes) -> retains faculty_id and APPROVED, blocks B, does NOT add suppression
        self.client.force_authenticate(user=self.user_x)
        hide_res = self.client.post(f"/api/v1/publications/{self.pub.id}/association/remove/")
        self.assertEqual(hide_res.status_code, 200)
        self.slot_2.refresh_from_db()
        self.assertEqual(self.slot_2.faculty_id, self.fac_x.id)
        self.assertEqual(self.slot_2.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(self.slot_2.is_removed)
        self.assertEqual(self.slot_2.unclaimed_faculty_ids, [])
        self.assertEqual(self.slot_2.updated_by_id, self.user_x.id)

        self.client.force_authenticate(user=self.user_b)
        self.assertEqual(
            self.client.post(
                "/api/v1/publications/manual-submit/",
                {"existing_publication_id": str(self.pub.id), "author_position": 2},
                format="json",
            ).status_code,
            400,
        )

        # X restores -> ownership and APPROVED preserved
        self.client.force_authenticate(user=self.user_x)
        rest_res = self.client.post(f"/api/v1/publications/{self.pub.id}/association/restore/")
        self.assertEqual(rest_res.status_code, 200)
        self.slot_2.refresh_from_db()
        self.assertEqual(self.slot_2.faculty_id, self.fac_x.id)
        self.assertEqual(self.slot_2.approval_status, ApprovalStatus.APPROVED)
        self.assertFalse(self.slot_2.is_removed)
        self.assertEqual(self.slot_2.updated_by_id, self.user_x.id)

        # After X unclaims, restore returns 404 and does not restore unclaimed position
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/unclaim/").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/restore/").status_code, 404)
        self.slot_2.refresh_from_db()
        self.assertIsNone(self.slot_2.faculty_id)

    def test_12_to_18_rediscovery_suppression_position_specificity_and_manual_reclaim(self):
        from publications.ingestion import ingest_publication_candidate

        # Distinct names for A, B, and X so co-author matching would normally auto-match X on slot 2
        self.fac_b.full_name = "Distinct B"
        self.fac_b.save(update_fields=["full_name"])
        self.fac_x.full_name = "Dr. Xavier Shah"
        self.fac_x.save(update_fields=["full_name"])
        self.slot_2.author_name = "Xavier Shah"
        self.slot_2.faculty = self.fac_x
        self.slot_2.approval_status = ApprovalStatus.PENDING
        self.slot_2.save(update_fields=["author_name", "faculty", "approval_status"])

        # X rejects position 2 -> suppressed on position 2 only
        self.client.force_authenticate(user=self.user_x)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/reject/").status_code, 200)

        # Give X position 3 matching name as well to verify position-specific suppression (14)
        self.slot_3.author_name = "Xavier Shah"
        self.slot_3.save(update_fields=["author_name"])

        # Co-author A re-imports same publication via discovery -> X is NOT recreated on slot 2,
        # suppression stays intact, and slot 1 remains APPROVED (12, 13, 17, 18)
        candidate = {
            "title": "Unified Lifecycle Study",
            "doi": "10.1000/uls.2026",
            "publication_year": 2026,
            "metadata_source": MetadataSource.OPENALEX,
            "authors": [
                {"name": "Author A", "author_position": 1},
                {"name": "Xavier Shah", "author_position": 2},
                {"name": "Other C", "author_position": 3},
            ],
        }
        outcome = ingest_publication_candidate(
            candidate=candidate,
            actor_faculty=self.fac_a,
            actor_user=self.user_a,
            ingestion_mode="DISCOVERY_IMPORT",
            actor_author_position=1,
        )
        self.assertEqual(outcome["action"], "REUSED")
        self.slot_2.refresh_from_db()
        self.assertIsNone(self.slot_2.faculty_id)
        self.assertEqual(
            self.slot_2.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_x.id), "action": "REJECTED"}],
        )

        # Also test X's own discovery import targeting suppressed slot 2 -> does not recreate PENDING or clear suppression
        outcome_x = ingest_publication_candidate(
            candidate=candidate,
            actor_faculty=self.fac_x,
            actor_user=self.user_x,
            ingestion_mode="DISCOVERY_IMPORT",
            actor_author_position=2,
        )
        self.assertEqual(outcome_x["created_associations"], [])
        self.slot_2.refresh_from_db()
        self.assertIsNone(self.slot_2.faculty_id)
        self.assertEqual(
            self.slot_2.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_x.id), "action": "REJECTED"}],
        )

        # Suppression on position 2 does NOT block X on position 3 (14)
        self.client.force_authenticate(user=self.user_x)
        claim_pos3 = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 3},
            format="json",
        )
        self.assertEqual(claim_pos3.status_code, 200)
        self.slot_3.refresh_from_db()
        self.assertEqual(self.slot_3.faculty_id, self.fac_x.id)

        # Unclaim pos 3 and test explicit manual opt-in reclaim on suppressed pos 2 removes only caller's suppression (15, 16)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub.id}/association/unclaim/").status_code, 200)
        other_suppressed_uuid = "11111111-1111-1111-1111-111111111111"
        self.slot_2.unclaimed_faculty_ids = [
            {"faculty_id": other_suppressed_uuid, "action": "LEGACY_DISMISSED"},
            {"faculty_id": str(self.fac_x.id), "action": "UNCLAIMED"},
        ]
        self.slot_2.save(update_fields=["unclaimed_faculty_ids"])

        reclaim_pos2 = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub.id), "author_position": 2},
            format="json",
        )
        self.assertEqual(reclaim_pos2.status_code, 200)
        self.slot_2.refresh_from_db()
        self.assertEqual(self.slot_2.faculty_id, self.fac_x.id)
        self.assertEqual(
            self.slot_2.unclaimed_faculty_ids,
            [{"faculty_id": other_suppressed_uuid, "action": "LEGACY_DISMISSED"}],
        )

    def test_19_to_20_spoofed_faculty_id_and_serializer_exposure_blocked(self):
        # Faculty B cannot spoof X's faculty_profile_id to unclaim X's slot (19)
        self.client.force_authenticate(user=self.user_b)
        res = self.client.post(
            f"/api/v1/publications/{self.pub.id}/association/unclaim/",
            {"faculty_profile_id": str(self.fac_x.id), "faculty": str(self.fac_x.id)},
            format="json",
        )
        self.assertEqual(res.status_code, 404)
        self.slot_2.refresh_from_db()
        self.assertEqual(self.slot_2.faculty_id, self.fac_x.id)

        # Suppression JSON & updated_by are never exposed in public or faculty serializers (20)
        self.client.force_authenticate(user=self.user_x)
        me_list = self.client.get("/api/v1/faculty/me/publications/")
        self.assertEqual(me_list.status_code, 200)
        item = me_list.data["results"][0]
        self.assertNotIn("unclaimed_faculty_ids", item)
        self.assertNotIn("updated_by", item)
        for slot in item["author_slots"]:
            self.assertNotIn("unclaimed_faculty_ids", slot)
        for author in item["publication"]["authors"]:
            self.assertNotIn("unclaimed_faculty_ids", author)

        # Faculty cannot modify unclaimed_faculty_ids via publication metadata PATCH (20)
        patch_res = self.client.patch(
            f"/api/v1/publications/{self.pub.id}/",
            {"unclaimed_faculty_ids": []},
            format="json",
        )
        self.assertEqual(patch_res.status_code, 400)


class Batch1ConcurrencyTests(TransactionTestCase):
    """Transaction-aware concurrency tests for unclaim + claim locking."""

    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_x = User.objects.create_user(
            email="conc.x@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_b = User.objects.create_user(
            email="conc.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_x = FacultyProfile.objects.create(
            user=self.user_x, department=self.dept, full_name="Author B", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept, full_name="Author B", designation="Associate Professor"
        )
        self.pub = Publication.objects.create(
            title="Concurrent Unclaim and Claim",
            doi="10.1000/cuc.2026",
            publication_year=2026,
            metadata_source=MetadataSource.MANUAL,
        )
        self.slot = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.fac_x,
            author_name="Author B",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

    def test_22_concurrent_unclaim_and_claim_maintain_db_integrity(self):
        import threading

        barrier = threading.Barrier(2)
        results: dict[str, int] = {}
        lock = threading.Lock()

        def run_unclaim():
            connections.close_all()
            client = APIClient()
            client.force_authenticate(user=self.user_x)
            try:
                barrier.wait(timeout=10)
                res = client.post(f"/api/v1/publications/{self.pub.id}/association/unclaim/")
                with lock:
                    results["unclaim"] = res.status_code
            finally:
                connections.close_all()

        def run_claim():
            connections.close_all()
            client = APIClient()
            client.force_authenticate(user=self.user_b)
            try:
                barrier.wait(timeout=10)
                res = client.post(
                    "/api/v1/publications/manual-submit/",
                    {"existing_publication_id": str(self.pub.id), "author_position": 1},
                    format="json",
                )
                with lock:
                    results["claim"] = res.status_code
            finally:
                connections.close_all()

        t1 = threading.Thread(target=run_unclaim)
        t2 = threading.Thread(target=run_claim)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertEqual(results["unclaim"], 200)
        self.assertIn(results["claim"], {200, 400})
        self.slot.refresh_from_db()
        if results["claim"] == 200:
            self.assertEqual(self.slot.faculty_id, self.fac_b.id)
            self.assertEqual(self.slot.approval_status, ApprovalStatus.APPROVED)
        else:
            self.assertIsNone(self.slot.faculty_id)
            self.assertIsNone(self.slot.approval_status)
        self.assertEqual(
            self.slot.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_x.id), "action": "UNCLAIMED"}],
        )


class Batch1FollowupDismissedAndReaddTests(TestCase):
    """Tests for Batch 1 Follow-up: structured suppression, my-dismissed list, and explicit re-add."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="fu.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_b = User.objects.create_user(
            email="fu.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_c = User.objects.create_user(
            email="fu.c@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept, full_name="Dr. Alice Shah", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept, full_name="Prof. Bob Mehta", designation="Associate Professor"
        )
        self.fac_c = FacultyProfile.objects.create(
            user=self.user_c, department=self.dept, full_name="Carol Patel", designation="Assistant Professor"
        )

        self.pub_1 = Publication.objects.create(
            title="Dismissed Paper One",
            doi="10.1000/fu.1",
            publication_year=2026,
            venue_name="IEEE Access",
            paper_url="https://example.org/p1",
            metadata_source=MetadataSource.OPENALEX,
        )
        self.p1_slot_1 = PublicationAuthor.objects.create(
            publication=self.pub_1,
            faculty=self.fac_a,
            author_name="Alice Shah",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
        )
        self.p1_slot_2 = PublicationAuthor.objects.create(
            publication=self.pub_1,
            faculty=self.fac_b,
            author_name="Bob Mehta",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
        )

        self.pub_2 = Publication.objects.create(
            title="Legacy Dismissed Paper",
            publication_year=2024,
            venue_name="ACM TOCS",
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
        )
        self.p2_slot_1 = PublicationAuthor.objects.create(
            publication=self.pub_2,
            faculty=None,
            author_name="Alice Shah",
            author_position=1,
            approval_status=None,
            unclaimed_faculty_ids=[str(self.fac_a.id)],  # legacy string format
        )
        self.client = APIClient()

    def test_1_to_9_suppression_actions_and_private_dismissed_list(self):
        # Unauthenticated cannot access my-dismissed
        self.assertEqual(self.client.get("/api/v1/publications/my-dismissed/").status_code, 401)

        # Alice rejects p1_slot_1 -> REJECTED suppression entry
        self.client.force_authenticate(user=self.user_a)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/reject/").status_code, 200)
        self.p1_slot_1.refresh_from_db()
        self.assertEqual(
            self.p1_slot_1.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_a.id), "action": "REJECTED"}],
        )

        # Bob unclaims p1_slot_2 -> UNCLAIMED suppression entry
        self.client.force_authenticate(user=self.user_b)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/unclaim/").status_code, 200)
        self.p1_slot_2.refresh_from_db()
        self.assertEqual(
            self.p1_slot_2.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_b.id), "action": "UNCLAIMED"}],
        )

        # Alice sees her REJECTED and LEGACY_DISMISSED entries, not Bob's
        self.client.force_authenticate(user=self.user_a)
        alice_dismissed = self.client.get("/api/v1/publications/my-dismissed/")
        self.assertEqual(alice_dismissed.status_code, 200)
        self.assertEqual(alice_dismissed.data["count"], 2)
        by_pub = {row["publication_id"]: row for row in alice_dismissed.data["results"]}
        self.assertEqual(by_pub[str(self.pub_1.id)]["action"], "REJECTED")
        self.assertEqual(by_pub[str(self.pub_1.id)]["author_position"], 1)
        self.assertEqual(by_pub[str(self.pub_1.id)]["doi"], "10.1000/fu.1")
        self.assertEqual(by_pub[str(self.pub_1.id)]["paper_url"], "https://example.org/p1")
        self.assertEqual(by_pub[str(self.pub_2.id)]["action"], "LEGACY_DISMISSED")

        # Bob sees only his UNCLAIMED entry (spoofing ?faculty_id= is ignored)
        self.client.force_authenticate(user=self.user_b)
        bob_dismissed = self.client.get(
            f"/api/v1/publications/my-dismissed/?faculty_id={self.fac_a.id}"
        )
        self.assertEqual(bob_dismissed.status_code, 200)
        self.assertEqual(bob_dismissed.data["count"], 1)
        self.assertEqual(bob_dismissed.data["results"][0]["action"], "UNCLAIMED")
        self.assertEqual(bob_dismissed.data["results"][0]["publication_id"], str(self.pub_1.id))

        # Carol sees none
        self.client.force_authenticate(user=self.user_c)
        self.assertEqual(self.client.get("/api/v1/publications/my-dismissed/").data["count"], 0)

    def test_10_to_17_explicit_readd_validation_conflict_and_suppression_isolation(self):
        # Add both Alice and Carol to p1_slot_1 suppression
        self.p1_slot_1.faculty = None
        self.p1_slot_1.approval_status = None
        self.p1_slot_1.unclaimed_faculty_ids = [
            {"faculty_id": str(self.fac_a.id), "action": "REJECTED"},
            {"faculty_id": str(self.fac_c.id), "action": "UNCLAIMED"},
        ]
        self.p1_slot_1.save(update_fields=["faculty", "approval_status", "unclaimed_faculty_ids"])

        # Re-add cannot target another available position (3)
        self.p1_slot_2.faculty = None
        self.p1_slot_2.approval_status = None
        self.p1_slot_2.save(update_fields=["faculty", "approval_status"])
        self.client.force_authenticate(user=self.user_a)
        bad_pos_res = self.client.post(
            f"/api/v1/publications/{self.pub_1.id}/association/re-add/",
            {"author_position": 2},
            format="json",
        )
        self.assertEqual(bad_pos_res.status_code, 400)
        self.p1_slot_2.refresh_from_db()
        self.assertIsNone(self.p1_slot_2.faculty_id)

        # Alice's profile name changed (e.g., after marriage); explicit re-add to original pos 1 succeeds (1)
        self.fac_a.full_name = "Dr. Alice MarriedName"
        self.fac_a.save(update_fields=["full_name"])
        readd_a = self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/re-add/")
        self.assertEqual(readd_a.status_code, 200)
        self.p1_slot_1.refresh_from_db()
        self.assertEqual(self.p1_slot_1.faculty_id, self.fac_a.id)
        self.assertEqual(self.p1_slot_1.author_name, "Alice Shah")
        self.assertEqual(self.p1_slot_1.approval_status, ApprovalStatus.APPROVED)
        self.assertEqual(
            self.p1_slot_1.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_c.id), "action": "UNCLAIMED"}],
        )

        # Attempting to re-add when already linked returns 409 (duplicate prevention)
        self.p1_slot_2.unclaimed_faculty_ids = [
            {"faculty_id": str(self.fac_a.id), "action": "UNCLAIMED"},
        ]
        self.p1_slot_2.save(update_fields=["unclaimed_faculty_ids"])
        dup_res = self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/re-add/")
        self.assertEqual(dup_res.status_code, 409)

        # Clean up temp slot_2 suppression for Alice; Alice's dismissed list no longer contains pub_1
        self.p1_slot_2.unclaimed_faculty_ids = []
        self.p1_slot_2.save(update_fields=["unclaimed_faculty_ids"])
        alice_dismissed = self.client.get("/api/v1/publications/my-dismissed/")
        self.assertEqual(
            [r["publication_id"] for r in alice_dismissed.data["results"]],
            [str(self.pub_2.id)],
        )

        # Bob cannot use Alice's/Carol's suppression record -> 404 (4)
        self.client.force_authenticate(user=self.user_b)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/re-add/").status_code, 404)

        # Carol's original position (pos 1) is occupied by Alice, even though pos 2 is unclaimed -> 409, no mutation (2, 3)
        self.client.force_authenticate(user=self.user_c)
        occ_res = self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/re-add/")
        self.assertEqual(occ_res.status_code, 409)
        self.assertIn("Your original author position is currently occupied", str(occ_res.data))
        self.p1_slot_1.refresh_from_db()
        self.assertEqual(self.p1_slot_1.faculty_id, self.fac_a.id)
        self.assertEqual(
            self.p1_slot_1.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_c.id), "action": "UNCLAIMED"}],
        )

        # Alice hides (removes) pos 1 -> pos 1 stays occupied, Carol still gets 409 (6)
        self.client.force_authenticate(user=self.user_a)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/remove/").status_code, 200)
        self.client.force_authenticate(user=self.user_c)
        still_occ_res = self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/re-add/")
        self.assertEqual(still_occ_res.status_code, 409)

        # Alice explicitly unclaims pos 1 -> pos 1 becomes unclaimed, Carol can re-add her original pos 1 (5)
        self.client.force_authenticate(user=self.user_a)
        self.assertEqual(self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/unclaim/").status_code, 200)
        self.client.force_authenticate(user=self.user_c)
        readd_c = self.client.post(f"/api/v1/publications/{self.pub_1.id}/association/re-add/")
        self.assertEqual(readd_c.status_code, 200)
        self.p1_slot_1.refresh_from_db()
        self.assertEqual(self.p1_slot_1.faculty_id, self.fac_c.id)
        self.assertEqual(self.p1_slot_1.author_name, "Alice Shah")
        self.assertEqual(
            self.p1_slot_1.unclaimed_faculty_ids,
            [{"faculty_id": str(self.fac_a.id), "action": "UNCLAIMED"}],
        )

        # All five My Publications endpoints/filters return clean 200 responses
        for status_q in ("", "PENDING", "APPROVED", "REJECTED"):
            url = "/api/v1/faculty/me/publications/" + (f"?status={status_q}" if status_q else "")
            self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual(self.client.get("/api/v1/publications/my-dismissed/").status_code, 200)


class Batch1FollowupConcurrencyTests(TransactionTestCase):
    """Concurrency test for simultaneous re-add and manual claim on the same slot."""

    def setUp(self):
        _enr_p = patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value={"search_mode": "query", "candidates": [], "warnings": [], "provider_results": [
                {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ]},
        )
        _enr_p.start()
        self.addCleanup(_enr_p.stop)
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_a = User.objects.create_user(
            email="fuc.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_b = User.objects.create_user(
            email="fuc.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept, full_name="Alice Shah", designation="Professor"
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept, full_name="Alice Shah", designation="Associate Professor"
        )
        self.pub = Publication.objects.create(
            title="Concurrent Re-add vs Claim",
            doi="10.1000/fuc.2026",
            publication_year=2026,
            metadata_source=MetadataSource.MANUAL,
        )
        self.slot = PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=None,
            author_name="Alice Shah",
            author_position=1,
            approval_status=None,
            unclaimed_faculty_ids=[{"faculty_id": str(self.fac_a.id), "action": "UNCLAIMED"}],
        )

    def test_18_concurrent_readd_and_claim_prevent_duplicate_associations(self):
        import threading

        barrier = threading.Barrier(2)
        statuses: dict[str, int] = {}
        lock = threading.Lock()

        def run_readd():
            connections.close_all()
            client = APIClient()
            client.force_authenticate(user=self.user_a)
            try:
                barrier.wait(timeout=10)
                res = client.post(f"/api/v1/publications/{self.pub.id}/association/re-add/")
                with lock:
                    statuses["readd"] = res.status_code
            finally:
                connections.close_all()

        def run_claim():
            connections.close_all()
            client = APIClient()
            client.force_authenticate(user=self.user_b)
            try:
                barrier.wait(timeout=10)
                res = client.post(
                    "/api/v1/publications/manual-submit/",
                    {"existing_publication_id": str(self.pub.id), "author_position": 1},
                    format="json",
                )
                with lock:
                    statuses["claim"] = res.status_code
            finally:
                connections.close_all()

        t1 = threading.Thread(target=run_readd)
        t2 = threading.Thread(target=run_claim)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertEqual(Publication.objects.filter(pk=self.pub.pk).count(), 1)
        self.assertEqual(PublicationAuthor.objects.filter(publication=self.pub).count(), 1)
        self.assertIn(200, statuses.values())
        self.assertTrue(
            sorted(statuses.values()) in ([200, 400], [200, 409]),
            f"Unexpected concurrent statuses: {statuses}",
        )
        self.slot.refresh_from_db()
        self.assertFalse(self.slot.is_removed)
        self.assertEqual(self.slot.approval_status, ApprovalStatus.APPROVED)
        self.assertIn(self.slot.faculty_id, {self.fac_a.id, self.fac_b.id})
        if self.slot.faculty_id == self.fac_a.id:
            self.assertEqual(self.slot.unclaimed_faculty_ids, [])
            self.assertEqual(self.slot.updated_by_id, self.user_a.id)
        else:
            self.assertEqual(
                self.slot.unclaimed_faculty_ids,
                [{"faculty_id": str(self.fac_a.id), "action": "UNCLAIMED"}],
            )
