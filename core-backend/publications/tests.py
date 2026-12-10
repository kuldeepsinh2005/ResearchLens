"""Tests for Module 1 alignment: normalization, backfill, GOOGLE_SCHOLAR, and visibility."""

from importlib import import_module
from unittest.mock import MagicMock, patch

import httpx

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

        # Duplicate normalized title + year (no DOI) rejected with 400 + existing_publication_id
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
        self.assertEqual(dup_title_res.status_code, 400)
        self.assertEqual(str(dup_title_res.data["existing_publication_id"]), str(pub.id))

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
        with patch(
            "publications.models.Publication.objects.create",
            side_effect=IntegrityError('duplicate key value violates unique constraint "uq_publication_normalized_doi"'),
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
            author_name="External Slot",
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

