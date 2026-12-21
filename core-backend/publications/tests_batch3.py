"""Batch 3 tests covering Phases 7, 8, 9, 10 and cross-phase integration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
from django.test import TestCase
from rest_framework.exceptions import ValidationError as DrfValidationError
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.ingestion import ingest_publication_candidate
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


def _mock_httpx(side_effect_or_return):
    fake_client = MagicMock()
    if isinstance(side_effect_or_return, MagicMock):
        fake_client.get.return_value = side_effect_or_return
    elif callable(side_effect_or_return):
        fake_client.get.side_effect = side_effect_or_return
    else:
        fake_client.get.return_value = side_effect_or_return
    cm = MagicMock()
    cm.__enter__.return_value = fake_client
    cm.__exit__.return_value = False
    return cm


def _oa_work_item(
    *,
    oa_id="https://openalex.org/W100",
    title="Historical Cloud Systems",
    doi="10.1000/hist.1",
    year=2022,
    venue="IEEE Cloud",
    authors=None,
):
    return {
        "id": oa_id,
        "title": title,
        "doi": doi,
        "publication_year": year,
        "publication_date": f"{year}-06-01",
        "type": "article",
        "primary_location": {
            "landing_page_url": "https://publisher.example/hist-1",
            "source": {"display_name": venue, "host_organization_name": "IEEE"},
        },
        "abstract_inverted_index": {"Cloud": [0], "systems": [1]},
        "topics": [{"display_name": "Cloud Computing"}],
        "authorships": authors
        or [
            {
                "author": {
                    "id": "https://openalex.org/A5023888391",
                    "display_name": "Alice Sharma",
                    "orcid": None,
                }
            },
            {
                "author": {
                    "id": "https://openalex.org/A1111111111",
                    "display_name": "Bob Mehta",
                    "orcid": None,
                }
            },
            {
                "author": {
                    "id": None,
                    "display_name": "External Collaborator",
                    "orcid": None,
                }
            },
        ],
    }


class Phase7UnifiedIngestionTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.u_a = User.objects.create_user(email="a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_a = FacultyProfile.objects.create(
            user=self.u_a, department=self.dept_ce, full_name="Alice Sharma", designation="Professor"
        )
        self.u_b = User.objects.create_user(email="b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_b = FacultyProfile.objects.create(
            user=self.u_b, department=self.dept_it, full_name="Bob Mehta", designation="Associate Professor"
        )
        self.u_amb1 = User.objects.create_user(email="amb1@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_amb1 = FacultyProfile.objects.create(
            user=self.u_amb1, department=self.dept_ce, full_name="Amit Patel", designation="Assistant Professor"
        )
        self.u_amb2 = User.objects.create_user(email="amb2@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_amb2 = FacultyProfile.objects.create(
            user=self.u_amb2, department=self.dept_it, full_name="Amit Patel", designation="Assistant Professor"
        )
        self.client = APIClient()

    def test_manual_submit_and_discovery_converge_with_state_preservation(self):
        # 1. Manual submit creates canonical pub, APPROVED for submitter, PENDING for confident cross-dept coauthor,
        #    unlinked for external & ambiguous authors
        res = ingest_publication_candidate(
            candidate={
                "title": "Unified Ingestion Paper",
                "doi": "10.1000/unified.1",
                "publication_year": 2024,
                "venue_name": "IEEE Access",
                "abstract": None,
                "metadata_source": MetadataSource.MANUAL,
                "authors": [
                    {"author_name": "Alice Sharma", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 2},
                    {"author_name": "Amit Patel", "author_position": 3},
                    {"author_name": "External Person", "author_position": 4},
                ],
            },
            actor_faculty=self.f_a,
            actor_user=self.u_a,
            ingestion_mode="MANUAL_CREATE",
            actor_author_position=1,
        )
        self.assertEqual(res["action"], "CREATED")
        pub = Publication.objects.get(pk=res["publication_id"])
        self.assertEqual(len(res["ambiguous_authors"]), 1)

        a_link = PublicationAuthor.objects.get(publication=pub, faculty=self.f_a)
        b_link = PublicationAuthor.objects.get(publication=pub, faculty=self.f_b)
        self.assertEqual(a_link.approval_status, ApprovalStatus.APPROVED)
        self.assertEqual(b_link.approval_status, ApprovalStatus.PENDING)
        self.assertEqual(PublicationAuthor.objects.filter(publication=pub, faculty__isnull=True).count(), 2)

        # Simulate faculty A removing and faculty B rejecting
        a_link.is_removed = True
        a_link.save()
        b_link.approval_status = ApprovalStatus.REJECTED
        b_link.save()

        # 2. Re-importing via DISCOVERY_IMPORT (different provider) reuses canonical pub,
        #    fills missing abstract without overwriting venue_name, and preserves A & B states
        res_re = ingest_publication_candidate(
            candidate={
                "title": "Unified Ingestion Paper",
                "doi": "https://doi.org/10.1000/UNIFIED.1",
                "publication_year": 2024,
                "venue_name": "Should Not Overwrite",
                "abstract": "Filled missing abstract",
                "metadata_source": MetadataSource.OPENALEX,
                "authors": [
                    {"author_name": "Alice Sharma", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 2},
                ],
            },
            actor_faculty=self.f_a,
            actor_user=self.u_a,
            ingestion_mode="DISCOVERY_IMPORT",
            actor_author_position=1,
        )
        self.assertEqual(res_re["action"], "REUSED")
        self.assertEqual(res_re["publication_id"], str(pub.id))
        self.assertEqual(Publication.objects.count(), 1)

        pub.refresh_from_db()
        self.assertEqual(pub.venue_name, "IEEE Access")
        self.assertEqual(pub.abstract, "Filled missing abstract")
        a_link.refresh_from_db()
        b_link.refresh_from_db()
        self.assertEqual(a_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(a_link.is_removed)
        self.assertEqual(b_link.approval_status, ApprovalStatus.REJECTED)

    def test_fuzzy_confirmation_doi_conflict_and_rollback_safety(self):
        existing = Publication.objects.create(
            title="Fuzzy Ingestion Target",
            doi="10.1000/fuzz.1",
            publication_year=2024,
            venue_name="ICML",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=existing, faculty=self.f_a, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.APPROVED
        )

        # Fuzzy candidate requires explicit confirmation
        res_fuzzy = ingest_publication_candidate(
            candidate={
                "title": "Fuzzy Ingestion Targets",
                "doi": None,
                "publication_year": 2024,
                "venue_name": "ICML",
                "authors": [{"author_name": "Alice Sharma", "author_position": 1}],
            },
            actor_faculty=self.f_b,
            actor_user=self.u_b,
            ingestion_mode="DISCOVERY_IMPORT",
        )
        self.assertEqual(res_fuzzy["action"], "CONFIRMATION_REQUIRED")
        self.assertTrue(res_fuzzy["requires_confirmation"])
        self.assertEqual(Publication.objects.count(), 1)

        # Conflicting DOI rejected even when confirmed_publication_id supplied
        with self.assertRaises(DrfValidationError):
            ingest_publication_candidate(
                candidate={
                    "title": "Fuzzy Ingestion Target",
                    "doi": "10.1000/conflict",
                    "publication_year": 2024,
                    "authors": [{"author_name": "Bob Mehta", "author_position": 1}],
                },
                actor_faculty=self.f_b,
                actor_user=self.u_b,
                ingestion_mode="DISCOVERY_IMPORT",
                confirmed_publication_id=existing.id,
            )

        # Rollback on DB failure during creation leaves zero partial records
        with patch.object(PublicationAuthor.objects, "create", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                ingest_publication_candidate(
                    candidate={
                        "title": "Rollback Test Paper",
                        "doi": "10.1000/rollback",
                        "publication_year": 2024,
                        "authors": [{"author_name": "Alice Sharma", "author_position": 1}],
                    },
                    actor_faculty=self.f_a,
                    actor_user=self.u_a,
                    ingestion_mode="MANUAL_CREATE",
                    actor_author_position=1,
                )
        self.assertFalse(Publication.objects.filter(normalized_doi="10.1000/rollback").exists())


class Phase8PendingCoauthorRequestsTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.u_a = User.objects.create_user(email="p8a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_a = FacultyProfile.objects.create(
            user=self.u_a, department=self.dept_ce, full_name="Faculty A", designation="Professor"
        )
        self.u_b = User.objects.create_user(email="p8b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_b = FacultyProfile.objects.create(
            user=self.u_b, department=self.dept_ce, full_name="Faculty B", designation="Associate Professor"
        )
        self.pub = Publication.objects.create(
            title="Coauthored Pending Paper", publication_year=2024, metadata_source=MetadataSource.OPENALEX
        )
        self.link_a = PublicationAuthor.objects.create(
            publication=self.pub, faculty=self.f_a, author_name="Faculty A", author_position=1, approval_status=ApprovalStatus.PENDING
        )
        self.link_b = PublicationAuthor.objects.create(
            publication=self.pub, faculty=self.f_b, author_name="Faculty B", author_position=2, approval_status=ApprovalStatus.APPROVED
        )
        self.client = APIClient()

    def test_pending_filter_isolation_and_independent_approval_rejection(self):
        # Unauthenticated rejected
        self.assertEqual(self.client.get("/api/v1/faculty/me/publications/?status=PENDING").status_code, 401)

        # Faculty A sees only their own PENDING association
        self.client.force_authenticate(user=self.u_a)
        res_a = self.client.get("/api/v1/faculty/me/publications/?status=PENDING")
        self.assertEqual(res_a.status_code, 200)
        self.assertEqual(res_a.data["count"], 1)
        self.assertEqual(res_a.data["results"][0]["approval_status"], ApprovalStatus.PENDING)
        # Private association statuses of other coauthors must not be leaked
        for author in res_a.data["results"][0]["publication"]["authors"]:
            self.assertNotIn("approval_status", author)
            self.assertNotIn("is_removed", author)

        # Faculty B has 0 PENDING associations
        self.client.force_authenticate(user=self.u_b)
        res_b = self.client.get("/api/v1/faculty/me/publications/?status=PENDING")
        self.assertEqual(res_b.status_code, 200)
        self.assertEqual(res_b.data["count"], 0)

        # Invalid status rejected
        self.assertEqual(self.client.get("/api/v1/faculty/me/publications/?status=BOGUS").status_code, 400)

        # Faculty A approves own association; Faculty B's remains untouched
        self.client.force_authenticate(user=self.u_a)
        app_res = self.client.post(f"/api/v1/publications/{self.pub.id}/association/approve/")
        self.assertEqual(app_res.status_code, 200)
        self.link_a.refresh_from_db()
        self.link_b.refresh_from_db()
        self.assertEqual(self.link_a.approval_status, ApprovalStatus.APPROVED)
        self.assertEqual(self.link_b.approval_status, ApprovalStatus.APPROVED)

        # Pending list for A now excludes the approved association
        self.assertEqual(self.client.get("/api/v1/faculty/me/publications/?status=PENDING").data["count"], 0)


class Phase9And10AndCrossPhaseTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")
        self.super_admin = User.objects.create_user(
            email="super.b3@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin_ce = User.objects.create_user(
            email="admin.ce.b3@ddu.ac.in", password="Password123!", role=UserRole.DEPT_ADMIN, department=self.dept_ce
        )
        self.u_co = User.objects.create_user(email="bob.b3@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_co = FacultyProfile.objects.create(
            user=self.u_co, department=self.dept_it, full_name="Bob Mehta", designation="Associate Professor"
        )
        self.client = APIClient()

    def test_onboarding_post_commit_trigger_isolation_retry_and_permissions(self):
        # 1. Invalid onboarding does NOT trigger discovery
        self.client.force_authenticate(user=self.dept_admin_ce)
        with patch("publications.discovery.preview_faculty_works_discovery") as mock_disc:
            with self.captureOnCommitCallbacks(execute=True):
                bad_res = self.client.post(
                    "/api/v1/admin/faculty/",
                    {"email": "not-an-email", "full_name": "Bad", "designation": "Prof"},
                    format="json",
                )
            self.assertEqual(bad_res.status_code, 400)
            mock_disc.assert_not_called()

        # 2. Provider timeout during post-commit discovery does NOT roll back the committed faculty account
        with patch(
            "publications.discovery.preview_faculty_works_discovery",
            side_effect=httpx.TimeoutException("provider timeout"),
        ) as mock_timeout:
            with self.captureOnCommitCallbacks(execute=True):
                res_ok = self.client.post(
                    "/api/v1/admin/faculty/",
                    {
                        "email": "new.fac@ddu.ac.in",
                        "password": "Password123!",
                        "full_name": "Alice Sharma",
                        "designation": "Professor",
                        "openalex_id": "A5023888391",
                    },
                    format="json",
                )
        self.assertEqual(res_ok.status_code, 201)
        mock_timeout.assert_called_once()
        new_fac = FacultyProfile.objects.get(user__email="new.fac@ddu.ac.in")
        self.assertTrue(new_fac.is_active)

        # 3. Admin retry endpoint permissions & scoping
        it_user = User.objects.create_user(email="it.b3@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        it_fac = FacultyProfile.objects.create(
            user=it_user, department=self.dept_it, full_name="IT Prof", designation="Professor"
        )
        # Cross-dept DEPT_ADMIN -> 404
        self.assertEqual(
            self.client.post(f"/api/v1/admin/faculty/{it_fac.id}/discover-works/", {}, format="json").status_code,
            404,
        )
        # Own-dept DEPT_ADMIN -> 200
        own_retry = self.client.post(f"/api/v1/admin/faculty/{new_fac.id}/discover-works/", {}, format="json")
        self.assertEqual(own_retry.status_code, 200)
        # FACULTY -> 403
        self.client.force_authenticate(user=it_user)
        self.assertEqual(
            self.client.post(f"/api/v1/admin/faculty/{it_fac.id}/discover-works/", {}, format="json").status_code,
            403,
        )
        # SUPER_ADMIN -> 200 across departments
        self.client.force_authenticate(user=self.super_admin)
        self.assertEqual(
            self.client.post(f"/api/v1/admin/faculty/{it_fac.id}/discover-works/", {}, format="json").status_code,
            200,
        )

    def test_cross_phase_onboarding_legacy_discovery_import_and_independent_approval(self):
        # 1. Dept admin creates new faculty account
        self.client.force_authenticate(user=self.dept_admin_ce)
        with patch("publications.discovery.preview_faculty_works_discovery") as mock_init:
            mock_init.return_value = {"status": "EMPTY", "message": None, "summary": {"total": 0}, "warnings": []}
            with self.captureOnCommitCallbacks(execute=True):
                create_res = self.client.post(
                    "/api/v1/admin/faculty/",
                    {
                        "email": "alice.b3@ddu.ac.in",
                        "password": "Password123!",
                        "full_name": "Alice Sharma",
                        "designation": "Professor",
                        "openalex_id": "A5023888391",
                    },
                    format="json",
                )
        self.assertEqual(create_res.status_code, 201)
        alice_user = User.objects.get(email="alice.b3@ddu.ac.in")
        alice_prof = alice_user.faculty_profile

        # 2. Alice previews historical OpenAlex works
        def fake_get(url, params=None):
            r = MagicMock(status_code=200)
            if "api.openalex.org/authors/" in url:
                r.json.return_value = {
                    "id": "https://openalex.org/A5023888391",
                    "display_name": "Alice Sharma",
                    "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                }
            else:
                r.json.return_value = {"results": [_oa_work_item()], "meta": {"next_cursor": None}}
            return r

        cm = _mock_httpx(fake_get)
        self.client.force_authenticate(user=alice_user)
        with patch("faculty.identifiers.httpx.Client", return_value=cm):
            with patch("publications.providers.httpx.Client", return_value=cm):
                prev_res = self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")
        self.assertEqual(prev_res.status_code, 200)
        self.assertEqual(prev_res.data["summary"]["total"], 1)
        # Preview created 0 DB rows
        self.assertEqual(Publication.objects.count(), 0)

        # 3. Alice selects and imports the historical candidate via Phase 9 -> Phase 7
        cand_payload = prev_res.data["candidates"][0]["candidate"]
        imp_res = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {"candidates": [cand_payload], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(imp_res.status_code, 200)
        self.assertEqual(imp_res.data["summary"]["created_publications"], 1)

        pub = Publication.objects.get(normalized_doi="10.1000/hist.1")
        alice_link = PublicationAuthor.objects.get(publication=pub, faculty=alice_prof)
        bob_link = PublicationAuthor.objects.get(publication=pub, faculty=self.f_co)
        self.assertEqual(alice_link.approval_status, ApprovalStatus.PENDING)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.PENDING)
        self.assertEqual(PublicationAuthor.objects.filter(publication=pub, faculty__isnull=True).count(), 1)

        # 4. Bob (in IT dept) logs in, sees his pending request, and approves only his own
        self.client.force_authenticate(user=self.u_co)
        bob_pending = self.client.get("/api/v1/faculty/me/publications/?status=PENDING")
        self.assertEqual(bob_pending.data["count"], 1)
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub.id}/association/approve/").status_code, 200)

        alice_link.refresh_from_db()
        bob_link.refresh_from_db()
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertEqual(alice_link.approval_status, ApprovalStatus.PENDING)


class Batch3RemediationRegressionTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")
        self.u_a = User.objects.create_user(email="b3r.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_a = FacultyProfile.objects.create(
            user=self.u_a, department=self.dept_ce, full_name="Alice Sharma", designation="Professor"
        )
        self.u_b = User.objects.create_user(email="b3r.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_b = FacultyProfile.objects.create(
            user=self.u_b, department=self.dept_it, full_name="Bob Mehta", designation="Associate Professor"
        )
        self.u_amb1 = User.objects.create_user(email="b3r.amb1@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_amb1 = FacultyProfile.objects.create(
            user=self.u_amb1, department=self.dept_ce, full_name="Kiran Joshi", designation="Assistant Professor"
        )
        self.u_amb2 = User.objects.create_user(email="b3r.amb2@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f_amb2 = FacultyProfile.objects.create(
            user=self.u_amb2, department=self.dept_it, full_name="Kiran Joshi", designation="Assistant Professor"
        )
        self.client = APIClient()

    def test_misplaced_discover_works_removed_from_identifier_verify_view(self):
        from faculty.views import AdminFacultyViewSet, FacultyIdentifierVerifyView

        self.assertFalse(hasattr(FacultyIdentifierVerifyView, "discover_works"))
        self.assertTrue(hasattr(AdminFacultyViewSet, "discover_works"))

    def test_bibtex_and_json_imports_use_unified_ingestion_and_reused_coauthor_reconciliation(self):
        self.client.force_authenticate(user=self.u_a)

        # 1. BibTeX import creates canonical publication, links cross-dept confident coauthor PENDING,
        #    and leaves ambiguous coauthor unlinked.
        bib = (
            "@article{k1,\n"
            "  title={Unified BibTeX Paper},\n"
            "  author={Alice Sharma and Bob Mehta and Kiran Joshi},\n"
            "  year={2024},\n"
            "  journal={IEEE Access},\n"
            "  doi={10.1000/bib.1}\n"
            "}"
        )
        res_bib = self.client.post(
            "/api/v1/discovery/import/",
            {"bibtex": bib, "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(res_bib.status_code, 200)
        self.assertEqual(res_bib.data["created_publications"], 1)
        pub = Publication.objects.get(normalized_doi="10.1000/bib.1")
        self.assertEqual(
            PublicationAuthor.objects.get(publication=pub, faculty=self.f_a).approval_status,
            ApprovalStatus.APPROVED if False else ApprovalStatus.PENDING,
        )
        self.assertEqual(
            PublicationAuthor.objects.get(publication=pub, faculty=self.f_b).approval_status,
            ApprovalStatus.PENDING,
        )
        self.assertIsNone(PublicationAuthor.objects.get(publication=pub, author_position=3).faculty)

        # 2. Reused publication co-author reconciliation: create existing pub with unlinked Bob Mehta slot
        pub_reused = Publication.objects.create(
            title="Reused Coauthor Target",
            doi="10.1000/reused.co",
            publication_year=2024,
            venue_name="Existing Venue",
            abstract=None,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=pub_reused, faculty=None, author_name="Alice Sharma", author_position=1
        )
        PublicationAuthor.objects.create(
            publication=pub_reused, faculty=None, author_name="Bob Mehta", author_position=2
        )
        PublicationAuthor.objects.create(
            publication=pub_reused, faculty=None, author_name="Kiran Joshi", author_position=3
        )

        # Conflicting venue on EXACT_DOI_MATCH must block automatic reuse (CONFIRMATION_REQUIRED)
        res_conflict = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Reused Coauthor Target",
                        "doi": "10.1000/reused.co",
                        "publication_year": 2024,
                        "venue_name": "Should Not Overwrite",
                        "abstract": "Enriched abstract",
                        "authors": ["Alice Sharma", "Bob Mehta", "Kiran Joshi"],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_conflict.status_code, 200)
        self.assertEqual(res_conflict.data["reused_publications"], 0)
        self.assertEqual(res_conflict.data["items"][0]["action"], "CONFIRMATION_REQUIRED")
        pub_reused.refresh_from_db()
        self.assertEqual(pub_reused.venue_name, "Existing Venue")
        self.assertFalse(pub_reused.abstract)

        # Clean structured JSON reuse -> fills missing abstract, preserves Existing Venue,
        # links Alice (position 1) PENDING AND confidently matched Bob (position 2) PENDING, leaves Kiran unlinked!
        res_json = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Reused Coauthor Target",
                        "doi": "10.1000/reused.co",
                        "publication_year": 2024,
                        "venue_name": "Existing Venue",
                        "abstract": "Enriched abstract",
                        "authors": ["Alice Sharma", "Bob Mehta", "Kiran Joshi"],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_json.status_code, 200)
        self.assertEqual(res_json.data["reused_publications"], 1)
        pub_reused.refresh_from_db()
        self.assertEqual(pub_reused.venue_name, "Existing Venue")
        self.assertEqual(pub_reused.abstract, "Enriched abstract")
        self.assertEqual(
            PublicationAuthor.objects.get(publication=pub_reused, faculty=self.f_a).approval_status,
            ApprovalStatus.PENDING,
        )
        self.assertEqual(
            PublicationAuthor.objects.get(publication=pub_reused, faculty=self.f_b).approval_status,
            ApprovalStatus.PENDING,
        )
        self.assertIsNone(PublicationAuthor.objects.get(publication=pub_reused, author_position=3).faculty)

    def test_ingestion_author_validation_and_boolean_position_rejection(self):
        # Duplicate, non-sequential, out-of-range, and boolean author positions rejected
        invalid_cases = [
            {
                "authors": [
                    {"author_name": "Alice Sharma", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 1},
                ],
                "actor_pos": 1,
            },
            {
                "authors": [
                    {"author_name": "Alice Sharma", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 3},
                ],
                "actor_pos": 1,
            },
            {
                "authors": [{"author_name": "Alice Sharma", "author_position": 1}],
                "actor_pos": 2,
            },
            {
                "authors": [{"author_name": "Alice Sharma", "author_position": True}],
                "actor_pos": 1,
            },
            {
                "authors": [{"author_name": "Alice Sharma", "author_position": 1}],
                "actor_pos": True,
            },
            {
                "authors": [
                    {"author_name": "Alice Sharma", "author_position": 1, "faculty_profile_id": str(self.f_b.id)},
                    {"author_name": "Bob Mehta", "author_position": 2, "faculty_profile_id": str(self.f_b.id)},
                ],
                "actor_pos": None,
            },
        ]
        for case in invalid_cases:
            with self.assertRaises(DrfValidationError):
                ingest_publication_candidate(
                    candidate={
                        "title": "Invalid Author Case",
                        "publication_year": 2024,
                        "authors": case["authors"],
                    },
                    actor_faculty=self.f_a,
                    actor_user=self.u_a,
                    ingestion_mode="MANUAL_CREATE",
                    actor_author_position=case["actor_pos"],
                )

        # API rejects boolean, 0, and negative author_positions on /discovery/faculty-works/import/
        self.client.force_authenticate(user=self.u_a)
        cand = {
            "title": "Boolean Position Guard",
            "publication_year": 2024,
            "authors": [{"name": "Alice Sharma", "author_position": 1}],
        }
        for bad_pos in (True, False, 0, -1):
            res = self.client.post(
                "/api/v1/discovery/faculty-works/import/",
                {"candidates": [cand], "author_positions": {"0": bad_pos}},
                format="json",
            )
            self.assertEqual(res.status_code, 400)

    def test_automatic_import_security_confirmation_validation_and_batch_isolation(self):
        import uuid

        unrelated_pub = Publication.objects.create(
            title="Completely Unrelated Paper",
            publication_year=2020,
            metadata_source=MetadataSource.MANUAL,
        )
        fuzzy_pub = Publication.objects.create(
            title="Deep Graph Networks",
            publication_year=2024,
            venue_name="ICML",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=fuzzy_pub, faculty=None, author_name="External One", author_position=1
        )

        self.client.force_authenticate(user=self.u_a)
        cand_fuzzy = {
            "title": "Deep Graph Network",
            "publication_year": 2024,
            "venue_name": "ICML",
            "authors": [
                {"name": "Alice Sharma", "author_position": 1},
                # Tampered arbitrary faculty_profile_id for f_amb1 must be ignored by server!
                {"name": "Random Collaborator", "author_position": 2, "faculty_profile_id": str(self.f_amb1.id)},
            ],
        }

        # 1. Arbitrary unrelated publication UUID in confirmed_matches -> 400
        res_arb = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [cand_fuzzy],
                "confirmed_matches": {"0": str(unrelated_pub.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_arb.status_code, 400)

        # 2. Nonexistent UUID in confirmed_matches -> 400
        res_missing = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [cand_fuzzy],
                "confirmed_matches": {"0": str(uuid.uuid4())},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_missing.status_code, 400)

        # 3. confirmed_new_indices creates distinct publication AND strips tampered faculty_profile_id
        #    while batch continues even if another item is invalid
        bad_cand = {"title": "", "publication_year": 2024, "authors": [{"name": "Alice Sharma"}]}
        res_batch = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [cand_fuzzy, bad_cand],
                "confirmed_new_indices": [0],
                "author_positions": {"0": 1, "1": 1},
            },
            format="json",
        )
        self.assertEqual(res_batch.status_code, 200)
        self.assertEqual(res_batch.data["summary"]["created_publications"], 1)
        self.assertEqual(res_batch.data["summary"]["errors"], 1)

        created_pub = Publication.objects.get(title="Deep Graph Network")
        self.assertTrue(PublicationAuthor.objects.filter(publication=created_pub, faculty=self.f_a).exists())
        # Tampered f_amb1 was NOT attached!
        self.assertFalse(PublicationAuthor.objects.filter(publication=created_pub, faculty=self.f_amb1).exists())

    def test_reimport_idempotency_preserves_all_association_states(self):
        pub = Publication.objects.create(
            title="Idempotent State Preservation Paper",
            doi="10.1000/idem.b3",
            publication_year=2024,
            venue_name="IEEE Access",
            metadata_source=MetadataSource.OPENALEX,
        )
        link_a = PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.f_a,
            author_name="Alice Sharma",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        link_b = PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.f_b,
            author_name="Bob Mehta",
            author_position=2,
            approval_status=ApprovalStatus.REJECTED,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=None,
            author_name="External Collaborator",
            author_position=3,
            approval_status=None,
        )

        self.client.force_authenticate(user=self.u_a)
        cand_payload = {
            "title": "Idempotent State Preservation Paper",
            "doi": "10.1000/idem.b3",
            "publication_year": 2024,
            "venue_name": "IEEE Access",
            "authors": [
                {"name": "Alice Sharma", "author_position": 1},
                {"name": "Bob Mehta", "author_position": 2},
                {"name": "External Collaborator", "author_position": 3},
            ],
        }
        reimp = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {"candidates": [cand_payload], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(reimp.status_code, 200)
        self.assertEqual(Publication.objects.filter(normalized_doi="10.1000/idem.b3").count(), 1)
        link_a.refresh_from_db()
        link_b.refresh_from_db()
        self.assertEqual(link_a.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(link_a.is_removed)
        self.assertEqual(link_b.approval_status, ApprovalStatus.REJECTED)
        self.assertFalse(link_b.is_removed)

    def test_reused_pub_author_position_integrity_and_rollback(self):
        pub = Publication.objects.create(
            title="Reordered Author Integrity Paper",
            doi="10.1000/order.1",
            publication_year=2024,
            metadata_source=MetadataSource.MANUAL,
        )
        slot1 = PublicationAuthor.objects.create(
            publication=pub, faculty=None, author_name="Alice Sharma", author_position=1
        )
        slot2 = PublicationAuthor.objects.create(
            publication=pub, faculty=None, author_name="Bob Mehta", author_position=2
        )
        slot3 = PublicationAuthor.objects.create(
            publication=pub, faculty=None, author_name="External Collaborator", author_position=3
        )

        # 1. Reordered candidate author list: Alice tries to confirm position 1 where candidate has Bob Mehta -> rejected
        #    Also supply fillable metadata (abstract, venue_name) to prove full transactional rollback.
        before_pub_meta = (pub.title, pub.abstract, pub.venue_name, pub.last_updated_by_id)
        before_authors = list(
            PublicationAuthor.objects.filter(publication=pub)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )
        with self.assertRaises(DrfValidationError):
            ingest_publication_candidate(
                candidate={
                    "title": "Reordered Author Integrity Paper",
                    "doi": "10.1000/order.1",
                    "publication_year": 2024,
                    "abstract": "Should roll back",
                    "venue_name": "Should roll back",
                    "authors": [
                        {"author_name": "Bob Mehta", "author_position": 1},
                        {"author_name": "Alice Sharma", "author_position": 2},
                        {"author_name": "External Collaborator", "author_position": 3},
                    ],
                },
                actor_faculty=self.f_a,
                actor_user=self.u_a,
                ingestion_mode="DISCOVERY_IMPORT",
                confirmed_publication_id=pub.id,
                actor_author_position=1,
            )
        # Canonical publication metadata and author list/states remain completely unchanged
        pub.refresh_from_db()
        self.assertEqual((pub.title, pub.abstract, pub.venue_name, pub.last_updated_by_id), before_pub_meta)
        after_authors = list(
            PublicationAuthor.objects.filter(publication=pub)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )
        self.assertEqual(after_authors, before_authors)

        # 2. Candidate and canonical names match with formatting variation ("Dr. Sharma, Alice") -> succeeds
        res_ok = ingest_publication_candidate(
            candidate={
                "title": "Reordered Author Integrity Paper",
                "doi": "10.1000/order.1",
                "publication_year": 2024,
                "authors": [
                    {"author_name": "Dr. Sharma, Alice", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 2},
                    {"author_name": "External Collaborator", "author_position": 3},
                ],
            },
            actor_faculty=self.f_a,
            actor_user=self.u_a,
            ingestion_mode="DISCOVERY_IMPORT",
            confirmed_publication_id=pub.id,
            actor_author_position=1,
        )
        self.assertEqual(res_ok["action"], "REUSED")
        slot1.refresh_from_db()
        self.assertEqual(slot1.faculty_id, self.f_a.id)
        self.assertEqual(slot1.author_name, "Alice Sharma")

        # 3. Existing slot linked to another faculty (f_a at pos 1) -> f_c confirming pos 1 fails
        u_c = User.objects.create_user(email="b3r.c@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        f_c = FacultyProfile.objects.create(
            user=u_c, department=self.dept_ce, full_name="Charlie Rao", designation="Professor"
        )
        with self.assertRaises(DrfValidationError):
            ingest_publication_candidate(
                candidate={
                    "title": "Reordered Author Integrity Paper",
                    "doi": "10.1000/order.1",
                    "publication_year": 2024,
                    "authors": [
                        {"author_name": "Charlie Rao", "author_position": 1},
                        {"author_name": "Alice Sharma", "author_position": 2},
                    ],
                },
                actor_faculty=f_c,
                actor_user=u_c,
                ingestion_mode="DISCOVERY_IMPORT",
                confirmed_publication_id=pub.id,
                actor_author_position=1,
            )

        # 4. Existing faculty association already present -> no duplicate created
        res_dup = ingest_publication_candidate(
            candidate={
                "title": "Reordered Author Integrity Paper",
                "doi": "10.1000/order.1",
                "publication_year": 2024,
                "authors": [
                    {"author_name": "Alice Sharma", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 2},
                ],
            },
            actor_faculty=self.f_a,
            actor_user=self.u_a,
            ingestion_mode="DISCOVERY_IMPORT",
            confirmed_publication_id=pub.id,
            actor_author_position=1,
        )
        self.assertEqual(res_dup["action"], "REUSED")
        self.assertEqual(PublicationAuthor.objects.filter(publication=pub, faculty=self.f_a).count(), 1)

    def test_automatic_import_publication_date_validation(self):
        import datetime

        self.client.force_authenticate(user=self.u_a)

        # Valid ISO date, null date, and absent publication_date key succeed
        res_valid = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [
                    {
                        "title": "Valid ISO Date Paper",
                        "publication_year": 2024,
                        "publication_date": "2024-05-10",
                        "authors": [{"name": "Alice Sharma", "author_position": 1}],
                    },
                    {
                        "title": "Null Date Paper",
                        "publication_year": 2024,
                        "publication_date": None,
                        "authors": [{"name": "Alice Sharma", "author_position": 1}],
                    },
                    {
                        "title": "Absent Date Key Paper",
                        "publication_year": 2024,
                        "authors": [{"name": "Alice Sharma", "author_position": 1}],
                    },
                ],
                "author_positions": {"0": 1, "1": 1, "2": 1},
            },
            format="json",
        )
        self.assertEqual(res_valid.status_code, 200)
        self.assertEqual(res_valid.data["summary"]["created_publications"], 3)
        self.assertEqual(
            Publication.objects.get(title="Valid ISO Date Paper").publication_date,
            datetime.date(2024, 5, 10),
        )
        self.assertIsNone(Publication.objects.get(title="Null Date Paper").publication_date)
        self.assertIsNone(Publication.objects.get(title="Absent Date Key Paper").publication_date)

        # Invalid format and impossible calendar dates produce item-level ERROR without 500
        res_bad_dates = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [
                    {
                        "title": "Malformed Date Paper",
                        "publication_year": 2024,
                        "publication_date": "10/05/2024",
                        "authors": [{"name": "Alice Sharma", "author_position": 1}],
                    },
                    {
                        "title": "Impossible Calendar Date Paper",
                        "publication_year": 2024,
                        "publication_date": "2024-02-30",
                        "authors": [{"name": "Alice Sharma", "author_position": 1}],
                    },
                ],
                "author_positions": {"0": 1, "1": 1},
            },
            format="json",
        )
        self.assertEqual(res_bad_dates.status_code, 200)
        self.assertEqual(res_bad_dates.data["summary"]["errors"], 2)
        self.assertFalse(Publication.objects.filter(title="Malformed Date Paper").exists())
        self.assertFalse(Publication.objects.filter(title="Impossible Calendar Date Paper").exists())
