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

        # 5. Re-importing the same candidate is idempotent and preserves Bob's APPROVED and Alice's PENDING
        self.client.force_authenticate(user=alice_user)
        reimp = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {"candidates": [cand_payload], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(reimp.status_code, 200)
        self.assertEqual(Publication.objects.count(), 1)
        alice_link.refresh_from_db()
        bob_link.refresh_from_db()
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertEqual(alice_link.approval_status, ApprovalStatus.PENDING)
