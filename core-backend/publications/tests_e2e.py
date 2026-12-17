"""Phase 13 end-to-end lifecycle and regression acceptance tests."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


class Batch4EndToEndLifecycleTests(TestCase):
    """End-to-end integration tests covering Scenarios 1-7 across Phases 1-12."""

    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        self.dept_inactive = Department.objects.create(code="ME", name="Mechanical Engineering", is_active=False)

        self.super_admin = User.objects.create_user(
            email="e2e.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin = User.objects.create_user(
            email="e2e.admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.client = APIClient()

    def test_scenario_1_onboarding_and_provider_failure_isolation(self):
        self.client.force_authenticate(user=self.dept_admin)
        with (
            patch(
                "faculty.views.verify_researcher_identifier",
                return_value={"status": "VERIFIED_MATCH", "identifier": "A5023888391"},
            ),
            patch(
                "publications.providers.OpenAlexClient.fetch_author_works",
                side_effect=httpx.ConnectError("OpenAlex unreachable"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.post(
                "/api/v1/admin/faculty/",
                {
                    "email": "e2e.alice@ddu.ac.in",
                    "password": "TempPassword123!",
                    "full_name": "Alice Sharma",
                    "designation": "Professor",
                    "openalex_id": "A5023888391",
                    "orcid": "0000-0002-1825-0097",
                },
                format="json",
            )

        self.assertEqual(res.status_code, 201)
        self.assertTrue(User.objects.filter(email="e2e.alice@ddu.ac.in").exists())
        self.assertTrue(FacultyProfile.objects.filter(user__email="e2e.alice@ddu.ac.in").exists())

    def test_scenario_2_discovery_nlp_assistance_and_fallback(self):
        user_alice = User.objects.create_user(
            email="e2e.s2.alice@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        FacultyProfile.objects.create(
            user=user_alice,
            department=self.dept_ce,
            full_name="Alice Sharma",
            designation="Professor",
            openalex_id="A5023888391",
        )
        self.client.force_authenticate(user=user_alice)

        sample_works = {
            "status": "OK",
            "candidates": [
                {
                    "title": "Distributed Consensus in Cloud Systems",
                    "doi": "10.1000/e2e.s2.1",
                    "abstract": "Fault-tolerant distributed consensus protocols.",
                    "publication_year": 2025,
                    "publication_date": "2025-03-01",
                    "venue_name": "IEEE Transactions on Cloud Computing",
                    "venue_type": "JOURNAL",
                    "publisher": "IEEE",
                    "keywords": [],
                    "paper_url": "https://doi.org/10.1000/e2e.s2.1",
                    "source_url": "https://openalex.org/W2001",
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [
                        {"name": "A. Sharma", "author_position": 1},
                        {"name": "External Coauthor", "author_position": 2},
                    ],
                }
            ],
            "warnings": [],
        }

        # 1. NLP service available: ambiguous variant remains AMBIGUOUS_MATCH; topic extraction works
        nlp_match_resp = MagicMock()
        nlp_match_resp.raise_for_status.return_value = None
        nlp_match_resp.json.return_value = {
            "author_name": "A. Sharma",
            "ranked_candidates": [
                {
                    "faculty_profile_id": str(user_alice.faculty_profile.id),
                    "full_name": "Alice Sharma",
                    "similarity_score": 0.84,
                    "supporting_signals": ["initial_and_surname_match"],
                }
            ],
            "ambiguous": True,
            "advisory_only": True,
        }
        nlp_topics_resp = MagicMock()
        nlp_topics_resp.raise_for_status.return_value = None
        nlp_topics_resp.json.return_value = {"topics": ["distributed consensus", "cloud systems"]}

        cm_match = MagicMock()
        cm_match.__enter__.return_value.post.return_value = nlp_match_resp
        cm_topics = MagicMock()
        cm_topics.__enter__.return_value.post.return_value = nlp_topics_resp

        with (
            patch(
                "publications.discovery.verify_researcher_identifier",
                return_value={
                    "status": "VERIFIED_MATCH",
                    "identifier": "A5023888391",
                    "normalized_identifier": "A5023888391",
                },
            ),
            patch("publications.discovery.OpenAlexClient.fetch_author_works", return_value=sample_works),
            patch("publications.nlp_client.httpx.Client", return_value=cm_match),
        ):
            preview_res = self.client.post(
                "/api/v1/discovery/faculty-works/",
                {"enrich_incomplete": False},
                format="json",
            )
        self.assertEqual(preview_res.status_code, 200)
        first_author = preview_res.data["candidates"][0]["author_matches"][0]
        self.assertEqual(first_author["outcome"], "AMBIGUOUS_MATCH")
        self.assertTrue(first_author["nlp_assistance"]["available"])

        with patch("publications.nlp_client.httpx.Client", return_value=cm_topics):
            topic_res = self.client.post(
                "/api/v1/publications/extract-topics/",
                {"title": "Distributed Consensus in Cloud Systems"},
                format="json",
            )
        self.assertEqual(topic_res.status_code, 200)
        self.assertEqual(topic_res.data["topics"], ["distributed consensus", "cloud systems"])

        # 2. NLP service down / timed out: deterministic discovery continues safely
        with (
            patch(
                "publications.discovery.verify_researcher_identifier",
                return_value={
                    "status": "VERIFIED_MATCH",
                    "identifier": "A5023888391",
                    "normalized_identifier": "A5023888391",
                },
            ),
            patch("publications.discovery.OpenAlexClient.fetch_author_works", return_value=sample_works),
            patch("publications.nlp_client.httpx.Client", side_effect=httpx.ReadTimeout("timeout")),
        ):
            fallback_preview = self.client.post(
                "/api/v1/discovery/faculty-works/",
                {"enrich_incomplete": False},
                format="json",
            )
        self.assertEqual(fallback_preview.status_code, 200)
        self.assertEqual(
            fallback_preview.data["candidates"][0]["author_matches"][0]["outcome"],
            "AMBIGUOUS_MATCH",
        )

    def test_scenario_3_canonical_deduplication_across_all_ingestion_paths(self):
        user_alice = User.objects.create_user(
            email="e2e.s3.alice@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        fac_alice = FacultyProfile.objects.create(
            user=user_alice, department=self.dept_ce, full_name="Alice Sharma", designation="Professor"
        )
        self.client.force_authenticate(user=user_alice)

        # Path 1: Discovery faculty-works import
        res1 = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [
                    {
                        "title": "Unified Canonical Paper",
                        "doi": "https://doi.org/10.1000/E2E.S3.1",
                        "publication_year": 2025,
                        "venue_name": "IEEE Access",
                        "metadata_source": MetadataSource.OPENALEX,
                        "authors": [
                            {"name": "Alice Sharma", "author_position": 1},
                            {"name": "External Collaborator", "author_position": 2},
                        ],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(Publication.objects.count(), 1)
        pub = Publication.objects.first()

        # Path 2: Manual submit reusing same publication
        res2 = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(pub.id), "author_position": 1, "author_name": "Alice Sharma"},
            format="json",
        )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(Publication.objects.count(), 1)

        # Path 3: BibTeX Discovery Import of the same DOI
        bibtex = (
            "@article{e2e2025,\n"
            "  title={Unified Canonical Paper},\n"
            "  author={Sharma, Alice and Collaborator, External},\n"
            "  year={2025},\n"
            "  doi={10.1000/e2e.s3.1}\n"
            "}"
        )
        res3 = self.client.post(
            "/api/v1/discovery/import/",
            {"bibtex": bibtex, "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(res3.status_code, 200)
        self.assertEqual(Publication.objects.count(), 1)
        self.assertEqual(PublicationAuthor.objects.filter(publication=pub).count(), 2)

    def test_scenario_4_and_5_coauthor_independence_reimport_and_metadata_preservation(self):
        user_a = User.objects.create_user(email="e2e.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        user_b = User.objects.create_user(email="e2e.b@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        user_c = User.objects.create_user(email="e2e.c@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)

        fac_a = FacultyProfile.objects.create(user=user_a, department=self.dept_ce, full_name="Alice One", designation="Professor")
        fac_b = FacultyProfile.objects.create(user=user_b, department=self.dept_ce, full_name="Bob Two", designation="Professor")
        fac_c = FacultyProfile.objects.create(user=user_c, department=self.dept_ce, full_name="Carol Three", designation="Professor")

        # Manual submit by A creates APPROVED for A, PENDING for B and C
        self.client.force_authenticate(user=user_a)
        sub_res = self.client.post(
            "/api/v1/publications/manual-submit/",
            {
                "title": "Coauthor Lifecycle Paper",
                "doi": "10.1000/e2e.s4.1",
                "publication_year": 2025,
                "abstract": "Original curated abstract.",
                "authors": [
                    {"author_name": "Alice One", "author_position": 1, "faculty_profile_id": str(fac_a.id)},
                    {"author_name": "Bob Two", "author_position": 2, "faculty_profile_id": str(fac_b.id)},
                    {"author_name": "Carol Three", "author_position": 3, "faculty_profile_id": str(fac_c.id)},
                ],
            },
            format="json",
        )
        self.assertEqual(sub_res.status_code, 201)
        pub_id = sub_res.data["publication"]["id"]

        # B sees own PENDING association
        self.client.force_authenticate(user=user_b)
        pend_res = self.client.get("/api/v1/faculty/me/publications/?status=PENDING")
        self.assertEqual(pend_res.status_code, 200)
        self.assertEqual([item["publication"]["id"] for item in pend_res.data["results"]], [pub_id])

        # B rejects; C approves then removes and restores
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_id}/association/reject/").status_code, 200)
        self.client.force_authenticate(user=user_c)
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_id}/association/approve/").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_id}/association/remove/").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_id}/association/restore/").status_code, 200)
        # Now remove C again to test re-import preservation of is_removed=True
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_id}/association/remove/").status_code, 200)

        # Faculty A cannot edit canonical metadata directly -> 403; Dept Admin edits canonical metadata
        self.client.force_authenticate(user=user_a)
        self.assertEqual(
            self.client.patch(
                f"/api/v1/publications/{pub_id}/",
                {"title": "Faculty Should Be Blocked"},
                format="json",
            ).status_code,
            403,
        )
        dept_admin = User.objects.create_user(
            email="e2e.deptadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.client.force_authenticate(user=dept_admin)
        patch_res = self.client.patch(
            f"/api/v1/publications/{pub_id}/",
            {"title": "Manually Corrected Title", "venue_name": "Curated Journal"},
            format="json",
        )
        self.assertEqual(patch_res.status_code, 200)
        self.client.force_authenticate(user=user_a)

        # Repeat discovery import with stale metadata -> preserves all states and curated metadata
        reimport_res = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [
                    {
                        "title": "Stale Provider Title",
                        "doi": "10.1000/e2e.s4.1",
                        "publication_year": 2025,
                        "abstract": "Stale provider abstract",
                        "venue_name": "Stale Venue",
                        "metadata_source": MetadataSource.OPENALEX,
                        "authors": [
                            {"name": "Alice One", "author_position": 1},
                            {"name": "Bob Two", "author_position": 2},
                            {"name": "Carol Three", "author_position": 3},
                        ],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(reimport_res.status_code, 200)
        self.assertEqual(Publication.objects.count(), 1)

        pub = Publication.objects.get(pk=pub_id)
        self.assertEqual(pub.title, "Manually Corrected Title")
        self.assertEqual(pub.venue_name, "Curated Journal")
        self.assertEqual(pub.abstract, "Original curated abstract.")

        link_a = PublicationAuthor.objects.get(publication=pub, faculty=fac_a)
        slot_b = PublicationAuthor.objects.get(publication=pub, author_position=2)
        link_c = PublicationAuthor.objects.get(publication=pub, faculty=fac_c)
        self.assertEqual(link_a.approval_status, ApprovalStatus.APPROVED)
        self.assertFalse(link_a.is_removed)
        self.assertIsNone(slot_b.faculty_id)
        self.assertIsNone(slot_b.approval_status)
        self.assertEqual(
            slot_b.unclaimed_faculty_ids,
            [{"faculty_id": str(fac_b.id), "action": "REJECTED"}],
        )
        self.assertEqual(link_c.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(link_c.is_removed)

    def test_scenario_6_duplicate_merge_and_doi_conflict_rollback(self):
        user_a = User.objects.create_user(email="e2e.m.a@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        fac_a = FacultyProfile.objects.create(user=user_a, department=self.dept_ce, full_name="Alice Merge", designation="Professor")

        src = Publication.objects.create(title="Fuzzy Duplicate Paper", publication_year=2025)
        tgt = Publication.objects.create(
            title="Fuzzy Duplicate Paper",
            publication_year=2025,
            doi="10.1000/target.merge",
        )
        PublicationAuthor.objects.create(
            publication=src, faculty=fac_a, author_name="Alice Merge", author_position=1,
            approval_status=ApprovalStatus.APPROVED, is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=tgt, faculty=None, author_name="Alice Merge", author_position=1, approval_status=None
        )

        self.client.force_authenticate(user=self.super_admin)
        merge_res = self.client.post(
            "/api/v1/publications/merge/",
            {"source_publication_id": str(src.id), "target_publication_id": str(tgt.id)},
            format="json",
        )
        self.assertEqual(merge_res.status_code, 200)
        self.assertFalse(Publication.objects.filter(pk=src.id).exists())
        merged_link = PublicationAuthor.objects.get(publication=tgt, faculty=fac_a)
        self.assertEqual(merged_link.approval_status, ApprovalStatus.APPROVED)

        # Conflicting normalized DOI merge -> 400 and zero DB mutations
        conflict_src = Publication.objects.create(
            title="Different DOI Paper", publication_year=2025, doi="10.1000/conflict.merge"
        )
        conflict_res = self.client.post(
            "/api/v1/publications/merge/",
            {"source_publication_id": str(conflict_src.id), "target_publication_id": str(tgt.id)},
            format="json",
        )
        self.assertEqual(conflict_res.status_code, 400)
        self.assertTrue(Publication.objects.filter(pk=conflict_src.id).exists())
        self.assertTrue(Publication.objects.filter(pk=tgt.id).exists())

    def test_scenario_7_public_visibility_regression(self):
        user_act = User.objects.create_user(email="e2e.v.act@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        user_inact = User.objects.create_user(
            email="e2e.v.inact@ddu.ac.in", password="Password123!", role=UserRole.FACULTY, is_active=False
        )
        user_inprof = User.objects.create_user(email="e2e.v.inprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        user_indept = User.objects.create_user(email="e2e.v.indept@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)

        fac_act = FacultyProfile.objects.create(user=user_act, department=self.dept_ce, full_name="Active Vis", designation="Professor")
        fac_inact = FacultyProfile.objects.create(user=user_inact, department=self.dept_ce, full_name="Inactive User Vis", designation="Professor")
        fac_inprof = FacultyProfile.objects.create(user=user_inprof, department=self.dept_ce, full_name="Inactive Prof Vis", designation="Professor", is_active=False)
        fac_indept = FacultyProfile.objects.create(user=user_indept, department=self.dept_inactive, full_name="Inactive Dept Vis", designation="Professor")

        pub_vis = Publication.objects.create(title="Visible Toggle Paper", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=pub_vis, faculty=fac_act, author_name="Active Vis", author_position=1,
            approval_status=ApprovalStatus.PENDING, is_removed=False,
        )
        # Hidden when pending
        self.assertEqual(self.client.get(f"/api/v1/publications/{pub_vis.id}/").status_code, 404)

        # Approve -> becomes visible
        self.client.force_authenticate(user=user_act)
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_vis.id}/association/approve/").status_code, 200)
        self.client.force_authenticate(user=None)
        detail = self.client.get(f"/api/v1/publications/{pub_vis.id}/")
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(len(detail.data["associated_faculty"]), 1)

        # Remove -> becomes hidden
        self.client.force_authenticate(user=user_act)
        self.assertEqual(self.client.post(f"/api/v1/publications/{pub_vis.id}/association/remove/").status_code, 200)
        self.client.force_authenticate(user=None)
        self.assertEqual(self.client.get(f"/api/v1/publications/{pub_vis.id}/").status_code, 404)

        # Inactive user/profile/dept publications stay hidden
        for fac in (fac_inact, fac_inprof, fac_indept):
            p = Publication.objects.create(title=f"Hidden {fac.full_name}", publication_year=2025)
            PublicationAuthor.objects.create(
                publication=p, faculty=fac, author_name=fac.full_name, author_position=1,
                approval_status=ApprovalStatus.APPROVED, is_removed=False,
            )
            self.assertEqual(self.client.get(f"/api/v1/publications/{p.id}/").status_code, 404)
