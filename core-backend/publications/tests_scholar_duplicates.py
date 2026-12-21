"""Phase 4A.3.3 tests: Google Scholar preview/import centralized duplicate integration."""

from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


class ScholarCentralizedDuplicateIntegrationTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.user_a = User.objects.create_user(
            email="sch.alice@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
        )

        self.user_b = User.objects.create_user(
            email="sch.bob@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b,
            department=self.dept_it,
            full_name="Bob Mehta",
            designation="Associate Professor",
        )

        self.client = APIClient()
        self.client.force_authenticate(user=self.user_a)

        self.pub_doi = Publication.objects.create(
            title="Keystroke Dynamics and Behavioral Biometrics via Deep Learning",
            doi="10.1000/sch-ksd-2025",
            publication_year=2025,
            venue_name="COMS2",
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_doi,
            faculty=self.fac_b,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_doi,
            faculty=None,
            author_name="Alice Patel",
            author_position=2,
            approval_status=None,
        )

    def test_preview_exposes_centralized_classifications_and_evidence(self):
        records = [
            # 0: Clean EXACT_DOI_MATCH
            {
                "title": self.pub_doi.title,
                "doi": "https://doi.org/10.1000/SCH-KSD-2025",
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": ["Bob Mehta", "Alice Patel"],
            },
            # 1: Discrepant EXACT_DOI_MATCH
            {
                "title": "Completely Different Paper Title",
                "doi": "10.1000/sch-ksd-2025",
                "publication_year": 2019,
                "venue_name": "Wrong Venue",
                "authors": ["Alice Patel"],
            },
            # 2: STRONG_BIBLIOGRAPHIC_MATCH
            {
                "title": self.pub_doi.title,
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": ["Bob Mehta", "Alice Patel"],
            },
            # 3: FUZZY_DUPLICATE_CANDIDATE
            {
                "title": "Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": ["Alice Patel"],
            },
            # 4: NEW
            {
                "title": "Autonomous Underwater Vehicle Routing Algorithms",
                "publication_year": 2025,
                "venue_name": "ICRA",
                "authors": ["Alice Patel"],
            },
        ]

        res = self.client.post("/api/v1/discovery/preview/", {"records": records}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["summary"]["total"], 5)
        self.assertEqual(res.data["summary"]["EXACT_DOI_MATCH"], 2)
        self.assertEqual(res.data["summary"]["STRONG_BIBLIOGRAPHIC_MATCH"], 1)
        self.assertEqual(res.data["summary"]["FUZZY_DUPLICATE_CANDIDATE"], 1)
        self.assertEqual(res.data["summary"]["NEW"], 1)
        self.assertEqual(res.data["summary"]["INVALID"], 0)

        items = res.data["items"]
        self.assertTrue(items[0]["safe_to_reuse"])
        self.assertFalse(items[0]["requires_review"])
        self.assertEqual(items[0]["evidence"]["doi_match"], "EXACT")

        self.assertFalse(items[1]["safe_to_reuse"])
        self.assertTrue(items[1]["requires_review"])
        self.assertIn("TITLE_MISMATCH", items[1]["evidence"]["metadata_discrepancies"])

        self.assertTrue(items[2]["safe_to_reuse"])
        self.assertFalse(items[2]["requires_review"])

        self.assertFalse(items[3]["safe_to_reuse"])
        self.assertTrue(items[3]["requires_review"])
        self.assertIsNotNone(items[3]["evidence"])

        self.assertFalse(items[4]["safe_to_reuse"])
        self.assertFalse(items[4]["requires_review"])

        # Candidate serialization must expose only safe UI fields and never faculty_profile_id
        for item in items[:4]:
            for cand in item["candidates"]:
                self.assertEqual(
                    set(cand.keys()),
                    {"id", "title", "doi", "publication_year", "venue_name", "authors", "evidence"},
                )
                self.assertTrue(len(cand["authors"]) > 0)
                for author in cand["authors"]:
                    self.assertEqual(set(author.keys()), {"author_name", "author_position"})
                    self.assertNotIn("faculty_profile_id", author)

    def test_discrepant_exact_doi_blocked_with_and_without_confirmations(self):
        pub_before = Publication.objects.count()
        discrepant_record = {
            "title": "Completely Different Paper Title",
            "doi": "10.1000/sch-ksd-2025",
            "publication_year": 2019,
            "venue_name": "Wrong Venue",
            "authors": ["Alice Patel"],
        }

        # Without confirmations -> CONFIRMATION_REQUIRED, zero writes
        res_plain = self.client.post(
            "/api/v1/discovery/import/",
            {"records": [discrepant_record], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(res_plain.status_code, 200)
        self.assertEqual(res_plain.data["reused_publications"], 0)
        self.assertEqual(res_plain.data["created_publications"], 0)
        self.assertEqual(res_plain.data["items"][0]["action"], "CONFIRMATION_REQUIRED")
        self.assertEqual(res_plain.data["items"][0]["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(res_plain.data["items"][0]["requires_review"])

        # With confirmed_matches -> HTTP 400
        res_match = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [discrepant_record],
                "confirmed_matches": {"0": str(self.pub_doi.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_match.status_code, 400)
        self.assertIn("confirmed_matches", res_match.data)

        # With confirmed_new_indices -> HTTP 400
        res_new = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [discrepant_record],
                "confirmed_new_indices": [0],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_new.status_code, 400)
        self.assertIn("confirmed_new_indices", res_new.data)
        self.assertEqual(Publication.objects.count(), pub_before)

    def test_clean_doi_strong_match_fuzzy_decisions_and_new_import(self):
        pub_before = Publication.objects.count()

        # 1. Fuzzy without decision -> SKIPPED
        fuzzy_rec = {
            "title": "Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "authors": ["Bob Mehta", "Alice Patel"],
        }
        res_skip = self.client.post(
            "/api/v1/discovery/import/",
            {"records": [fuzzy_rec], "author_positions": {"0": 2}},
            format="json",
        )
        self.assertEqual(res_skip.status_code, 200)
        self.assertEqual(res_skip.data["skipped_unconfirmed_candidates"], 1)
        self.assertEqual(res_skip.data["items"][0]["action"], "SKIPPED")
        self.assertEqual(res_skip.data["items"][0]["classification"], "FUZZY_DUPLICATE_CANDIDATE")

        # 2. Explicit fuzzy reuse -> REUSED_CONFIRMED_FUZZY, preserves Bob's APPROVED + is_removed=True
        res_reuse_fuzzy = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [fuzzy_rec],
                "confirmed_matches": {"0": str(self.pub_doi.id)},
                "author_positions": {"0": 2},
            },
            format="json",
        )
        self.assertEqual(res_reuse_fuzzy.status_code, 200)
        self.assertEqual(res_reuse_fuzzy.data["reused_publications"], 1)
        self.assertEqual(res_reuse_fuzzy.data["items"][0]["action"], "REUSED_CONFIRMED_FUZZY")
        bob_link = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.fac_b)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(bob_link.is_removed)

        # 3. Explicit fuzzy import as new -> CREATED
        res_fuzzy_new = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [fuzzy_rec],
                "confirmed_new_indices": [0],
                "author_positions": {"0": 2},
            },
            format="json",
        )
        self.assertEqual(res_fuzzy_new.status_code, 200)
        self.assertEqual(res_fuzzy_new.data["created_publications"], 1)
        self.assertEqual(Publication.objects.count(), pub_before + 1)

        # 4. Normal new publication import via BibTeX
        bib = (
            "@article{new2025,\n"
            "  title={Quantum Error Correction via Surface Codes},\n"
            "  author={Alice Patel},\n"
            "  year={2025},\n"
            "  journal={Nature Physics}\n"
            "}"
        )
        res_bib = self.client.post(
            "/api/v1/discovery/import/",
            {"bibtex": bib, "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(res_bib.status_code, 200)
        self.assertEqual(res_bib.data["created_publications"], 1)
        self.assertEqual(Publication.objects.count(), pub_before + 2)

    def test_transaction_level_revalidation_blocks_concurrent_conflict_before_write(self):
        from publications.duplicate_engine import classify_candidate as real_classify_candidate

        clean_doi_rec = {
            "title": self.pub_doi.title,
            "doi": "10.1000/sch-ksd-2025",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "abstract": "Must not be written if lock-time check fails.",
            "authors": ["Bob Mehta", "Alice Patel"],
        }

        call_count = {"n": 0}

        def shifting_classify(payload):
            call_count["n"] += 1
            res = real_classify_candidate(payload)
            # Call 1 = outer check in ingest_publication_candidate
            # Call 2 = lock-time check inside transaction.atomic()
            if call_count["n"] >= 2:
                return {
                    **res,
                    "classification": "EXACT_DOI_MATCH",
                    "safe_to_reuse": False,
                    "requires_review": True,
                    "reason": "Simulated concurrent DOI discrepancy under lock.",
                }
            return res

        with patch("publications.ingestion.classify_candidate", side_effect=shifting_classify):
            res = self.client.post(
                "/api/v1/discovery/import/",
                {"records": [clean_doi_rec], "author_positions": {"0": 2}},
                format="json",
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(call_count["n"], 2)
        self.assertEqual(res.data["reused_publications"], 0)
        self.assertEqual(res.data["skipped_unconfirmed_candidates"], 1)
        self.assertEqual(res.data["items"][0]["action"], "CONFIRMATION_REQUIRED")
        self.pub_doi.refresh_from_db()
        self.assertFalse(self.pub_doi.abstract)
        self.assertFalse(
            PublicationAuthor.objects.filter(publication=self.pub_doi, faculty=self.fac_a).exists()
        )
