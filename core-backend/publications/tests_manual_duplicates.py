"""Phase 4A.3.1 tests: Centralized duplicate engine integration in Manual Submit & Enrich."""

from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


class ManualSubmitDuplicateIntegrationTests(TestCase):
    """Focused tests for duplicate preview, enrichment check, submission revalidation, and safety."""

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
        self.user = User.objects.create_user(
            email="msd.fac@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
        )
        self.other_user = User.objects.create_user(
            email="msd.other@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.other_faculty = FacultyProfile.objects.create(
            user=self.other_user,
            department=self.dept,
            full_name="Bob Mehta",
            designation="Assistant Professor",
        )
        self.admin_user = User.objects.create_user(
            email="msd.admin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.client = APIClient()

        self.pub_doi = Publication.objects.create(
            title="Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            publication_year=2025,
            doi="10.1000/msd-bot-2025",
            venue_name="COMS2",
            metadata_source=MetadataSource.CROSSREF,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_doi,
            faculty=self.other_faculty,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_doi,
            faculty=None,
            author_name="Alice Patel",
            author_position=2,
        )

    def _base_payload(self, **overrides):
        data = {
            "title": "Brand New Unique Research Paper",
            "publication_year": 2024,
            "venue_name": "IEEE Venue",
            "metadata_source": MetadataSource.MANUAL,
            "authors": [
                {
                    "author_name": "Alice Patel",
                    "author_position": 1,
                    "faculty_profile_id": str(self.faculty.id),
                }
            ],
        }
        data.update(overrides)
        return data

    def test_permissions_and_input_validation(self):
        self.assertEqual(
            self.client.post("/api/v1/publications/duplicates/preview/", {"title": "Test"}, format="json").status_code,
            401,
        )
        self.client.force_authenticate(user=self.admin_user)
        self.assertEqual(
            self.client.post("/api/v1/publications/duplicates/preview/", {"title": "Test"}, format="json").status_code,
            403,
        )
        self.client.force_authenticate(user=self.user)
        # Missing both title and doi -> 400
        self.assertEqual(
            self.client.post("/api/v1/publications/duplicates/preview/", {}, format="json").status_code,
            400,
        )

    def test_preview_and_submit_exact_doi_clean_and_discrepancy_and_response_safety(self):
        self.client.force_authenticate(user=self.user)

        # Clean exact DOI match -> safe_to_reuse=True, requires_review=False, no faculty_profile_id leaked
        prev_clean = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": self.pub_doi.title,
                "doi": "https://doi.org/10.1000/MSD-BOT-2025",
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": [{"author_name": "Bob Mehta"}, {"author_name": "Alice Patel"}],
            },
            format="json",
        )
        self.assertEqual(prev_clean.status_code, 200)
        self.assertEqual(prev_clean.data["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(prev_clean.data["safe_to_reuse"])
        self.assertFalse(prev_clean.data["requires_review"])
        for author in prev_clean.data["candidates"][0]["authors"]:
            self.assertNotIn("faculty_profile_id", author)

        # Submission revalidation blocks duplicate creation on clean exact DOI
        pub_before = Publication.objects.count()
        sub_clean = self.client.post(
            "/api/v1/publications/manual-submit/",
            self._base_payload(
                title=self.pub_doi.title,
                doi="10.1000/msd-bot-2025",
                publication_year=2025,
                venue_name="COMS2",
            ),
            format="json",
        )
        self.assertEqual(sub_clean.status_code, 400)
        self.assertEqual(sub_clean.data["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(sub_clean.data["safe_to_reuse"])
        self.assertEqual(sub_clean.data["existing_publication_id"], str(self.pub_doi.id))
        self.assertEqual(Publication.objects.count(), pub_before)

        # Exact DOI with metadata discrepancy -> safe_to_reuse=False, requires_review=True
        sub_disc = self.client.post(
            "/api/v1/publications/manual-submit/",
            self._base_payload(
                title="Completely Unrelated Title For Same DOI",
                doi="10.1000/msd-bot-2025",
                publication_year=2020,
                venue_name="Different Venue",
            ),
            format="json",
        )
        self.assertEqual(sub_disc.status_code, 400)
        self.assertEqual(sub_disc.data["classification"], "EXACT_DOI_MATCH")
        self.assertFalse(sub_disc.data["safe_to_reuse"])
        self.assertTrue(sub_disc.data["requires_review"])
        self.assertIn("TITLE_MISMATCH", sub_disc.data["evidence"]["metadata_discrepancies"])
        self.assertEqual(Publication.objects.count(), pub_before)

    def test_strong_match_fuzzy_match_missing_year_and_multiple_candidates(self):
        from publications.duplicate_decisions import confirm_distinct
        from publications.duplicate_scan import scan_repository_duplicates
        from publications.models import DuplicateDecision, PublicationDuplicateDecision

        self.client.force_authenticate(user=self.user)
        initial_count = Publication.objects.count()

        # Strong bibliographic match (no DOI) -> ALLOWED to create a separate publication
        sub_strong = self.client.post(
            "/api/v1/publications/manual-submit/",
            self._base_payload(
                title=self.pub_doi.title,
                doi=None,
                publication_year=2025,
                venue_name="COMS2",
                authors=[
                    {"author_name": "Bob Mehta", "author_position": 1},
                    {"author_name": "Alice Patel", "author_position": 2, "faculty_profile_id": str(self.faculty.id)},
                ],
            ),
            format="json",
        )
        self.assertEqual(sub_strong.status_code, 201)
        strong_pub_id = sub_strong.data["publication"]["id"]
        self.assertNotEqual(strong_pub_id, str(self.pub_doi.id))
        self.assertEqual(Publication.objects.count(), initial_count + 1)
        self.assertEqual(sub_strong.data["approval_status"], ApprovalStatus.APPROVED)

        # Reordered title (Example B) -> FUZZY_DUPLICATE_CANDIDATE -> ALLOWED to create a separate publication
        sub_fuzzy = self.client.post(
            "/api/v1/publications/manual-submit/",
            self._base_payload(
                title="Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                doi=None,
                publication_year=2025,
            ),
            format="json",
        )
        self.assertEqual(sub_fuzzy.status_code, 201)
        fuzzy_pub_id = sub_fuzzy.data["publication"]["id"]
        self.assertNotEqual(fuzzy_pub_id, str(self.pub_doi.id))
        self.assertEqual(Publication.objects.count(), initial_count + 2)
        self.assertEqual(sub_fuzzy.data["approval_status"], ApprovalStatus.APPROVED)

        # Newly created strong/fuzzy pair is discoverable by repository-wide duplicate scan
        scan_res = scan_repository_duplicates(limit=50)
        self.assertGreaterEqual(scan_res["created_count"], 2)
        low_s, high_s = sorted([str(self.pub_doi.id), str(strong_pub_id)])
        strong_dec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_s, publication_b_uuid=high_s
        )
        self.assertEqual(strong_dec.decision, DuplicateDecision.NEEDS_REVIEW)

        # CONFIRMED_DISTINCT decision is respected by subsequent scans
        super_admin = User.objects.create_user(
            email="manualdup.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        confirm_distinct(
            decision_id=strong_dec.id,
            actor_user=super_admin,
            notes="Verified distinct editions",
            expected_decision=DuplicateDecision.NEEDS_REVIEW,
        )
        rescan = scan_repository_duplicates(limit=50)
        strong_dec.refresh_from_db()
        self.assertEqual(strong_dec.decision, DuplicateDecision.CONFIRMED_DISTINCT)
        self.assertGreaterEqual(rescan["preserved_count"], 1)

        # Missing publication year in preview still finds match via DOI / tokens
        prev_no_year = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                "publication_year": None,
                "authors": [{"author_name": "Alice Patel"}],
            },
            format="json",
        )
        self.assertEqual(prev_no_year.status_code, 200)
        self.assertEqual(prev_no_year.data["classification"], "FUZZY_DUPLICATE_CANDIDATE")

        # Multiple matching candidates returned safely
        Publication.objects.create(
            title=self.pub_doi.title,
            publication_year=2024,
            venue_name="Other Venue",
            metadata_source=MetadataSource.OPENALEX,
        )
        prev_multi = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {"title": self.pub_doi.title, "publication_year": 2024},
            format="json",
        )
        self.assertEqual(prev_multi.status_code, 200)
        self.assertEqual(prev_multi.data["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertGreaterEqual(len(prev_multi.data["candidates"]), 2)

    def test_exact_doi_appearing_at_ingestion_blocks_without_association_side_effects(self):
        from publications.deduplication import (
            classify_publication_candidate as real_legacy_classify,
        )

        self.client.force_authenticate(user=self.user)
        author_fields = (
            "id",
            "faculty_id",
            "author_name",
            "author_position",
            "approval_status",
            "is_removed",
            "updated_by_id",
            "unclaimed_faculty_ids",
            "created_at",
            "updated_at",
        )
        assoc_before = list(
            PublicationAuthor.objects.filter(publication=self.pub_doi)
            .order_by("author_position", "id")
            .values(*author_fields)
        )
        pub_before = Publication.objects.count()
        title_before = self.pub_doi.title

        # First call (in create_manual_publication via classify_candidate) sees NEW;
        # second call (in ingestion via classify_publication_candidate) sees the real
        # EXACT_DOI_MATCH to simulate a concurrent insert between the two checks.
        calls = {"service": 0, "ingestion": 0}

        def _pre_check_new(candidate, **kwargs):
            calls["service"] += 1
            return {
                "classification": "NEW",
                "matching_publication_id": None,
                "candidate_publication_ids": [],
                "candidates": [],
                "safe_to_reuse": False,
                "requires_review": False,
                "reason": "No match (simulated pre-race check).",
                "evidence": None,
            }

        def _ingestion_sees_exact_doi(candidate, **kwargs):
            calls["ingestion"] += 1
            return real_legacy_classify(candidate, **kwargs)

        with patch(
            "publications.duplicate_engine.classify_candidate", side_effect=_pre_check_new
        ), patch(
            "publications.ingestion.classify_publication_candidate",
            side_effect=_ingestion_sees_exact_doi,
        ):
            # Position 1 is Bob Mehta (linked on pub_doi), Position 2 is Alice Patel (unlinked).
            # Without the early guard, the old REUSED branch would link Alice to position 2.
            res = self.client.post(
                "/api/v1/publications/manual-submit/",
                self._base_payload(
                    title="Completely Distinct Racing Title",
                    doi=self.pub_doi.doi,
                    publication_year=2025,
                    authors=[
                        {"author_name": "Bob Mehta", "author_position": 1},
                        {
                            "author_name": "Alice Patel",
                            "author_position": 2,
                            "faculty_profile_id": str(self.faculty.id),
                        },
                    ],
                ),
                format="json",
            )

        self.assertEqual(res.status_code, 400)
        self.assertEqual(calls["service"], 1)
        self.assertEqual(calls["ingestion"], 1)
        self.assertEqual(Publication.objects.count(), pub_before)
        assoc_after = list(
            PublicationAuthor.objects.filter(publication=self.pub_doi)
            .order_by("author_position", "id")
            .values(*author_fields)
        )
        self.assertEqual(assoc_after, assoc_before)
        self.pub_doi.refresh_from_db()
        self.assertEqual(self.pub_doi.title, title_before)

    def test_exact_doi_db_uniqueness_race_blocks_without_association_side_effects(self):
        from publications.duplicate_engine import classify_candidate as real_classify

        self.client.force_authenticate(user=self.user)
        author_fields = (
            "id",
            "faculty_id",
            "author_name",
            "author_position",
            "approval_status",
            "is_removed",
            "updated_by_id",
            "unclaimed_faculty_ids",
            "created_at",
            "updated_at",
        )
        assoc_before = list(
            PublicationAuthor.objects.filter(publication=self.pub_doi)
            .order_by("author_position", "id")
            .values(*author_fields)
        )
        pub_before = Publication.objects.count()
        title_before = self.pub_doi.title

        # Both classify checks miss the existing DOI row so the real PostgreSQL
        # uq_publication_normalized_doi constraint fires inside ingestion's transaction.atomic().
        new_result = {
            "classification": "NEW",
            "matching_publication_id": None,
            "candidate_publication_ids": [],
            "candidates": [],
            "safe_to_reuse": False,
            "requires_review": False,
            "reason": "No match (simulated pre-constraint race).",
            "evidence": None,
        }
        with patch(
            "publications.duplicate_engine.classify_candidate", return_value=new_result
        ), patch(
            "publications.ingestion.classify_publication_candidate", return_value=new_result
        ):
            res = self.client.post(
                "/api/v1/publications/manual-submit/",
                self._base_payload(
                    title="Race Losing Manual Title",
                    doi=self.pub_doi.doi,
                    publication_year=2025,
                    authors=[
                        {"author_name": "Bob Mehta", "author_position": 1},
                        {
                            "author_name": "Alice Patel",
                            "author_position": 2,
                            "faculty_profile_id": str(self.faculty.id),
                        },
                    ],
                ),
                format="json",
            )

        self.assertEqual(res.status_code, 400)
        self.assertIn("doi", res.data)
        self.assertIn("doi", str(res.data["doi"]).lower())
        self.assertEqual(str(res.data["existing_publication_id"]), str(self.pub_doi.id))
        self.assertEqual(Publication.objects.count(), pub_before)
        self.pub_doi.refresh_from_db()
        self.assertEqual(self.pub_doi.title, title_before)
        assoc_after = list(
            PublicationAuthor.objects.filter(publication=self.pub_doi)
            .order_by("author_position", "id")
            .values(*author_fields)
        )
        self.assertEqual(assoc_after, assoc_before)
        # Ensure normal classification still sees the winning row cleanly
        self.assertEqual(
            real_classify({"title": "Any", "doi": self.pub_doi.doi})["classification"],
            "EXACT_DOI_MATCH",
        )

    def test_other_ingestion_mode_exact_doi_reuse_remains_unchanged(self):
        from publications.ingestion import ingest_publication_candidate

        other_user = User.objects.create_user(
            email="manualdup.other@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        other_fac = FacultyProfile.objects.create(
            user=other_user,
            department=self.dept,
            full_name="Carol Shah",
            designation="Assistant Professor",
        )
        PublicationAuthor.objects.create(
            publication=self.pub_doi,
            faculty=None,
            author_name="Carol Shah",
            author_position=3,
            approval_status=None,
        )
        res = ingest_publication_candidate(
            candidate={
                "title": self.pub_doi.title,
                "doi": self.pub_doi.doi,
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": [
                    {"author_name": "Alice Patel", "author_position": 1},
                    {"author_name": "Bob Mehta", "author_position": 2},
                    {"author_name": "Carol Shah", "author_position": 3},
                ],
            },
            actor_faculty=other_fac,
            actor_user=other_user,
            ingestion_mode="DISCOVERY_IMPORT",
            actor_author_position=3,
        )
        self.assertEqual(res["action"], "REUSED")
        self.assertEqual(res["publication_id"], str(self.pub_doi.id))
        self.assertTrue(
            PublicationAuthor.objects.filter(
                publication=self.pub_doi,
                faculty=other_fac,
                approval_status=ApprovalStatus.PENDING,
            ).exists()
        )

    @patch("publications.views.search_enrichment_candidates")
    def test_enrichment_search_attaches_safe_duplicate_check(self, mock_search):
        mock_search.return_value = {
            "candidates": [
                {
                    "title": self.pub_doi.title,
                    "doi": "10.1000/msd-bot-2025",
                    "publication_year": 2025,
                    "venue_name": "COMS2",
                    "metadata_source": MetadataSource.CROSSREF,
                    "authors": [{"author_name": "Bob Mehta"}, {"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
        }
        self.client.force_authenticate(user=self.user)
        res = self.client.post(
            "/api/v1/publications/enrichment/search/",
            {"doi": "10.1000/msd-bot-2025"},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        dc = res.data["candidates"][0]["duplicate_check"]
        self.assertEqual(dc["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(dc["safe_to_reuse"])
        for author in dc["candidates"][0]["authors"]:
            self.assertNotIn("faculty_profile_id", author)

    def test_new_publication_creates_and_reuse_preserves_existing_associations(self):
        self.client.force_authenticate(user=self.user)
        pub_before = Publication.objects.count()
        res_new = self.client.post(
            "/api/v1/publications/manual-submit/",
            self._base_payload(title="Completely Distinct Quantum Routing Study", publication_year=2023),
            format="json",
        )
        self.assertEqual(res_new.status_code, 201)
        self.assertEqual(Publication.objects.count(), pub_before + 1)

        # Link Alice to existing pub_doi at position 2 (APPROVED via Workflow A reuse), then repeat -> preserves existing association
        res_link = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub_doi.id), "author_position": 2},
            format="json",
        )
        self.assertEqual(res_link.status_code, 200)
        self.assertEqual(res_link.data["approval_status"], ApprovalStatus.APPROVED)
        assoc = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.faculty)
        self.assertEqual(assoc.approval_status, ApprovalStatus.APPROVED)
        assoc.is_removed = True
        assoc.save(update_fields=["is_removed"])

        res_repeat = self.client.post(
            "/api/v1/publications/manual-submit/",
            {"existing_publication_id": str(self.pub_doi.id)},
            format="json",
        )
        self.assertEqual(res_repeat.status_code, 200)
        self.assertEqual(
            PublicationAuthor.objects.filter(publication=self.pub_doi, faculty=self.faculty).count(),
            1,
        )
        assoc.refresh_from_db()
        self.assertEqual(assoc.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(assoc.is_removed)

    def test_link_existing_eligibility_flags_for_all_classifications(self):
        self.client.force_authenticate(user=self.user)

        # Clean EXACT_DOI_MATCH -> eligible (safe_to_reuse=True, requires_review=False)
        clean_doi = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": self.pub_doi.title,
                "doi": "10.1000/msd-bot-2025",
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": [{"author_name": "Bob Mehta"}, {"author_name": "Alice Patel"}],
            },
            format="json",
        )
        self.assertEqual(clean_doi.data["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(clean_doi.data["safe_to_reuse"])
        self.assertFalse(clean_doi.data["requires_review"])

        # STRONG_BIBLIOGRAPHIC_MATCH -> eligible (safe_to_reuse=True, requires_review=False)
        strong = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": self.pub_doi.title,
                "doi": None,
                "publication_year": 2025,
                "venue_name": "COMS2",
                "authors": [{"author_name": "Bob Mehta"}, {"author_name": "Alice Patel"}],
            },
            format="json",
        )
        self.assertEqual(strong.data["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertTrue(strong.data["safe_to_reuse"])
        self.assertFalse(strong.data["requires_review"])

        # EXACT_DOI_MATCH with discrepancy -> NOT eligible (safe_to_reuse=False, requires_review=True)
        discrep = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": "Different Title Entirely",
                "doi": "10.1000/msd-bot-2025",
                "publication_year": 2020,
                "venue_name": "Different Venue",
            },
            format="json",
        )
        self.assertEqual(discrep.data["classification"], "EXACT_DOI_MATCH")
        self.assertFalse(discrep.data["safe_to_reuse"])
        self.assertTrue(discrep.data["requires_review"])

        # FUZZY_DUPLICATE_CANDIDATE -> NOT eligible (safe_to_reuse=False, requires_review=True)
        fuzzy = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                "publication_year": 2025,
            },
            format="json",
        )
        self.assertEqual(fuzzy.data["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(fuzzy.data["safe_to_reuse"])
        self.assertTrue(fuzzy.data["requires_review"])

        # NEW -> NOT eligible (no candidates)
        new_res = self.client.post(
            "/api/v1/publications/duplicates/preview/",
            {
                "title": "Unrelated Aerospace Propulsion Study",
                "publication_year": 2022,
            },
            format="json",
        )
        self.assertEqual(new_res.data["classification"], "NEW")
        self.assertFalse(new_res.data["safe_to_reuse"])
        self.assertFalse(new_res.data["requires_review"])
        self.assertEqual(new_res.data["candidates"], [])
