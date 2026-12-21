"""Phase 4A.3.2 tests: OpenAlex / Crossref historical discovery centralized duplicate integration."""

from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.discovery import import_faculty_works_candidates, preview_faculty_works_discovery
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


def _oa_work(
    *,
    title: str,
    doi: str | None = None,
    publication_year: int | None = 2025,
    venue_name: str | None = "COMS2",
    abstract: str | None = "Full abstract.",
    publisher: str | None = "Springer",
    authors: list[dict] | None = None,
    metadata_source: str = MetadataSource.OPENALEX,
) -> dict:
    return {
        "title": title,
        "doi": doi,
        "abstract": abstract,
        "publication_year": publication_year,
        "publication_date": None,
        "venue_name": venue_name,
        "venue_type": "CONFERENCE",
        "publisher": publisher,
        "keywords": ["research"],
        "paper_url": "https://example.org/paper",
        "source_url": "https://openalex.org/W123456",
        "metadata_source": metadata_source,
        "authors": authors
        if authors is not None
        else [
            {"name": "Bob Mehta", "author_name": "Bob Mehta", "author_position": 1},
            {"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 2},
        ],
    }


class HistoricalDiscoveryDuplicateIntegrationTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.user_a = User.objects.create_user(
            email="hd.alice@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
            openalex_id="A5023888391",
        )

        self.user_b = User.objects.create_user(
            email="hd.bob@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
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
            doi="10.1000/hd-ksd-2025",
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

    def _mock_preview(self, works: list[dict], *, cr_search_side_effect=None):
        verify_ok = {
            "status": "VERIFIED_MATCH",
            "normalized_identifier": "A5023888391",
        }
        works_payload = {
            "status": "SUCCESS",
            "candidates": works,
            "warnings": [],
        }
        with (
            patch("publications.discovery.verify_researcher_identifier", return_value=verify_ok),
            patch("publications.discovery.OpenAlexClient.fetch_author_works", return_value=works_payload),
            patch(
                "publications.discovery.CrossrefClient.search",
                side_effect=cr_search_side_effect if cr_search_side_effect is not None else lambda **kw: ([], None),
            ),
        ):
            return self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")

    def test_preview_classifies_all_tiers_with_evidence(self):
        works = [
            # 0: Clean EXACT_DOI_MATCH
            _oa_work(
                title=self.pub_doi.title,
                doi="https://doi.org/10.1000/HD-KSD-2025",
                publication_year=2025,
                venue_name="COMS2",
            ),
            # 1: EXACT_DOI_MATCH with metadata discrepancies
            _oa_work(
                title="Completely Unrelated Paper Title",
                doi="10.1000/hd-ksd-2025",
                publication_year=2020,
                venue_name="Different Venue",
                authors=[{"name": "Carol Shah", "author_name": "Carol Shah", "author_position": 1}],
            ),
            # 2: STRONG_BIBLIOGRAPHIC_MATCH (no DOI, exact title/year/venue, 2 exact authors)
            _oa_work(
                title=self.pub_doi.title,
                doi=None,
                publication_year=2025,
                venue_name="COMS2",
            ),
            # 3: FUZZY_DUPLICATE_CANDIDATE
            _oa_work(
                title="Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
                doi=None,
                publication_year=2025,
                venue_name="COMS2",
                authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
            ),
            # 4: NEW
            _oa_work(
                title="Autonomous Drone Navigation Using Event Cameras",
                doi="10.1000/hd-drone-2025",
                publication_year=2025,
                venue_name="ICRA",
                authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
            ),
        ]

        res = self._mock_preview(works)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["summary"]["total"], 5)
        self.assertEqual(res.data["summary"]["EXACT_DOI_MATCH"], 2)
        self.assertEqual(res.data["summary"]["STRONG_BIBLIOGRAPHIC_MATCH"], 1)
        self.assertEqual(res.data["summary"]["FUZZY_DUPLICATE_CANDIDATE"], 1)
        self.assertEqual(res.data["summary"]["NEW"], 1)

        items = res.data["candidates"]
        # 0: Clean EXACT_DOI_MATCH
        self.assertEqual(items[0]["deduplication"]["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(items[0]["deduplication"]["safe_to_reuse"])
        self.assertFalse(items[0]["deduplication"]["requires_review"])
        self.assertEqual(items[0]["deduplication"]["evidence"]["doi_match"], "EXACT")

        # 1: Discrepant EXACT_DOI_MATCH
        self.assertEqual(items[1]["deduplication"]["classification"], "EXACT_DOI_MATCH")
        self.assertFalse(items[1]["deduplication"]["safe_to_reuse"])
        self.assertTrue(items[1]["deduplication"]["requires_review"])
        self.assertTrue(items[1]["requires_confirmation"])
        self.assertIn("TITLE_MISMATCH", items[1]["deduplication"]["evidence"]["metadata_discrepancies"])
        self.assertIn("YEAR_MISMATCH", items[1]["deduplication"]["evidence"]["metadata_discrepancies"])
        self.assertIn("VENUE_CONFLICT", items[1]["deduplication"]["evidence"]["metadata_discrepancies"])

        # 2: STRONG_BIBLIOGRAPHIC_MATCH
        self.assertEqual(items[2]["deduplication"]["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertTrue(items[2]["deduplication"]["safe_to_reuse"])
        self.assertFalse(items[2]["deduplication"]["requires_review"])

        # 3: FUZZY_DUPLICATE_CANDIDATE
        self.assertEqual(items[3]["deduplication"]["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(items[3]["deduplication"]["safe_to_reuse"])
        self.assertTrue(items[3]["deduplication"]["requires_review"])
        self.assertTrue(items[3]["requires_confirmation"])
        self.assertIsNotNone(items[3]["deduplication"]["evidence"])

        # 4: NEW
        self.assertEqual(items[4]["deduplication"]["classification"], "NEW")
        self.assertFalse(items[4]["deduplication"]["safe_to_reuse"])
        self.assertFalse(items[4]["deduplication"]["requires_review"])

    def test_import_safe_reuse_blocks_discrepant_doi_and_fuzzy_without_confirmation(self):
        pub_before = Publication.objects.count()
        candidates = [
            # 0: Discrepant EXACT_DOI_MATCH (must NOT auto-reuse even with confirmed_new_indices)
            _oa_work(
                title="Completely Unrelated Paper Title",
                doi="10.1000/hd-ksd-2025",
                publication_year=2020,
                venue_name="Different Venue",
                authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
            ),
            # 1: FUZZY_DUPLICATE_CANDIDATE without confirmation
            _oa_work(
                title="Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
                doi=None,
                publication_year=2025,
                venue_name="COMS2",
                authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
            ),
            # 2: STRONG_BIBLIOGRAPHIC_MATCH (safe reuse)
            _oa_work(
                title=self.pub_doi.title,
                doi=None,
                publication_year=2025,
                venue_name="COMS2",
            ),
            # 3: NEW
            _oa_work(
                title="Federated Anomaly Detection in Smart Grids",
                doi="10.1000/hd-grid-2025",
                publication_year=2025,
                venue_name="IEEE TSG",
                authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
            ),
        ]

        res = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": candidates,
                "confirmed_new_indices": [0],
                "author_positions": {"0": 1, "1": 1, "2": 2, "3": 1},
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(Publication.objects.count(), pub_before + 1)

        by_idx = {item["index"]: item for item in res.data["results"]}
        # Discrepant DOI -> CONFIRMATION_REQUIRED
        self.assertEqual(by_idx[0]["action"], "CONFIRMATION_REQUIRED")
        self.assertEqual(by_idx[0]["classification"], "EXACT_DOI_MATCH")
        self.assertFalse(by_idx[0]["safe_to_reuse"])
        self.assertTrue(by_idx[0]["requires_review"])
        self.assertIsNotNone(by_idx[0]["evidence"])

        # Fuzzy -> CONFIRMATION_REQUIRED
        self.assertEqual(by_idx[1]["action"], "CONFIRMATION_REQUIRED")
        self.assertEqual(by_idx[1]["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(by_idx[1]["safe_to_reuse"])
        self.assertTrue(by_idx[1]["requires_review"])

        # Strong match -> REUSED onto pub_doi, preserving Bob's APPROVED + is_removed=True
        self.assertEqual(by_idx[2]["action"], "REUSED")
        self.assertEqual(by_idx[2]["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertEqual(by_idx[2]["publication_id"], str(self.pub_doi.id))

        bob_link = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.fac_b)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(bob_link.is_removed)
        alice_link = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.fac_a)
        self.assertEqual(alice_link.approval_status, ApprovalStatus.PENDING)
        self.assertFalse(alice_link.is_removed)

        # New -> CREATED
        self.assertEqual(by_idx[3]["action"], "CREATED")
        self.assertEqual(by_idx[3]["classification"], "NEW")

    def test_import_revalidates_after_preview_when_db_changes(self):
        cand = _oa_work(
            title="Zero Knowledge Proofs for Healthcare",
            doi="10.1000/hd-zkp-2025",
            publication_year=2025,
            venue_name="CCS",
            authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
        )
        # Step 1: Preview sees NEW
        prev = self._mock_preview([cand])
        self.assertEqual(prev.status_code, 200)
        self.assertEqual(prev.data["candidates"][0]["deduplication"]["classification"], "NEW")

        # Step 2: Before import, a conflicting record with the same DOI is inserted
        Publication.objects.create(
            title="Unrelated Conflicting Title",
            doi="10.1000/hd-zkp-2025",
            publication_year=2019,
            venue_name="Other Venue",
            metadata_source=MetadataSource.MANUAL,
        )

        # Step 3: Import revalidates against current DB and blocks automatic reuse/creation
        imp = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {"candidates": [cand], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.data["summary"]["created_publications"], 0)
        self.assertEqual(imp.data["summary"]["reused_publications"], 0)
        self.assertEqual(imp.data["summary"]["confirmation_required"], 1)
        item = imp.data["results"][0]
        self.assertEqual(item["action"], "CONFIRMATION_REQUIRED")
        self.assertEqual(item["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(item["requires_review"])
        self.assertEqual(Publication.objects.filter(normalized_doi="10.1000/hd-zkp-2025").count(), 1)

    def test_idempotency_and_multi_faculty_associations_preserve_states(self):
        cand = _oa_work(
            title="Graph Neural Networks for Smart Traffic",
            doi="10.1000/hd-gnn-2025",
            publication_year=2025,
            venue_name="KDD",
        )
        # First import by Alice creates publication + links Bob PENDING
        r1 = import_faculty_works_candidates(
            candidates=[cand],
            faculty_profile=self.fac_a,
            user=self.user_a,
            author_positions={"0": 2},
        )
        self.assertEqual(r1["summary"]["created_publications"], 1)
        pub = Publication.objects.get(normalized_doi="10.1000/hd-gnn-2025")

        alice_link = PublicationAuthor.objects.get(publication=pub, faculty=self.fac_a)
        alice_link.approval_status = ApprovalStatus.APPROVED
        alice_link.is_removed = True
        alice_link.save(update_fields=["approval_status", "is_removed"])

        bob_link = PublicationAuthor.objects.get(publication=pub, faculty=self.fac_b)
        bob_link.approval_status = ApprovalStatus.REJECTED
        bob_link.save(update_fields=["approval_status"])

        # Second import by Alice is idempotent and preserves APPROVED + is_removed=True
        r2 = import_faculty_works_candidates(
            candidates=[cand],
            faculty_profile=self.fac_a,
            user=self.user_a,
            author_positions={"0": 2},
        )
        self.assertEqual(r2["summary"]["created_publications"], 0)
        self.assertEqual(r2["summary"]["reused_publications"], 1)
        self.assertEqual(r2["results"][0]["classification"], "EXACT_DOI_MATCH")

        # Import by Bob reuses same canonical publication (not classified as duplicate conflict)
        r3 = import_faculty_works_candidates(
            candidates=[cand],
            faculty_profile=self.fac_b,
            user=self.user_b,
            author_positions={"0": 1},
        )
        self.assertEqual(r3["summary"]["created_publications"], 0)
        self.assertEqual(r3["summary"]["reused_publications"], 1)
        self.assertEqual(Publication.objects.filter(normalized_doi="10.1000/hd-gnn-2025").count(), 1)

        alice_link.refresh_from_db()
        bob_link.refresh_from_db()
        self.assertEqual(alice_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(alice_link.is_removed)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.REJECTED)
        self.assertFalse(bob_link.is_removed)

    def test_openalex_enriches_from_crossref_before_centralized_classification(self):
        # Incomplete OpenAlex record missing venue_name and abstract
        incomplete_oa = _oa_work(
            title=self.pub_doi.title,
            doi="10.1000/hd-ksd-2025",
            publication_year=2025,
            venue_name=None,
            abstract=None,
            publisher=None,
        )

        def fake_crossref_search(doi=None, query=None):
            return (
                [
                    {
                        "title": self.pub_doi.title,
                        "doi": "10.1000/hd-ksd-2025",
                        "venue_name": "Different Crossref Venue",
                        "abstract": "Enriched from Crossref.",
                        "publisher": "Springer",
                        "publication_year": 2025,
                    }
                ],
                "Crossref partial notice",
            )

        res = self._mock_preview([incomplete_oa], cr_search_side_effect=fake_crossref_search)
        self.assertEqual(res.status_code, 200)
        item = res.data["candidates"][0]
        # Crossref enrichment ran BEFORE centralized classification, exposing VENUE_CONFLICT
        self.assertEqual(item["candidate"]["venue_name"], "Different Crossref Venue")
        self.assertEqual(item["deduplication"]["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(item["deduplication"]["requires_review"])
        self.assertFalse(item["deduplication"]["safe_to_reuse"])
        self.assertIn("VENUE_CONFLICT", item["deduplication"]["evidence"]["metadata_discrepancies"])
        self.assertTrue(
            any(w["provider"] == MetadataSource.CROSSREF for w in res.data["warnings"])
        )

    def test_confirmed_fuzzy_match_reusable_and_discrepant_doi_blocked_via_confirmed_matches(self):
        from publications.ingestion import ingest_publication_candidate

        pub_before = Publication.objects.count()
        # 1. Discrepant EXACT_DOI_MATCH via confirmed_matches -> HTTP 400, zero writes
        discrepant_cand = _oa_work(
            title="Completely Unrelated Paper Title",
            doi="10.1000/hd-ksd-2025",
            publication_year=2020,
            venue_name="Different Venue",
            authors=[{"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 1}],
        )
        res_blocked = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [discrepant_cand],
                "confirmed_matches": {"0": str(self.pub_doi.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_blocked.status_code, 400)
        self.assertIn("confirmed_matches", res_blocked.data)
        self.assertEqual(Publication.objects.count(), pub_before)

        # Direct ingestion call with confirmed_publication_id + use_centralized_dedup=True also blocks it
        direct_blocked = ingest_publication_candidate(
            candidate=discrepant_cand,
            actor_faculty=self.fac_a,
            actor_user=self.user_a,
            ingestion_mode="DISCOVERY_IMPORT",
            confirmed_publication_id=self.pub_doi.id,
            actor_author_position=1,
            use_centralized_dedup=True,
        )
        self.assertEqual(direct_blocked["action"], "CONFIRMATION_REQUIRED")
        self.assertEqual(direct_blocked["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(direct_blocked["requires_review"])
        self.assertFalse(direct_blocked["safe_to_reuse"])

        # 2. Explicit confirmed FUZZY_DUPLICATE_CANDIDATE -> REUSED & preserves Bob's state
        fuzzy_cand = _oa_work(
            title="Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
            doi=None,
            publication_year=2025,
            venue_name="COMS2",
            authors=[
                {"name": "Bob Mehta", "author_name": "Bob Mehta", "author_position": 1},
                {"name": "Alice Patel", "author_name": "Alice Patel", "author_position": 2},
            ],
        )
        res_fuzzy = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {
                "candidates": [fuzzy_cand],
                "confirmed_matches": {"0": str(self.pub_doi.id)},
                "author_positions": {"0": 2},
            },
            format="json",
        )
        self.assertEqual(res_fuzzy.status_code, 200)
        self.assertEqual(Publication.objects.count(), pub_before)
        self.assertEqual(res_fuzzy.data["summary"]["reused_publications"], 1)
        self.assertEqual(res_fuzzy.data["results"][0]["action"], "REUSED")
        self.assertEqual(res_fuzzy.data["results"][0]["publication_id"], str(self.pub_doi.id))

        bob_link = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.fac_b)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(bob_link.is_removed)
        alice_link = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.fac_a)
        self.assertEqual(alice_link.approval_status, ApprovalStatus.PENDING)
        self.assertFalse(alice_link.is_removed)

        # 3. Clean EXACT_DOI_MATCH reuse still works without altering existing states
        clean_doi_cand = _oa_work(
            title=self.pub_doi.title,
            doi="https://doi.org/10.1000/HD-KSD-2025",
            publication_year=2025,
            venue_name="COMS2",
        )
        res_clean = self.client.post(
            "/api/v1/discovery/faculty-works/import/",
            {"candidates": [clean_doi_cand], "author_positions": {"0": 2}},
            format="json",
        )
        self.assertEqual(res_clean.status_code, 200)
        self.assertEqual(res_clean.data["results"][0]["action"], "REUSED")
        self.assertEqual(res_clean.data["results"][0]["classification"], "EXACT_DOI_MATCH")
        bob_link.refresh_from_db()
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(bob_link.is_removed)

    def test_reuse_revalidates_compatibility_inside_transaction_after_lock(self):
        from publications.duplicate_engine import classify_candidate as real_classify_candidate
        from publications.ingestion import ingest_publication_candidate

        cand = _oa_work(
            title=self.pub_doi.title,
            doi="10.1000/hd-ksd-2025",
            publication_year=2025,
            venue_name="COMS2",
            abstract="Should not be written when locked check fails.",
        )

        # Outer check sees clean EXACT_DOI_MATCH; after select_for_update() lock, simulate
        # concurrent change that makes it a discrepant EXACT_DOI_MATCH.
        call_count = {"n": 0}

        def shifting_classify(payload):
            call_count["n"] += 1
            res = real_classify_candidate(payload)
            if call_count["n"] >= 2:
                return {
                    **res,
                    "classification": "EXACT_DOI_MATCH",
                    "safe_to_reuse": False,
                    "requires_review": True,
                    "reason": "Simulated concurrent DOI metadata conflict under lock.",
                }
            return res

        with patch("publications.ingestion.classify_candidate", side_effect=shifting_classify):
            outcome = ingest_publication_candidate(
                candidate=cand,
                actor_faculty=self.fac_a,
                actor_user=self.user_a,
                ingestion_mode="DISCOVERY_IMPORT",
                actor_author_position=2,
                fill_missing_metadata_on_reuse=True,
                use_centralized_dedup=True,
            )

        self.assertEqual(call_count["n"], 2)
        self.assertEqual(outcome["action"], "CONFIRMATION_REQUIRED")
        self.assertEqual(outcome["classification"], "EXACT_DOI_MATCH")
        self.assertFalse(outcome["safe_to_reuse"])
        self.assertTrue(outcome["requires_review"])
        # No metadata was filled and no new association was created.
        self.pub_doi.refresh_from_db()
        self.assertFalse(self.pub_doi.abstract)
        self.assertFalse(
            PublicationAuthor.objects.filter(publication=self.pub_doi, faculty=self.fac_a).exists()
        )
        bob_link = PublicationAuthor.objects.get(publication=self.pub_doi, faculty=self.fac_b)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(bob_link.is_removed)
