"""Phase 4A.3.4 tests: centralized duplicate engine integration in Scholar <-> OpenAlex coverage."""

from __future__ import annotations

from django.test import TestCase

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.discovery import compare_scholar_and_openalex_coverage
from publications.duplicate_engine import evaluate_publication_pair, evaluate_record_pair
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


def _s_item(
    index: int,
    *,
    title: str,
    publication_year: int | None = 2025,
    doi: str | None = None,
    venue_name: str | None = "COMS2",
    authors: list[str] | None = None,
    classification: str = "NEW",
    errors: list[str] | None = None,
) -> dict:
    author_list = [
        {"name": n, "author_name": n, "author_position": i}
        for i, n in enumerate(authors if authors is not None else ["Bob Mehta", "Alice Patel"], start=1)
    ]
    return {
        "index": index,
        "classification": classification,
        "errors": errors or [],
        "record": {
            "title": title,
            "doi": doi,
            "publication_year": publication_year,
            "venue_name": venue_name,
            "authors": author_list,
        },
        "candidate_publication_ids": [],
        "candidates": [],
    }


def _oa_item(
    *,
    title: str,
    publication_year: int | None = 2025,
    doi: str | None = None,
    venue_name: str | None = "COMS2",
    authors: list[str] | None = None,
    rl_class: str = "NEW",
    requires_confirmation: bool = False,
) -> dict:
    author_list = [
        {"name": n, "author_name": n, "author_position": i}
        for i, n in enumerate(authors if authors is not None else ["Bob Mehta", "Alice Patel"], start=1)
    ]
    return {
        "candidate": {
            "title": title,
            "doi": doi,
            "publication_year": publication_year,
            "venue_name": venue_name,
            "authors": author_list,
        },
        "deduplication": {
            "classification": rl_class,
            "safe_to_reuse": rl_class in ("EXACT_DOI_MATCH", "STRONG_BIBLIOGRAPHIC_MATCH"),
            "requires_review": rl_class == "FUZZY_DUPLICATE_CANDIDATE",
        },
        "requires_confirmation": requires_confirmation,
    }


class CoverageCentralizedMatchingTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="cov4.alice@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
        )
        self.pub = Publication.objects.create(
            title="Existing DB Publication",
            doi="10.1000/db-only-2025",
            publication_year=2025,
            venue_name="COMS2",
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=self.pub,
            faculty=self.faculty,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )

    def test_evaluate_record_pair_matches_evaluate_publication_pair(self):
        cand = {
            "title": "Existing DB Publication",
            "doi": "https://doi.org/10.1000/DB-ONLY-2025",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "authors": [{"author_name": "Alice Patel"}],
        }
        pub_res = evaluate_publication_pair(cand, self.pub)
        rec_res = evaluate_record_pair(
            cand,
            {
                "title": self.pub.title,
                "doi": self.pub.doi,
                "publication_year": self.pub.publication_year,
                "venue_name": self.pub.venue_name,
                "authors": [{"author_name": "Alice Patel"}],
            },
        )
        self.assertEqual(pub_res, rec_res)
        self.assertEqual(rec_res["tier"], "EXACT_DOI_MATCH")
        self.assertTrue(rec_res["safe_to_reuse"])

    def test_exact_doi_variants_discrepancies_strong_fuzzy_and_rl_independence(self):
        pub_before = Publication.objects.count()
        assoc_before = PublicationAuthor.objects.count()

        scholar = {
            "items": [
                # 0: Normalized DOI match (clean) -> IN_BOTH / EXACT_DOI_MATCH, RL=PRESENT (from OA)
                _s_item(
                    0,
                    title="Clean Normalized DOI Paper",
                    doi="https://doi.org/10.1000/CLEAN.1",
                    classification="NEW",
                ),
                # 1: EXACT_DOI_MATCH with metadata discrepancies -> IN_BOTH, needs_review=True
                _s_item(
                    1,
                    title="Different Title Completely",
                    doi="10.1000/discrep.1",
                    publication_year=2020,
                    venue_name="Other Venue",
                    classification="NEW",
                ),
                # 2: STRONG_BIBLIOGRAPHIC_MATCH -> IN_BOTH / STRONG_BIBLIOGRAPHIC_MATCH
                _s_item(
                    2,
                    title="Strong Bibliographic Paper",
                    doi=None,
                    publication_year=2025,
                    venue_name="COMS2",
                    classification="NEW",
                ),
                # 3: Unique FUZZY_DUPLICATE_CANDIDATE -> POSSIBLE_MATCH (not IN_BOTH!)
                _s_item(
                    3,
                    title="Keystroke Dynamics and Behavioral Biometrics via Deep Learning",
                    doi=None,
                    publication_year=2025,
                    venue_name="COMS2",
                    classification="NEW",
                ),
                # 4: DOI conflict on identical title/year -> NOT matched
                _s_item(
                    4,
                    title="Conflicting DOI Paper",
                    doi="10.1000/conflict.a",
                    publication_year=2025,
                    venue_name="COMS2",
                    classification="NEW",
                ),
            ]
        }
        openalex = {
            "status": "SUCCESS",
            "candidates": [
                _oa_item(
                    title="Clean Normalized DOI Paper",
                    doi="doi:10.1000/clean.1",
                    rl_class="EXACT_DOI_MATCH",
                ),
                _oa_item(
                    title="Original Discrepant Title",
                    doi="10.1000/discrep.1",
                    publication_year=2025,
                    venue_name="COMS2",
                    rl_class="NEW",
                ),
                _oa_item(
                    title="Strong Bibliographic Paper",
                    doi=None,
                    publication_year=2025,
                    venue_name="COMS2",
                    rl_class="NEW",
                ),
                _oa_item(
                    title="Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
                    doi=None,
                    publication_year=2025,
                    venue_name="COMS2",
                    rl_class="NEW",
                ),
                _oa_item(
                    title="Conflicting DOI Paper",
                    doi="10.1000/conflict.b",
                    publication_year=2025,
                    venue_name="COMS2",
                    rl_class="NEW",
                ),
            ],
            "warnings": [],
        }

        res = compare_scholar_and_openalex_coverage(scholar, openalex)
        s = res["summary"]
        self.assertEqual(s["in_both"], 3)
        self.assertEqual(s["exact_doi_matches"], 2)
        self.assertEqual(s["strong_matches"], 1)
        self.assertEqual(s["possible_matches"], 1)
        self.assertEqual(s["ambiguous"], 2)  # Both sides of DOI conflict flagged
        self.assertEqual(s["scholar_only"], 1)
        self.assertEqual(s["openalex_only"], 1)

        # Clean DOI match carries RL=PRESENT independently from OpenAlex
        clean = next(
            e for e in res["items"]
            if e["coverage"] == "IN_BOTH"
            and e["scholar_item"]["index"] == 0
        )
        self.assertEqual(clean["match_classification"], "EXACT_DOI_MATCH")
        self.assertEqual(clean["researchlens_status"], "PRESENT")
        self.assertFalse(clean["needs_review"])

        # Discrepant DOI match is flagged for review with discrepancies
        discrep = next(
            e for e in res["items"]
            if e["coverage"] == "IN_BOTH"
            and e["scholar_item"]["index"] == 1
        )
        self.assertEqual(discrep["match_classification"], "EXACT_DOI_MATCH")
        self.assertTrue(discrep["needs_review"])
        self.assertIn("TITLE_MISMATCH", discrep["match_evidence"]["metadata_discrepancies"])
        self.assertIn("YEAR_MISMATCH", discrep["match_evidence"]["metadata_discrepancies"])
        self.assertIn("VENUE_CONFLICT", discrep["match_evidence"]["metadata_discrepancies"])

        # Strong match confirmed IN_BOTH
        strong = next(
            e for e in res["items"]
            if e["coverage"] == "IN_BOTH"
            and e["scholar_item"]["index"] == 2
        )
        self.assertEqual(strong["match_classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertEqual(strong["match_basis"], "STRONG_BIBLIOGRAPHIC")

        # Unique fuzzy candidate is POSSIBLE_MATCH (never IN_BOTH)
        fuzzy = next(e for e in res["items"] if e["coverage"] == "POSSIBLE_MATCH")
        self.assertEqual(fuzzy["match_classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertTrue(fuzzy["needs_review"])
        self.assertIsNotNone(fuzzy["match_evidence"])

        # Zero DB writes and existing association state untouched
        self.assertEqual(Publication.objects.count(), pub_before)
        self.assertEqual(PublicationAuthor.objects.count(), assoc_before)
        assoc = PublicationAuthor.objects.get(publication=self.pub, faculty=self.faculty)
        self.assertEqual(assoc.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(assoc.is_removed)

    def test_competing_fuzzy_duplicate_doi_and_duplicate_title_year_ambiguity(self):
        scholar = {
            "items": [
                # 0: Competing fuzzy (matches two OpenAlex titles)
                _s_item(
                    0,
                    title="Federated Learning for Healthcare Systems Analysis",
                    publication_year=2025,
                ),
                # 1 & 2: Duplicate DOI
                _s_item(1, title="Dup DOI A", doi="10.1000/dup.1"),
                _s_item(2, title="Dup DOI B", doi="10.1000/DUP.1"),
                # 3 & 4: Duplicate title + year
                _s_item(3, title="Dup TY Paper", publication_year=2024),
                _s_item(4, title="Dup TY Paper", publication_year=2024),
            ]
        }
        openalex = {
            "status": "PARTIAL",
            "candidates": [
                _oa_item(
                    title="Federated Learning for Healthcare Systems Analyses",
                    publication_year=2025,
                ),
                _oa_item(
                    title="Federated Learning for Healthcare Systems Analysiss",
                    publication_year=2025,
                ),
                _oa_item(title="Dup DOI OA", doi="10.1000/dup.1"),
                _oa_item(title="Dup TY Paper", publication_year=2024),
            ],
            "warnings": [{"provider": "OPENALEX", "message": "Partial retrieval"}],
        }

        res = compare_scholar_and_openalex_coverage(scholar, openalex)
        self.assertTrue(res["openalex_available"])
        self.assertEqual(res["summary"]["in_both"], 0)
        self.assertEqual(res["summary"]["possible_matches"], 0)
        self.assertEqual(res["summary"]["ambiguous"], 9)
        self.assertEqual(len(res["warnings"]), 1)

    def test_different_years_and_openalex_unavailable_and_missing_year_doi(self):
        # Different publication years with non-exact similar title -> unmatched NEW
        res_diff_year = compare_scholar_and_openalex_coverage(
            {"items": [_s_item(0, title="Autonomous Drone Navigation Systems", publication_year=2021)]},
            {"status": "SUCCESS", "candidates": [_oa_item(title="Autonomous Drone Navigation System", publication_year=2025)], "warnings": []},
        )
        self.assertEqual(res_diff_year["summary"]["in_both"], 0)
        self.assertEqual(res_diff_year["summary"]["possible_matches"], 0)
        self.assertEqual(res_diff_year["summary"]["scholar_only"], 1)
        self.assertEqual(res_diff_year["summary"]["openalex_only"], 1)

        # OpenAlex FAILED -> OPENALEX_UNAVAILABLE, preserves missing-year Scholar DOI RL status
        res_unavail = compare_scholar_and_openalex_coverage(
            {
                "items": [
                    _s_item(
                        0,
                        title="Existing DB Publication",
                        doi="10.1000/db-only-2025",
                        publication_year=None,
                        classification="INVALID",
                        errors=["A valid publication_year >= 1 is required."],
                    )
                ]
            },
            {"status": "FAILED", "candidates": [], "warnings": [{"provider": "OPENALEX", "message": "down"}]},
        )
        self.assertFalse(res_unavail["openalex_available"])
        self.assertEqual(res_unavail["summary"]["openalex_unavailable"], 1)
        self.assertEqual(res_unavail["items"][0]["coverage"], "OPENALEX_UNAVAILABLE")
        self.assertEqual(res_unavail["items"][0]["researchlens_status"], "PRESENT")

    def test_cross_priority_strong_conflict_scholar_to_matched_openalex(self):
        """Test A: unmatched Scholar B strongly matches OpenAlex A already paired by DOI."""
        pub_before = Publication.objects.count()
        assoc_before = PublicationAuthor.objects.count()

        scholar = {
            "items": [
                _s_item(0, title="Shared Exact Paper", doi="10.1000/cp.1", publication_year=2025),
                _s_item(1, title="Shared Exact Paper", doi=None, publication_year=2025),
            ]
        }
        openalex = {
            "status": "SUCCESS",
            "candidates": [
                _oa_item(title="Shared Exact Paper", doi="10.1000/cp.1", publication_year=2025),
            ],
            "warnings": [],
        }
        res = compare_scholar_and_openalex_coverage(scholar, openalex)
        s = res["summary"]
        self.assertEqual(s["in_both"], 1)
        self.assertEqual(s["possible_matches"], 0)
        self.assertEqual(s["scholar_only"], 1)
        self.assertEqual(s["openalex_only"], 0)
        self.assertEqual(s["ambiguous"], 1)
        self.assertEqual(s["total_entries"], 2)

        in_both = next(e for e in res["items"] if e["coverage"] == "IN_BOTH")
        self.assertEqual(in_both["scholar_item"]["index"], 0)
        self.assertEqual(in_both["match_classification"], "EXACT_DOI_MATCH")

        conflict = next(e for e in res["items"] if e["coverage"] == "SCHOLAR_ONLY")
        self.assertEqual(conflict["scholar_item"]["index"], 1)
        self.assertTrue(conflict["is_ambiguous"])
        self.assertTrue(conflict["needs_review"])
        self.assertIsNone(conflict["match_classification"])
        self.assertNotEqual(conflict["match_classification"], "NEW")
        self.assertEqual(conflict["match_basis"], "AMBIGUOUS_STRONG_MATCH")
        self.assertIsNotNone(conflict["match_evidence"])

        self.assertEqual(Publication.objects.count(), pub_before)
        self.assertEqual(PublicationAuthor.objects.count(), assoc_before)

    def test_cross_priority_strong_conflict_reverse_openalex_to_matched_scholar(self):
        """Test B: unmatched OpenAlex B strongly matches Scholar A already paired by DOI."""
        pub_before = Publication.objects.count()
        assoc_before = PublicationAuthor.objects.count()

        scholar = {
            "items": [
                _s_item(0, title="Reverse Conflict Paper", doi="10.1000/rcp.1", publication_year=2025),
            ]
        }
        openalex = {
            "status": "SUCCESS",
            "candidates": [
                _oa_item(title="Reverse Conflict Paper", doi="10.1000/rcp.1", publication_year=2025),
                _oa_item(title="Reverse Conflict Paper", doi=None, publication_year=2025),
            ],
            "warnings": [],
        }
        res = compare_scholar_and_openalex_coverage(scholar, openalex)
        s = res["summary"]
        self.assertEqual(s["in_both"], 1)
        self.assertEqual(s["possible_matches"], 0)
        self.assertEqual(s["scholar_only"], 0)
        self.assertEqual(s["openalex_only"], 1)
        self.assertEqual(s["ambiguous"], 1)
        self.assertEqual(s["total_entries"], 2)

        in_both = next(e for e in res["items"] if e["coverage"] == "IN_BOTH")
        self.assertEqual(in_both["match_classification"], "EXACT_DOI_MATCH")

        conflict = next(e for e in res["items"] if e["coverage"] == "OPENALEX_ONLY")
        self.assertTrue(conflict["is_ambiguous"])
        self.assertTrue(conflict["needs_review"])
        self.assertIsNone(conflict["match_classification"])
        self.assertEqual(conflict["match_basis"], "AMBIGUOUS_STRONG_MATCH")
        self.assertIsNotNone(conflict["match_evidence"])

        self.assertEqual(Publication.objects.count(), pub_before)
        self.assertEqual(PublicationAuthor.objects.count(), assoc_before)

    def test_cross_priority_fuzzy_conflict_and_no_false_ambiguity(self):
        """Tests C & D: fuzzy conflict against DOI-matched record is flagged; unrelated stays NEW."""
        pub_before = Publication.objects.count()
        assoc_before = PublicationAuthor.objects.count()

        scholar = {
            "items": [
                _s_item(
                    0,
                    title="Keystroke Dynamics and Behavioral Biometrics via Deep Learning",
                    doi="10.1000/fzf.1",
                    publication_year=2025,
                ),
                # Competing fuzzy variant against already-matched OpenAlex 0
                _s_item(
                    1,
                    title="Keystroke Dynamics and Behavioral Biometrics via Deep Learnings",
                    doi=None,
                    publication_year=2025,
                ),
                # Completely unrelated Scholar entry -> must stay NEW (not ambiguous)
                _s_item(
                    2,
                    title="Unrelated Quantum Cryptography Survey",
                    doi="10.1000/qcs.1",
                    publication_year=2022,
                ),
            ]
        }
        openalex = {
            "status": "SUCCESS",
            "candidates": [
                _oa_item(
                    title="Keystroke Dynamics and Behavioral Biometrics via Deep Learning",
                    doi="10.1000/fzf.1",
                    publication_year=2025,
                ),
                # Completely unrelated OpenAlex entry -> must stay NEW (not ambiguous)
                _oa_item(
                    title="Autonomous Underwater Robotics Navigation",
                    doi="10.1000/aur.1",
                    publication_year=2021,
                ),
            ],
            "warnings": [],
        }

        res = compare_scholar_and_openalex_coverage(scholar, openalex)
        s = res["summary"]
        self.assertEqual(s["in_both"], 1)
        self.assertEqual(s["possible_matches"], 0)
        self.assertEqual(s["scholar_only"], 2)
        self.assertEqual(s["openalex_only"], 1)
        self.assertEqual(s["ambiguous"], 1)
        self.assertEqual(s["total_entries"], 4)

        fuzzy_conflict = next(
            e for e in res["items"]
            if e["coverage"] == "SCHOLAR_ONLY" and e["scholar_item"]["index"] == 1
        )
        self.assertTrue(fuzzy_conflict["is_ambiguous"])
        self.assertTrue(fuzzy_conflict["needs_review"])
        self.assertIsNone(fuzzy_conflict["match_classification"])
        self.assertEqual(fuzzy_conflict["match_basis"], "AMBIGUOUS_FUZZY_MATCH")
        self.assertIsNotNone(fuzzy_conflict["match_evidence"])

        unrelated_s = next(
            e for e in res["items"]
            if e["coverage"] == "SCHOLAR_ONLY" and e["scholar_item"]["index"] == 2
        )
        self.assertFalse(unrelated_s["is_ambiguous"])
        self.assertEqual(unrelated_s["match_classification"], "NEW")
        self.assertEqual(unrelated_s["match_basis"], "NONE")

        unrelated_oa = next(e for e in res["items"] if e["coverage"] == "OPENALEX_ONLY")
        self.assertFalse(unrelated_oa["is_ambiguous"])
        self.assertEqual(unrelated_oa["match_classification"], "NEW")
        self.assertEqual(unrelated_oa["match_basis"], "NONE")

        self.assertEqual(Publication.objects.count(), pub_before)
        self.assertEqual(PublicationAuthor.objects.count(), assoc_before)
