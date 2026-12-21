"""Phase 2B tests: Unified read-only Scholar vs OpenAlex vs ResearchLens coverage comparison."""

from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.discovery import compare_scholar_and_openalex_coverage
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor


def _oa_candidate(
    *,
    title: str,
    year: int,
    doi: str | None = None,
    authors: list[str] | None = None,
    dedup_class: str = "NEW",
    requires_confirmation: bool = False,
):
    return {
        "candidate": {
            "title": title,
            "publication_year": year,
            "doi": doi,
            "venue_name": "Test Venue",
            "authors": [
                {"author_name": name, "author_position": idx + 1}
                for idx, name in enumerate(authors or ["Alice Patel"])
            ],
            "metadata_source": MetadataSource.OPENALEX,
            "source_url": "https://openalex.org/W1",
        },
        "author_matches": [],
        "deduplication": {
            "classification": dedup_class,
            "requires_review": dedup_class == "FUZZY_DUPLICATE_CANDIDATE",
            "candidates": [],
        },
        "requires_confirmation": requires_confirmation,
    }


def _mock_oa_preview(
    candidates: list[dict],
    *,
    status: str = "OK",
    message: str | None = None,
    warnings: list[dict] | None = None,
    oa_id: str | None = "A123456789",
    orcid: str | None = None,
):
    return {
        "status": status,
        "message": message,
        "verified_identifiers": {"openalex_id": oa_id, "orcid": orcid},
        "summary": {"total": len(candidates)},
        "candidates": candidates,
        "warnings": warnings or [],
    }


class DiscoveryCoverageComparisonTests(TestCase):
    """Comprehensive tests for compare_scholar_and_openalex_coverage and POST /api/v1/discovery/coverage/."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.faculty_user = User.objects.create_user(
            email="cov.fac@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.faculty_user,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
            openalex_id="A123456789",
        )
        self.admin_user = User.objects.create_user(
            email="cov.admin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.client = APIClient()

    def test_permissions_and_input_validation(self):
        # Unauthenticated -> 401
        self.assertEqual(
            self.client.post("/api/v1/discovery/coverage/", {"records": []}, format="json").status_code,
            401,
        )
        # DEPT_ADMIN without faculty profile -> 403
        self.client.force_authenticate(user=self.admin_user)
        self.assertEqual(
            self.client.post(
                "/api/v1/discovery/coverage/",
                {"bibtex": "@article{k, title={T}, author={Alice Patel}, year={2024}}"},
                format="json",
            ).status_code,
            403,
        )
        # Both bibtex and records -> 400
        self.client.force_authenticate(user=self.faculty_user)
        self.assertEqual(
            self.client.post(
                "/api/v1/discovery/coverage/",
                {
                    "bibtex": "@article{k, title={T}, author={Alice Patel}, year={2024}}",
                    "records": [{"title": "T", "publication_year": 2024, "authors": ["Alice Patel"]}],
                },
                format="json",
            ).status_code,
            400,
        )
        # Neither -> 400
        self.assertEqual(
            self.client.post("/api/v1/discovery/coverage/", {}, format="json").status_code,
            400,
        )

    @patch("publications.views.preview_faculty_works_discovery")
    def test_doi_exact_title_year_year_mismatch_rl_status_and_zero_writes(self, mock_oa):
        existing_pub = Publication.objects.create(
            title="Existing Canonical Paper",
            publication_year=2023,
            doi="10.1000/EXISTING",
            metadata_source=MetadataSource.CROSSREF,
        )
        PublicationAuthor.objects.create(
            publication=existing_pub,
            faculty=self.faculty,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        pub_count_before = Publication.objects.count()
        assoc_count_before = PublicationAuthor.objects.count()

        mock_oa.return_value = _mock_oa_preview(
            [
                # Matches Scholar #0 via exact normalized DOI (different casing/prefix & punctuation)
                _oa_candidate(
                    title="Existing Canonical Paper!",
                    year=2023,
                    doi="https://doi.org/10.1000/existing",
                    dedup_class="EXACT_DOI_MATCH",
                ),
                # Matches Scholar #1 via exact normalized title + year (no DOI)
                _oa_candidate(
                    title="Title-Only Match: Study",
                    year=2024,
                    doi=None,
                    dedup_class="NEW",
                ),
                # Same title as Scholar #2, DIFFERENT year -> must NOT match
                _oa_candidate(
                    title="Year Sensitive Work",
                    year=2022,
                    doi=None,
                    dedup_class="NEW",
                ),
                # OpenAlex only
                _oa_candidate(
                    title="OpenAlex Exclusive Paper",
                    year=2025,
                    doi="10.1000/oa-only",
                    dedup_class="NEW",
                ),
            ]
        )

        payload = {
            "records": [
                {
                    "title": "Existing Canonical Paper",
                    "publication_year": 2023,
                    "doi": "doi:10.1000/EXISTING",
                    "authors": ["Alice Patel"],
                },
                {
                    "title": "Title Only Match Study",
                    "publication_year": 2024,
                    "authors": ["Alice Patel"],
                },
                {
                    "title": "Year Sensitive Work",
                    "publication_year": 2025,
                    "authors": ["Alice Patel"],
                },
                {
                    "title": "Scholar Exclusive Paper",
                    "publication_year": 2021,
                    "authors": ["Alice Patel"],
                },
                # Invalid Scholar entry (missing title)
                {
                    "title": "",
                    "publication_year": 2024,
                    "authors": ["Alice Patel"],
                },
            ]
        }

        self.client.force_authenticate(user=self.faculty_user)
        res = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res.status_code, 200)

        data = res.data
        summary = data["summary"]
        self.assertEqual(summary["scholar_total"], 5)
        self.assertEqual(summary["scholar_valid"], 4)
        self.assertEqual(summary["scholar_invalid"], 1)
        self.assertEqual(summary["openalex_total"], 4)
        self.assertEqual(summary["in_both"], 2)
        self.assertEqual(summary["possible_matches"], 1)
        self.assertEqual(summary["scholar_only"], 1)
        self.assertEqual(summary["openalex_only"], 1)
        # Unique valid entries = 2 (IN_BOTH) + 1 (POSSIBLE_MATCH) + 1 (SCHOLAR_ONLY) + 1 (OPENALEX_ONLY) = 5
        self.assertEqual(summary["total_entries"], 5)
        self.assertEqual(summary["present_in_researchlens"], 1)
        self.assertEqual(summary["missing_from_researchlens"], 4)
        self.assertEqual(summary["researchlens_needs_review"], 0)

        bases = {(e["coverage"], e["match_basis"], e["researchlens_status"]) for e in data["items"]}
        self.assertIn(("IN_BOTH", "DOI_EXACT", "PRESENT"), bases)
        self.assertIn(("IN_BOTH", "STRONG_BIBLIOGRAPHIC", "MISSING"), bases)
        self.assertIn(("POSSIBLE_MATCH", "FUZZY_CANDIDATE", "MISSING"), bases)
        self.assertIn(("SCHOLAR_ONLY", "NONE", "MISSING"), bases)
        self.assertIn(("OPENALEX_ONLY", "NONE", "MISSING"), bases)
        self.assertIn(("INVALID", "NONE", None), bases)

        # Zero DB writes
        self.assertEqual(Publication.objects.count(), pub_count_before)
        self.assertEqual(PublicationAuthor.objects.count(), assoc_count_before)

    def test_duplicate_doi_and_title_year_ambiguity_flagged_and_preserved(self):
        scholar_preview = {
            "items": [
                {
                    "index": 0,
                    "classification": "NEW",
                    "errors": [],
                    "record": {"title": "Dup DOI A", "publication_year": 2024, "doi": "10.1000/dup"},
                },
                {
                    "index": 1,
                    "classification": "NEW",
                    "errors": [],
                    "record": {"title": "Dup DOI B", "publication_year": 2024, "doi": "10.1000/DUP"},
                },
                {
                    "index": 2,
                    "classification": "TITLE_YEAR_CANDIDATE",
                    "errors": [],
                    "record": {"title": "Same Title", "publication_year": 2023, "doi": None},
                },
                {
                    "index": 3,
                    "classification": "TITLE_YEAR_CANDIDATE",
                    "errors": [],
                    "record": {"title": "Same Title!", "publication_year": 2023, "doi": None},
                },
            ]
        }
        oa_preview = _mock_oa_preview(
            [
                _oa_candidate(title="Dup DOI OA", year=2024, doi="10.1000/dup", dedup_class="NEW"),
                _oa_candidate(title="Same Title", year=2023, doi=None, dedup_class="FUZZY_DUPLICATE_CANDIDATE"),
            ]
        )

        result = compare_scholar_and_openalex_coverage(scholar_preview, oa_preview)
        self.assertEqual(result["summary"]["in_both"], 0)
        self.assertEqual(result["summary"]["scholar_only"], 4)
        self.assertEqual(result["summary"]["openalex_only"], 2)
        self.assertEqual(result["summary"]["total_entries"], 6)
        self.assertEqual(result["summary"]["needs_review"], 6)

        doi_ambig = [e for e in result["items"] if e["match_basis"] == "AMBIGUOUS_DOI"]
        ty_ambig = [e for e in result["items"] if e["match_basis"] == "AMBIGUOUS_TITLE_YEAR"]
        self.assertEqual(len(doi_ambig), 3)
        self.assertEqual(len(ty_ambig), 3)
        self.assertTrue(all(e["is_ambiguous"] and e["needs_review"] for e in result["items"]))

    @patch("publications.views.preview_faculty_works_discovery")
    def test_missing_unverified_identifiers_and_provider_error_preserve_scholar_results(self, mock_oa):
        self.client.force_authenticate(user=self.faculty_user)
        payload = {
            "bibtex": "@article{p1, title={My Scholar Paper}, author={Alice Patel}, year={2024}, journal={IEEE}}"
        }

        # Missing/unverified identifiers -> OPENALEX_UNAVAILABLE (never SCHOLAR_ONLY)
        mock_oa.return_value = _mock_oa_preview(
            [],
            status="UNVERIFIED_IDENTIFIERS",
            message="No configured OpenAlex ID or ORCID could be verified.",
            warnings=[{"provider": "OPENALEX", "message": "Identifier not verified."}],
            oa_id=None,
        )
        res1 = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.data["openalex_status"], "UNVERIFIED_IDENTIFIERS")
        self.assertFalse(res1.data["openalex_available"])
        self.assertEqual(res1.data["summary"]["scholar_only"], 0)
        self.assertEqual(res1.data["summary"]["openalex_unavailable"], 1)
        self.assertEqual(res1.data["summary"]["missing_from_researchlens"], 1)
        self.assertEqual(res1.data["items"][0]["coverage"], "OPENALEX_UNAVAILABLE")
        self.assertEqual(len(res1.data["warnings"]), 1)

        # Missing identifiers (IDENTIFIER_REQUIRED) -> OPENALEX_UNAVAILABLE
        mock_oa.return_value = _mock_oa_preview(
            [],
            status="IDENTIFIER_REQUIRED",
            message="Configure and verify an OpenAlex ID or ORCID.",
            warnings=[],
            oa_id=None,
        )
        res_id = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res_id.status_code, 200)
        self.assertEqual(res_id.data["openalex_status"], "IDENTIFIER_REQUIRED")
        self.assertFalse(res_id.data["openalex_available"])
        self.assertEqual(res_id.data["summary"]["scholar_only"], 0)
        self.assertEqual(res_id.data["summary"]["openalex_unavailable"], 1)
        self.assertEqual(res_id.data["summary"]["missing_from_researchlens"], 1)

        # Unexpected OpenAlex provider failure -> OPENALEX_UNAVAILABLE (still preserves RL status)
        mock_oa.side_effect = RuntimeError("OpenAlex timeout")
        res2 = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.data["openalex_status"], "ERROR")
        self.assertFalse(res2.data["openalex_available"])
        self.assertEqual(res2.data["summary"]["scholar_only"], 0)
        self.assertEqual(res2.data["summary"]["openalex_unavailable"], 1)
        self.assertEqual(res2.data["summary"]["missing_from_researchlens"], 1)
        self.assertTrue(res2.data["warnings"])

    @patch("publications.views.preview_faculty_works_discovery")
    def test_partial_openalex_results_preserved(self, mock_oa):
        self.client.force_authenticate(user=self.faculty_user)
        mock_oa.return_value = _mock_oa_preview(
            [_oa_candidate(title="Partial OA Work", year=2024, doi="10.1000/part")],
            status="PARTIAL",
            warnings=[{"provider": "OPENALEX", "message": "Reached 4-page retrieval cap."}],
        )
        res = self.client.post(
            "/api/v1/discovery/coverage/",
            {
                "records": [
                    {
                        "title": "Partial OA Work",
                        "publication_year": 2024,
                        "doi": "10.1000/part",
                        "authors": ["Alice Patel"],
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["openalex_status"], "PARTIAL")
        self.assertEqual(res.data["summary"]["in_both"], 1)
        self.assertEqual(len(res.data["warnings"]), 1)

    @patch("publications.views.preview_faculty_works_discovery")
    def test_real_world_bibtex_export_patterns_and_isolation(self, mock_oa):
        """Synthetic anonymized fixture mirroring real Scholar export data-quality patterns."""
        pub_count_before = Publication.objects.count()
        assoc_count_before = PublicationAuthor.objects.count()

        # OpenAlex returns one title+year match (no DOI) and one paper whose DOI appears in
        # the Scholar export only inside the unexpected `organization` field.
        mock_oa.return_value = _mock_oa_preview(
            [
                _oa_candidate(
                    title="Discrete Protocol Study: Differentiating Slow Start and Avoidance",
                    year=2024,
                    doi=None,
                    dedup_class="NEW",
                ),
                _oa_candidate(
                    title="Completely Different OpenAlex Title",
                    year=2025,
                    doi="10.9999/unexpected-org-doi",
                    dedup_class="NEW",
                ),
            ]
        )

        synthetic_bibtex = """
@article{anon2024multiline,
  title={Discrete Protocol Study:
    Differentiating Slow Start and Avoidance},
  author={Patel, Asha and
    Mehta, Rohan},
  journal={International Journal of
    Example Engineering \\& Systems},
  year={2024}
}

@article{anon_missing_year_1,
  title={Analysis of Distributed Image Frameworks},
  author={Verma, Kiran and Patel, Asha}
}

@article{anon_missing_year_2,
  title={Feature Extraction Pipeline},
  author={Verma, Kiran and Patel, Asha}
}

@inproceedings{anon2025orgdoi,
  title={Scalable Evidence Management:
    A Review},
  author={Rao, Meera, Asha Patel, R. K. Mehta},
  booktitle={Example Journal of Cyber Forensics},
  year={2025},
  organization={https://doi.org/10.9999/unexpected-org-doi}
}

@article{anon2023paren_author,
  title={Composite Congestion Control},
  author={Patel, A (Patel, Asha) and Mehta, RK (Mehta, R. K.)},
  journal={Journal of Network Studies},
  year={2023}
}

@inproceedings{anon2025conf_a,
  title={Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse
    Trajectories for Bot Detection},
  author={Joshi, Nina and Patel, Asha},
  booktitle={International Conference on Computing Security},
  year={2025}
}

@inproceedings{anon2026conf_b,
  title={Trajectories for Bot Detection},
  author={Joshi, Nina and Patel, Asha},
  booktitle={Computing Security: 6th International Conference, Proceedings},
  year={2026}
}
"""

        self.client.force_authenticate(user=self.faculty_user)
        res = self.client.post(
            "/api/v1/discovery/coverage/",
            {"bibtex": synthetic_bibtex},
            format="json",
        )
        self.assertEqual(res.status_code, 200)

        summary = res.data["summary"]
        self.assertEqual(summary["scholar_total"], 7)
        # Missing-year records remain eligible for coverage comparison (not silently marked INVALID).
        self.assertEqual(summary["scholar_valid"], 7)
        self.assertEqual(summary["scholar_invalid"], 0)
        self.assertEqual(summary["missing_year"], 2)
        self.assertEqual(summary["openalex_total"], 2)
        # anon2024multiline surfaces as POSSIBLE_MATCH (requires review because BibTeX author order/format
        # differs from OpenAlex strong-match criteria).
        # anon2025orgdoi must NOT silently promote `organization` to `doi` and auto-match.
        self.assertEqual(summary["in_both"], 0)
        self.assertEqual(summary["possible_matches"], 1)
        self.assertEqual(summary["scholar_only"], 6)
        self.assertEqual(summary["openalex_only"], 1)
        self.assertEqual(summary["total_entries"], 8)

        items = res.data["items"]
        missing_year_items = [e for e in items if e["missing_year"]]
        self.assertEqual(len(missing_year_items), 2)
        for my_item in missing_year_items:
            self.assertEqual(my_item["coverage"], "SCHOLAR_ONLY")
            self.assertEqual(my_item["researchlens_status"], "NEEDS_REVIEW")
            self.assertTrue(my_item["year_required_for_import"])
            self.assertTrue(my_item["needs_review"])
            self.assertIn(
                "A valid publication_year >= 1 is required.",
                my_item["scholar_item"]["errors"],
            )

        # Multiline title surfaced as POSSIBLE_MATCH (requires review, not confirmed IN_BOTH)
        matched = [e for e in items if e["coverage"] == "POSSIBLE_MATCH"]
        self.assertEqual(len(matched), 1)
        self.assertEqual(matched[0]["match_basis"], "FUZZY_CANDIDATE")
        self.assertEqual(matched[0]["match_classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertTrue(matched[0]["needs_review"])
        self.assertEqual(
            matched[0]["scholar_item"]["record"]["title"],
            "Discrete Protocol Study: Differentiating Slow Start and Avoidance",
        )

        # DOI inside `organization` was NOT silently promoted to `doi`
        org_doi_entry = next(
            e
            for e in items
            if e["coverage"] == "SCHOLAR_ONLY"
            and "Scalable Evidence Management" in e["scholar_item"]["record"]["title"]
        )
        self.assertIsNone(org_doi_entry["scholar_item"]["record"]["doi"])
        # Unconventional comma-separated author string preserved rather than silently rewritten
        self.assertEqual(
            org_doi_entry["scholar_item"]["record"]["authors"][0]["author_name"],
            "Rao, Meera, Asha Patel, R. K. Mehta",
        )

        # Parenthetical author format preserved without crashing
        paren_entry = next(
            e
            for e in items
            if e["coverage"] == "SCHOLAR_ONLY"
            and e["scholar_item"]["record"]["title"] == "Composite Congestion Control"
        )
        self.assertEqual(
            [a["author_name"] for a in paren_entry["scholar_item"]["record"]["authors"]],
            ["Patel, A (Patel, Asha)", "Mehta, RK (Mehta, R. K.)"],
        )

        # Similar conference records remain separate SCHOLAR_ONLY entries (never auto-merged)
        conf_entries = [
            e
            for e in items
            if e["coverage"] == "SCHOLAR_ONLY"
            and "Trajectories for Bot Detection" in e["scholar_item"]["record"]["title"]
        ]
        self.assertEqual(len(conf_entries), 2)

        # Zero DB writes
        self.assertEqual(Publication.objects.count(), pub_count_before)
        self.assertEqual(PublicationAuthor.objects.count(), assoc_count_before)

    @patch("publications.views.preview_faculty_works_discovery")
    def test_missing_year_doi_match_no_title_only_and_import_guard(self, mock_oa):
        existing_pub = Publication.objects.create(
            title="Existing Paper Matched By DOI",
            publication_year=2022,
            doi="10.5555/my-doi-paper",
            metadata_source=MetadataSource.CROSSREF,
        )
        PublicationAuthor.objects.create(
            publication=existing_pub,
            faculty=self.faculty,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        pub_count_before = Publication.objects.count()

        mock_oa.return_value = _mock_oa_preview(
            [
                _oa_candidate(
                    title="Existing Paper Matched By DOI",
                    year=2022,
                    doi="https://doi.org/10.5555/MY-DOI-PAPER",
                    dedup_class="EXACT_DOI_MATCH",
                ),
                {
                    "candidate": {
                        "title": "Same Title Without Year Or DOI",
                        "publication_year": None,
                        "doi": None,
                        "authors": [{"author_name": "Alice Patel", "author_position": 1}],
                        "metadata_source": MetadataSource.OPENALEX,
                        "source_url": "https://openalex.org/W_NOYEAR",
                    },
                    "author_matches": [],
                    "deduplication": {
                        "classification": "NEW",
                        "requires_review": False,
                        "candidates": [],
                    },
                    "requires_confirmation": False,
                },
            ]
        )

        bibtex = """
@article{my_with_doi,
  title={Existing Paper Matched By DOI},
  author={Alice Patel},
  doi={10.5555/my-doi-paper}
}

@article{my_without_doi,
  title={Same Title Without Year Or DOI},
  author={Alice Patel}
}

@article{structurally_bad,
  title={Missing Both Year And Author}
}
"""
        self.client.force_authenticate(user=self.faculty_user)
        res = self.client.post(
            "/api/v1/discovery/coverage/",
            {"bibtex": bibtex},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        summary = res.data["summary"]
        self.assertEqual(summary["scholar_total"], 3)
        self.assertEqual(summary["scholar_valid"], 2)
        self.assertEqual(summary["scholar_invalid"], 1)  # missing author stays INVALID
        # Only my_with_doi is confirmed IN_BOTH via DOI_EXACT; my_without_doi surfaces as
        # POSSIBLE_MATCH (requires human review, NOT confirmed IN_BOTH).
        self.assertEqual(summary["in_both"], 1)
        self.assertEqual(summary["possible_matches"], 1)
        self.assertEqual(summary["scholar_only"], 0)
        self.assertEqual(summary["openalex_only"], 0)

        doi_entry = next(e for e in res.data["items"] if e["coverage"] == "IN_BOTH")
        self.assertEqual(doi_entry["match_basis"], "DOI_EXACT")
        self.assertEqual(doi_entry["researchlens_status"], "PRESENT")
        self.assertTrue(doi_entry["missing_year"])
        self.assertFalse(doi_entry["year_required_for_import"])

        # Both sides missing year & DOI remain flagged for human review as POSSIBLE_MATCH (never IN_BOTH)
        fuzzy_my = next(e for e in res.data["items"] if e["coverage"] == "POSSIBLE_MATCH")
        self.assertEqual(fuzzy_my["match_classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertEqual(fuzzy_my["match_basis"], "FUZZY_CANDIDATE")
        self.assertEqual(fuzzy_my["researchlens_status"], "NEEDS_REVIEW")
        self.assertTrue(fuzzy_my["missing_year"])
        self.assertTrue(fuzzy_my["year_required_for_import"])
        self.assertTrue(fuzzy_my["needs_review"])
        self.assertIsNotNone(fuzzy_my["match_evidence"])

        # Missing-year record CANNOT be imported as a new canonical publication without resolving year
        imp_res = self.client.post(
            "/api/v1/discovery/import/",
            {
                "bibtex": "@article{my_without_doi, title={Same Title Without Year Or DOI}, author={Alice Patel}}",
            },
            format="json",
        )
        self.assertEqual(imp_res.status_code, 200)
        self.assertEqual(imp_res.data["created_publications"], 0)
        self.assertEqual(imp_res.data["errors"], 1)
        self.assertEqual(imp_res.data["items"][0]["classification"], "INVALID")
        self.assertEqual(Publication.objects.count(), pub_count_before)

    @patch("publications.discovery.OpenAlexClient.fetch_author_works")
    @patch("publications.discovery.verify_researcher_identifier")
    def test_provider_status_failed_empty_success_and_partial(self, mock_verify, mock_fetch):
        mock_verify.return_value = {
            "status": "VERIFIED_MATCH",
            "normalized_identifier": "A123456789",
            "warning": None,
        }
        self.client.force_authenticate(user=self.faculty_user)
        payload = {
            "records": [
                {
                    "title": "Status Check Paper",
                    "publication_year": 2024,
                    "doi": "10.1000/status-check",
                    "authors": ["Alice Patel"],
                }
            ]
        }

        # FAILED (actual OpenAlexClient.fetch_author_works return shape) -> OPENALEX_UNAVAILABLE
        mock_fetch.return_value = {
            "status": "FAILED",
            "candidates": [],
            "warnings": ["OpenAlex rate limit exceeded (HTTP 429)."],
        }
        res_failed = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res_failed.status_code, 200)
        self.assertEqual(res_failed.data["openalex_status"], "FAILED")
        self.assertFalse(res_failed.data["openalex_available"])
        self.assertEqual(res_failed.data["summary"]["scholar_only"], 0)
        self.assertEqual(res_failed.data["summary"]["openalex_unavailable"], 1)
        self.assertEqual(res_failed.data["summary"]["missing_from_researchlens"], 1)
        self.assertEqual(res_failed.data["items"][0]["coverage"], "OPENALEX_UNAVAILABLE")
        self.assertEqual(res_failed.data["items"][0]["researchlens_status"], "MISSING")
        self.assertEqual(
            res_failed.data["warnings"],
            [{"provider": MetadataSource.OPENALEX, "message": "OpenAlex rate limit exceeded (HTTP 429)."}],
        )

        # EMPTY -> available (successful retrieval with zero works) -> SCHOLAR_ONLY
        mock_fetch.return_value = {
            "status": "EMPTY",
            "candidates": [],
            "warnings": [],
        }
        res_empty = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res_empty.status_code, 200)
        self.assertEqual(res_empty.data["openalex_status"], "EMPTY")
        self.assertTrue(res_empty.data["openalex_available"])
        self.assertEqual(res_empty.data["summary"]["scholar_only"], 1)
        self.assertEqual(res_empty.data["summary"]["openalex_unavailable"], 0)
        self.assertEqual(res_empty.data["items"][0]["coverage"], "SCHOLAR_ONLY")

        # SUCCESS -> available -> normal comparison
        mock_fetch.return_value = {
            "status": "SUCCESS",
            "candidates": [
                _oa_candidate(
                    title="Status Check Paper",
                    year=2024,
                    doi="10.1000/status-check",
                )["candidate"]
            ],
            "warnings": [],
        }
        res_ok = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res_ok.status_code, 200)
        self.assertEqual(res_ok.data["openalex_status"], "SUCCESS")
        self.assertTrue(res_ok.data["openalex_available"])
        self.assertEqual(res_ok.data["summary"]["in_both"], 1)
        self.assertEqual(res_ok.data["summary"]["openalex_unavailable"], 0)

        # PARTIAL -> available with warnings preserved
        mock_fetch.return_value = {
            "status": "PARTIAL",
            "candidates": [
                _oa_candidate(
                    title="Status Check Paper",
                    year=2024,
                    doi="10.1000/status-check",
                )["candidate"]
            ],
            "warnings": ["OpenAlex pagination cap reached."],
        }
        res_partial = self.client.post("/api/v1/discovery/coverage/", payload, format="json")
        self.assertEqual(res_partial.status_code, 200)
        self.assertEqual(res_partial.data["openalex_status"], "PARTIAL")
        self.assertTrue(res_partial.data["openalex_available"])
        self.assertEqual(res_partial.data["summary"]["in_both"], 1)
        self.assertEqual(res_partial.data["summary"]["openalex_unavailable"], 0)
        self.assertEqual(
            res_partial.data["warnings"],
            [{"provider": MetadataSource.OPENALEX, "message": "OpenAlex pagination cap reached."}],
        )


class ScholarConfirmedNewIndicesTests(TestCase):
    """Phase 2C regression tests for Scholar discovery confirmed_new_indices and partial batches."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="p2c.fac@ddu.ac.in",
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
            email="p2c.other@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.other_faculty = FacultyProfile.objects.create(
            user=self.other_user,
            department=self.dept,
            full_name="Bob Mehta",
            designation="Assistant Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

        self.existing_pub = Publication.objects.create(
            title="Shared Title Conference Paper",
            publication_year=2025,
            venue_name="IEEE Conference A",
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=self.existing_pub,
            faculty=self.other_faculty,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        PublicationAuthor.objects.create(
            publication=self.existing_pub,
            faculty=None,
            author_name="Alice Patel",
            author_position=2,
            approval_status=None,
        )

    def test_confirmed_new_creates_separate_publication_and_pending_assoc(self):
        pub_before = Publication.objects.count()
        # Same title + year as existing_pub, but genuinely different authors and venue
        res = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "venue_name": "ACM Workshop B",
                        "authors": ["Alice Patel", "Carol Shah"],
                    }
                ],
                "confirmed_new_indices": [0],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["created_publications"], 1)
        self.assertEqual(res.data["created_pending_associations"], 1)
        self.assertEqual(Publication.objects.count(), pub_before + 1)
        new_pub_id = res.data["items"][0]["publication_id"]
        self.assertNotEqual(str(new_pub_id), str(self.existing_pub.id))
        new_assoc = PublicationAuthor.objects.get(publication_id=new_pub_id, faculty=self.faculty)
        self.assertEqual(new_assoc.approval_status, ApprovalStatus.PENDING)
        self.assertEqual(new_assoc.author_position, 1)

    def test_confirmed_existing_reuses_and_preserves_existing_association(self):
        # First reuse links Alice as PENDING at canonical position 2 (fuzzy venue mismatch)
        res1 = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "venue_name": "Other Venue",
                        "authors": ["Bob Mehta", "Alice Patel"],
                    }
                ],
                "confirmed_matches": {"0": str(self.existing_pub.id)},
                "author_positions": {"0": 2},
            },
            format="json",
        )
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.data["reused_publications"], 1)
        self.assertEqual(res1.data["created_pending_associations"], 1)

        assoc = PublicationAuthor.objects.get(publication=self.existing_pub, faculty=self.faculty)
        assoc.approval_status = ApprovalStatus.APPROVED
        assoc.is_removed = True
        assoc.save(update_fields=["approval_status", "is_removed"])

        # Re-importing preserves APPROVED + is_removed with zero duplicate rows
        res2 = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "venue_name": "Other Venue",
                        "authors": ["Alice Patel", "Bob Mehta"],
                    }
                ],
                "confirmed_matches": {"0": str(self.existing_pub.id)},
            },
            format="json",
        )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.data["preserved_existing_associations"], 1)
        self.assertEqual(
            PublicationAuthor.objects.filter(publication=self.existing_pub, faculty=self.faculty).count(),
            1,
        )
        assoc.refresh_from_db()
        self.assertEqual(assoc.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(assoc.is_removed)

    def test_conflicting_and_invalid_confirmed_new_indices_rejected(self):
        # Overlap between confirmed_matches and confirmed_new_indices -> 400
        res_overlap = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "authors": ["Alice Patel", "Bob Mehta"],
                    }
                ],
                "confirmed_matches": {"0": str(self.existing_pub.id)},
                "confirmed_new_indices": [0],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_overlap.status_code, 400)

        # Out of range index -> 400
        res_oob = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "authors": ["Alice Patel", "Bob Mehta"],
                    }
                ],
                "confirmed_new_indices": [5],
            },
            format="json",
        )
        self.assertEqual(res_oob.status_code, 400)

        # Using confirmed_new_indices on a NEW (non-TITLE_YEAR_CANDIDATE) record -> 400
        res_wrong_class = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Completely Unique Paper",
                        "publication_year": 2024,
                        "authors": ["Alice Patel"],
                    }
                ],
                "confirmed_new_indices": [0],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_wrong_class.status_code, 400)

    def test_stale_position_mismatch_duplicate_prevention_and_partial_batch(self):
        # Stale/mismatched position on canonical reuse (pos 1 is Bob Mehta, not Alice Patel)
        res_stale = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "venue_name": "Other Venue",
                        "authors": ["Alice Patel", "Bob Mehta"],
                    }
                ],
                "confirmed_matches": {"0": str(self.existing_pub.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_stale.status_code, 200)
        self.assertEqual(res_stale.data["errors"], 1)
        self.assertFalse(
            PublicationAuthor.objects.filter(publication=self.existing_pub, faculty=self.faculty).exists()
        )

        # Partial batch:
        # 0: INVALID (missing year)
        # 1: NEW with confirmed pos -> CREATED
        # 2: FUZZY_DUPLICATE_CANDIDATE with no decision -> SKIPPED
        # 3: FUZZY_DUPLICATE_CANDIDATE confirmed_new with out-of-range author_position -> ERROR
        # 4: STRONG_BIBLIOGRAPHIC_MATCH -> safely reused (no confirmed_new_indices needed)
        pub_before = Publication.objects.count()
        res_batch = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {"title": "Missing Year Entry", "authors": ["Alice Patel"]},
                    {"title": "Brand New Valid Paper", "publication_year": 2024, "authors": ["Alice Patel"]},
                    {"title": "Shared Title Conference Paper", "publication_year": 2025, "authors": ["Alice Patel"]},
                    {"title": "Shared Title Conference Paper", "publication_year": 2025, "authors": ["Alice Patel"]},
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "venue_name": "IEEE Conference A",
                        "authors": ["Bob Mehta", "Alice Patel"],
                    },
                ],
                "confirmed_new_indices": [3],
                "author_positions": {"1": 1, "3": 5, "4": 2},
            },
            format="json",
        )
        self.assertEqual(res_batch.status_code, 200)
        self.assertEqual(res_batch.data["created_publications"], 1)
        self.assertEqual(res_batch.data["reused_publications"], 1)
        self.assertEqual(res_batch.data["skipped_unconfirmed_candidates"], 1)
        self.assertEqual(res_batch.data["errors"], 2)
        self.assertEqual(Publication.objects.count(), pub_before + 1)

    def test_confirmed_reuse_allows_reordered_scholar_authors_and_rejects_wrong_canonical_pos(self):
        reordered_pub = Publication.objects.create(
            title="Reordered Authors Paper",
            publication_year=2025,
            venue_name="IEEE Venue",
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=reordered_pub,
            faculty=None,
            author_name="Author A",
            author_position=1,
        )
        PublicationAuthor.objects.create(
            publication=reordered_pub,
            faculty=None,
            author_name="Alice Patel",
            author_position=2,
        )
        PublicationAuthor.objects.create(
            publication=reordered_pub,
            faculty=None,
            author_name="Author C",
            author_position=3,
        )

        # Wrong canonical position (1 = Author A) must be rejected (fuzzy venue mismatch)
        res_bad = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Reordered Authors Paper",
                        "publication_year": 2025,
                        "venue_name": "Other Venue",
                        "authors": ["Alice Patel", "Author A", "Author C"],
                    }
                ],
                "confirmed_matches": {"0": str(reordered_pub.id)},
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_bad.status_code, 200)
        self.assertEqual(res_bad.data["errors"], 1)
        self.assertFalse(
            PublicationAuthor.objects.filter(publication=reordered_pub, faculty=self.faculty).exists()
        )

        # Correct canonical position (2 = Alice Patel) succeeds despite Scholar order differing
        res_ok = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Reordered Authors Paper",
                        "publication_year": 2025,
                        "venue_name": "Other Venue",
                        "authors": ["Alice Patel", "Author A", "Author C"],
                    }
                ],
                "confirmed_matches": {"0": str(reordered_pub.id)},
                "author_positions": {"0": 2},
            },
            format="json",
        )
        self.assertEqual(res_ok.status_code, 200)
        self.assertEqual(res_ok.data["reused_publications"], 1)
        self.assertEqual(res_ok.data["created_pending_associations"], 1)

        canonical_after = list(
            PublicationAuthor.objects.filter(publication=reordered_pub)
            .order_by("author_position")
            .values_list("author_position", "author_name", "faculty_id")
        )
        self.assertEqual(
            canonical_after,
            [
                (1, "Author A", None),
                (2, "Alice Patel", self.faculty.id),
                (3, "Author C", None),
            ],
        )

    def test_confirmed_new_outcome_classification_distinguishes_created_exact_doi_and_strong_match(self):
        # 1. Strong bibliographic match safely reused without confirmed_new_indices
        pub_before = Publication.objects.count()
        res_strong = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Shared Title Conference Paper",
                        "publication_year": 2025,
                        "venue_name": "IEEE Conference A",
                        "authors": ["Bob Mehta", "Alice Patel"],
                    }
                ],
                "author_positions": {"0": 2},
            },
            format="json",
        )
        self.assertEqual(res_strong.status_code, 200)
        self.assertEqual(res_strong.data["reused_publications"], 1)
        self.assertEqual(res_strong.data["items"][0]["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertEqual(res_strong.data["items"][0]["action"], "REUSED_STRONG_MATCH")
        self.assertEqual(Publication.objects.count(), pub_before)

        # 2. Deterministic mock of ingest_publication_candidate returning EXACT_DOI_MATCH / REUSED
        #    (verifies import_discovered_records classification mapping without calling real ingestion)
        doi_pub = Publication.objects.create(
            title="DOI Match Canonical",
            publication_year=2024,
            venue_name="Canonical Venue",
            doi="10.9000/exact-doi-test",
            metadata_source=MetadataSource.CROSSREF,
        )
        PublicationAuthor.objects.create(
            publication=doi_pub,
            faculty=None,
            author_name="Alice Patel",
            author_position=1,
        )
        from unittest.mock import patch as _patch

        with _patch(
            "publications.ingestion.ingest_publication_candidate",
            return_value={
                "action": "REUSED",
                "classification": "EXACT_DOI_MATCH",
                "publication_id": str(doi_pub.id),
                "created_associations": [],
                "preserved_associations": [],
            },
        ):
            res_doi = self.client.post(
                "/api/v1/discovery/import/",
                {
                    "records": [
                        {
                            "title": "DOI Match Canonical",
                            "publication_year": 2024,
                            "venue_name": "Different Venue",
                            "doi": None,
                            "authors": ["Alice Patel"],
                        }
                    ],
                    "confirmed_new_indices": [0],
                    "author_positions": {"0": 1},
                },
                format="json",
            )
        self.assertEqual(res_doi.status_code, 200)
        self.assertEqual(res_doi.data["reused_publications"], 1)
        self.assertEqual(res_doi.data["items"][0]["classification"], "EXACT_DOI_MATCH")
        self.assertEqual(res_doi.data["items"][0]["action"], "REUSED_EXACT_DOI")

        # 3. Genuinely new record creates a new publication with action=CREATED
        pub_before_new = Publication.objects.count()
        res_new = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Genuinely Distinct New Paper",
                        "publication_year": 2024,
                        "venue_name": "Different Venue",
                        "authors": ["Alice Patel"],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_new.status_code, 200)
        self.assertEqual(res_new.data["created_publications"], 1)
        self.assertEqual(res_new.data["items"][0]["action"], "CREATED")
        self.assertEqual(Publication.objects.count(), pub_before_new + 1)

    def test_real_exact_doi_import_reuses_existing_without_duplicate(self):
        doi_pub = Publication.objects.create(
            title="Real Exact DOI Canonical Paper",
            publication_year=2024,
            doi="10.9000/real-exact-doi",
            metadata_source=MetadataSource.CROSSREF,
        )
        PublicationAuthor.objects.create(
            publication=doi_pub,
            faculty=None,
            author_name="Alice Patel",
            author_position=1,
        )
        pub_before = Publication.objects.count()

        res = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "Real Exact DOI Canonical Paper",
                        "publication_year": 2024,
                        "doi": "https://doi.org/10.9000/REAL-EXACT-DOI",
                        "authors": ["Alice Patel"],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["created_publications"], 0)
        self.assertEqual(res.data["reused_publications"], 1)
        self.assertEqual(res.data["created_pending_associations"], 1)
        self.assertEqual(res.data["items"][0]["classification"], "EXACT_DOI_MATCH")
        self.assertEqual(res.data["items"][0]["action"], "REUSED_EXACT_DOI")
        self.assertEqual(str(res.data["items"][0]["publication_id"]), str(doi_pub.id))
        self.assertEqual(Publication.objects.count(), pub_before)
