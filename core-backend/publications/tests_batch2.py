"""Batch 2 tests covering Phases 4, 5, and 6 (providers, author matching, deduplication, merge)."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import httpx
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.author_matching import match_authors_to_faculty, normalize_person_name
from publications.deduplication import classify_publication_candidate, merge_publications
from publications.discovery import parse_bibtex_entries, parse_structured_records
from publications.models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor, VenueType
from publications.providers import CrossrefClient, OpenAlexClient


def _mock_httpx_client(side_effect_or_return):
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
    return fake_client, cm


def _oa_work(
    *,
    oa_id="https://openalex.org/W1",
    title="Deep Learning for Research",
    doi="https://doi.org/10.1000/test.1",
    year=2024,
    authors=None,
    abstract_idx=None,
):
    return {
        "id": oa_id,
        "title": title,
        "doi": doi,
        "publication_year": year,
        "publication_date": f"{year}-05-10",
        "type": "article",
        "primary_location": {
            "landing_page_url": "https://publisher.example/paper",
            "source": {
                "display_name": "Journal of Testing",
                "host_organization_name": "Test Publisher",
            },
        },
        "abstract_inverted_index": abstract_idx
        if abstract_idx is not None
        else {"Hello": [0], "world": [1]},
        "topics": [{"display_name": "Machine Learning"}],
        "authorships": authors
        if authors is not None
        else [
            {
                "author": {
                    "id": "https://openalex.org/A5023888391",
                    "display_name": "Alice Sharma",
                    "orcid": "https://orcid.org/0000-0002-1825-0097",
                }
            }
        ],
    }


class OpenAlexAuthorWorksProviderTests(TestCase):
    @override_settings(OPENALEX_MAILTO="repo@ddu.ac.in")
    def test_pagination_filters_mailto_dedup_and_author_extraction(self):
        captured_calls = []

        def fake_get(url, params=None):
            captured_calls.append((url, dict(params or {})))
            cursor = (params or {}).get("cursor")
            resp = MagicMock(status_code=200)
            if cursor == "*":
                resp.json.return_value = {
                    "results": [
                        _oa_work(oa_id="https://openalex.org/W1", doi="10.1000/dup"),
                        _oa_work(
                            oa_id="https://openalex.org/W2",
                            title="Second Paper",
                            doi=None,
                            year=2023,
                        ),
                    ],
                    "meta": {"next_cursor": "cursor-page-2"},
                }
            else:
                resp.json.return_value = {
                    "results": [
                        # Duplicate DOI across pages should be eliminated in memory
                        _oa_work(oa_id="https://openalex.org/W1B", doi="https://doi.org/10.1000/DUP"),
                        _oa_work(
                            oa_id="https://openalex.org/W3",
                            title="Third Paper",
                            doi="10.1000/third",
                            year=2025,
                        ),
                    ],
                    "meta": {"next_cursor": None},
                }
            return resp

        _, cm = _mock_httpx_client(fake_get)
        with patch("publications.providers.httpx.Client", return_value=cm):
            result = OpenAlexClient().fetch_author_works(
                openalex_id="a5023888391",
                orcid="0000-0002-1825-0097",
                max_pages=4,
            )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(len(result["candidates"]), 3)
        self.assertEqual(captured_calls[0][1]["filter"], "author.id:A5023888391")
        self.assertEqual(captured_calls[0][1]["mailto"], "repo@ddu.ac.in")
        self.assertTrue(any(c[1]["filter"] == "author.orcid:0000-0002-1825-0097" for c in captured_calls))

        first = result["candidates"][0]
        self.assertEqual(first["abstract"], "Hello world")
        self.assertEqual(first["metadata_source"], MetadataSource.OPENALEX)
        self.assertEqual(first["authors"][0]["name"], "Alice Sharma")
        self.assertEqual(first["authors"][0]["author_openalex_id"], "A5023888391")
        self.assertEqual(first["authors"][0]["author_orcid"], "0000-0002-1825-0097")
        self.assertEqual(first["authors"][0]["author_position"], 1)

    def test_max_pages_limit_and_partial_failure_retains_earlier_works(self):
        call_count = 0

        def fake_get(url, params=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                resp = MagicMock(status_code=200)
                resp.json.return_value = {
                    "results": [_oa_work(oa_id="https://openalex.org/W1", doi="10.1000/p1")],
                    "meta": {"next_cursor": "c2"},
                }
                return resp
            raise httpx.TimeoutException("page 2 timeout")

        _, cm = _mock_httpx_client(fake_get)
        with patch("publications.providers.httpx.Client", return_value=cm):
            result = OpenAlexClient().fetch_author_works(openalex_id="A5023888391", max_pages=2)

        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertTrue(result["warnings"])

    def test_provider_error_modes_return_warnings_without_exceptions(self):
        # Empty results
        empty_resp = MagicMock(status_code=200)
        empty_resp.json.return_value = {"results": [], "meta": {"next_cursor": None}}
        _, cm_empty = _mock_httpx_client(empty_resp)
        with patch("publications.providers.httpx.Client", return_value=cm_empty):
            res_empty = OpenAlexClient().fetch_author_works(openalex_id="A5023888391")
        self.assertEqual(res_empty["status"], "EMPTY")
        self.assertEqual(res_empty["warnings"], [])

        scenarios = [
            MagicMock(status_code=429),
            MagicMock(status_code=503),
            lambda u, params=None: (_ for _ in ()).throw(httpx.TimeoutException("timeout")),
            lambda u, params=None: (_ for _ in ()).throw(httpx.ConnectError("net")),
            MagicMock(status_code=200, json=MagicMock(side_effect=ValueError("bad json"))),
            MagicMock(status_code=200, json=MagicMock(return_value={"results": "bad"})),
        ]
        for effect in scenarios:
            _, cm = _mock_httpx_client(effect)
            with patch("publications.providers.httpx.Client", return_value=cm):
                res = OpenAlexClient().fetch_author_works(openalex_id="A5023888391")
            self.assertEqual(res["status"], "FAILED")
            self.assertEqual(res["candidates"], [])
            self.assertTrue(res["warnings"])


class CrossProviderNormalizationContractTests(TestCase):
    EXPECTED_KEYS = {
        "title",
        "doi",
        "abstract",
        "publication_year",
        "publication_date",
        "venue_name",
        "venue_type",
        "publisher",
        "keywords",
        "paper_url",
        "source_url",
        "metadata_source",
        "authors",
    }

    def test_all_four_sources_produce_common_candidate_contract(self):
        oa = OpenAlexClient()._normalize_item(_oa_work())
        cr = CrossrefClient()._normalize_item(
            {
                "title": ["Crossref Paper"],
                "DOI": "10.1000/cr.1",
                "type": "journal-article",
                "issued": {"date-parts": [[2024, 1, 15]]},
                "author": [{"given": "Alice", "family": "Sharma", "ORCID": "https://orcid.org/0000-0002-1825-0097"}],
            }
        )
        bib = parse_bibtex_entries(
            "@article{k1, title={Bib Paper}, author={Alice Sharma}, year={2024}, journal={Conf}}"
        )[0]["record"]
        json_rec = parse_structured_records(
            [{"title": "JSON Paper", "publication_year": 2024, "authors": ["Alice Sharma"]}]
        )[0]["record"]

        for cand in (oa, cr, bib, json_rec):
            self.assertTrue(self.EXPECTED_KEYS.issubset(cand.keys()))
            self.assertTrue(cand["authors"])
            author = cand["authors"][0]
            for key in ("name", "author_name", "author_openalex_id", "author_orcid", "author_position"):
                self.assertIn(key, author)


class AuthorMatchingPhase5Tests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.u1 = User.objects.create_user(email="brijesh.login@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.p1 = FacultyProfile.objects.create(
            user=self.u1,
            department=self.dept_ce,
            full_name="Dr. Brijesh S. Bhatt",
            designation="Professor",
            orcid="0000-0002-1825-0097",
            openalex_id="A5023888391",
        )
        self.u2 = User.objects.create_user(email="it.unique@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.p2 = FacultyProfile.objects.create(
            user=self.u2,
            department=self.dept_it,
            full_name="Dr. Neha Patel",
            designation="Associate Professor",
        )
        self.u_dup1 = User.objects.create_user(email="dup1@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.p_dup1 = FacultyProfile.objects.create(
            user=self.u_dup1, department=self.dept_ce, full_name="Amit Shah", designation="Assistant Professor"
        )
        self.u_dup2 = User.objects.create_user(email="dup2@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.p_dup2 = FacultyProfile.objects.create(
            user=self.u_dup2, department=self.dept_it, full_name="Amit Shah", designation="Assistant Professor"
        )
        self.u_inactive = User.objects.create_user(email="inactive@ddu.ac.in", password="Password123!", role=UserRole.FACULTY, is_active=False)
        self.p_inactive = FacultyProfile.objects.create(
            user=self.u_inactive, department=self.dept_ce, full_name="Retired Prof", designation="Professor", is_active=False
        )

    def test_person_name_normalization_cases(self):
        self.assertEqual(normalize_person_name("Dr. Brijesh S. Bhatt"), "brijesh s bhatt")
        self.assertEqual(normalize_person_name("Prof. Bhatt, Brijesh S."), "brijesh s bhatt")
        self.assertEqual(normalize_person_name("  B. S.   Bhatt "), "b s bhatt")
        self.assertEqual(normalize_person_name("Brijesh Bhatt"), "brijesh bhatt")

    def test_five_level_evidence_hierarchy_and_safety(self):
        matches = match_authors_to_faculty(
            [
                # Level 1: Exact ORCID (cross-dept, even if name differs slightly)
                {"name": "B. Bhatt", "author_orcid": "0000-0002-1825-0097", "author_position": 1},
                # Level 2: Exact OpenAlex ID
                {"name": "Brijesh Bhatt", "author_openalex_id": "A5023888391", "author_position": 2},
                # Level 3: Unique exact normalized name in another department (IT)
                {"name": "Patel, Neha", "author_position": 3},
                # Level 3 duplicate exact name -> AMBIGUOUS_MATCH
                {"name": "Amit Shah", "author_position": 4},
                # Level 4 compatible initial/missing middle name -> AMBIGUOUS_MATCH
                {"name": "B. S. Bhatt", "author_position": 5},
                # Level 5 external / inactive / login email never matched
                {"name": "brijesh.login@ddu.ac.in", "author_position": 6},
                {"name": "Retired Prof", "author_position": 7},
                {"name": "External Researcher", "author_position": 8},
            ],
            verified_orcids={"0000-0002-1825-0097"},
            verified_openalex_ids={"A5023888391"},
        )
        self.assertEqual(matches[0]["outcome"], "CONFIDENT_MATCH")
        self.assertEqual(matches[0]["evidence_type"], "ORCID")
        self.assertEqual(matches[0]["matched_faculty_profile_id"], str(self.p1.id))

        self.assertEqual(matches[1]["outcome"], "CONFIDENT_MATCH")
        self.assertEqual(matches[1]["evidence_type"], "OPENALEX_ID")

        self.assertEqual(matches[2]["outcome"], "CONFIDENT_MATCH")
        self.assertEqual(matches[2]["evidence_type"], "EXACT_NAME")
        self.assertEqual(matches[2]["matched_faculty_profile_id"], str(self.p2.id))

        self.assertEqual(matches[3]["outcome"], "AMBIGUOUS_MATCH")
        self.assertIsNone(matches[3]["matched_faculty_profile_id"])
        self.assertEqual(len(matches[3]["candidates"]), 2)

        self.assertEqual(matches[4]["outcome"], "AMBIGUOUS_MATCH")
        self.assertIsNone(matches[4]["matched_faculty_profile_id"])

        for idx in (5, 6, 7):
            self.assertEqual(matches[idx]["outcome"], "NO_MATCH")
            self.assertIsNone(matches[idx]["matched_faculty_profile_id"])

        # Conflicting ORCID and OpenAlex ID -> AMBIGUOUS_MATCH
        self.p2.openalex_id = "A9999999"
        self.p2.save()
        conflict = match_authors_to_faculty(
            [{"name": "Conflict", "author_orcid": "0000-0002-1825-0097", "author_openalex_id": "A9999999"}]
        )[0]
        self.assertEqual(conflict["outcome"], "AMBIGUOUS_MATCH")
        self.assertEqual(conflict["evidence_type"], "CONFLICTING_IDENTIFIERS")


class DeduplicationAndMergePhase6Tests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.super_admin = User.objects.create_user(
            email="super.merge@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin = User.objects.create_user(
            email="dept.merge@ddu.ac.in", password="Password123!", role=UserRole.DEPT_ADMIN, department=self.dept_ce
        )
        self.u1 = User.objects.create_user(email="f1@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f1 = FacultyProfile.objects.create(
            user=self.u1, department=self.dept_ce, full_name="Dr. Alice Sharma", designation="Professor"
        )
        self.u2 = User.objects.create_user(email="f2@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.f2 = FacultyProfile.objects.create(
            user=self.u2, department=self.dept_ce, full_name="Dr. Bob Mehta", designation="Assistant Professor"
        )
        self.client = APIClient()

    def test_four_tier_classifier_rules_and_read_only(self):
        pub_doi = Publication.objects.create(
            title="Graph Neural Networks for Citations",
            doi="10.1000/gnn.1",
            publication_year=2024,
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=pub_doi, faculty=self.f1, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.APPROVED
        )
        PublicationAuthor.objects.create(
            publication=pub_doi, faculty=None, author_name="John External", author_position=2, approval_status=None
        )

        # Tier 1: Exact DOI
        r1 = classify_publication_candidate({"title": "Different", "doi": "https://doi.org/10.1000/GNN.1", "publication_year": 2024})
        self.assertEqual(r1["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(r1["safe_to_reuse"])

        # Tier 2: Strong bibliographic match (no DOI, exact title+year, exact normalized full-name authors)
        r2 = classify_publication_candidate(
            {
                "title": "Graph Neural Networks for Citations!",
                "doi": None,
                "publication_year": 2024,
                "authors": [{"name": "Alice Sharma"}, {"name": "John External"}],
            }
        )
        self.assertEqual(r2["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertTrue(r2["safe_to_reuse"])

        # Initial-only variants must NOT establish safe automatic reuse
        r2_initials = classify_publication_candidate(
            {
                "title": "Graph Neural Networks for Citations!",
                "doi": None,
                "publication_year": 2024,
                "authors": [{"name": "A. Sharma"}, {"name": "J. External"}],
            }
        )
        self.assertEqual(r2_initials["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(r2_initials["safe_to_reuse"])
        self.assertTrue(r2_initials["requires_review"])

        # Insufficient author overlap -> FUZZY_DUPLICATE_CANDIDATE
        r_low = classify_publication_candidate(
            {
                "title": "Graph Neural Networks for Citations",
                "doi": None,
                "publication_year": 2024,
                "authors": [{"name": "Unrelated One"}, {"name": "Unrelated Two"}, {"name": "Unrelated Three"}],
            }
        )
        self.assertEqual(r_low["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(r_low["safe_to_reuse"])

        # Conflicting DOI with same title -> FUZZY_DUPLICATE_CANDIDATE (hard conflict)
        r_conflict = classify_publication_candidate(
            {"title": "Graph Neural Networks for Citations", "doi": "10.1000/other", "publication_year": 2024, "authors": [{"name": "Alice Sharma"}]}
        )
        self.assertEqual(r_conflict["classification"], "FUZZY_DUPLICATE_CANDIDATE")

        # Fuzzy title within +/-1 year -> FUZZY_DUPLICATE_CANDIDATE
        r_fuzzy = classify_publication_candidate(
            {"title": "Graph Neural Networks for Citation Analysis", "doi": None, "publication_year": 2025, "authors": [{"name": "Alice Sharma"}]}
        )
        self.assertEqual(r_fuzzy["classification"], "FUZZY_DUPLICATE_CANDIDATE")

        # Exact title with different year -> FUZZY_DUPLICATE_CANDIDATE
        r_diff_year = classify_publication_candidate(
            {"title": "Graph Neural Networks for Citations", "doi": None, "publication_year": 2020, "authors": [{"name": "Alice Sharma"}]}
        )
        self.assertEqual(r_diff_year["classification"], "FUZZY_DUPLICATE_CANDIDATE")

        # Completely new -> NEW
        r_new = classify_publication_candidate(
            {"title": "Quantum Compilers in Practice", "doi": "10.1000/qc", "publication_year": 2024, "authors": [{"name": "Someone Else"}]}
        )
        self.assertEqual(r_new["classification"], "NEW")

        # Multiple strong matches -> FUZZY_DUPLICATE_CANDIDATE (requires_review=True)
        pub_dup = Publication.objects.create(
            title="Duplicate Strong Title", publication_year=2022, metadata_source=MetadataSource.MANUAL
        )
        PublicationAuthor.objects.create(publication=pub_dup, faculty=self.f1, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.APPROVED)
        pub_dup2 = Publication.objects.create(
            title="Duplicate Strong Title", publication_year=2022, metadata_source=MetadataSource.GOOGLE_SCHOLAR
        )
        PublicationAuthor.objects.create(publication=pub_dup2, faculty=self.f1, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.PENDING)
        r_multi = classify_publication_candidate(
            {"title": "Duplicate Strong Title", "doi": None, "publication_year": 2022, "authors": [{"name": "Alice Sharma"}]}
        )
        self.assertEqual(r_multi["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertTrue(r_multi["requires_review"])
        self.assertEqual(Publication.objects.count(), 3)

    def test_merge_permissions_validation_state_preservation_and_rollback(self):
        target = Publication.objects.create(
            title="Target Canonical Title",
            doi=None,
            abstract=None,
            publication_year=2024,
            venue_name="Target Venue",
            metadata_source=MetadataSource.MANUAL,
        )
        source = Publication.objects.create(
            title="Source Duplicate Title",
            doi="10.1000/merged.1",
            abstract="Filled abstract from source",
            publication_year=2024,
            venue_name="Source Venue Should Not Overwrite",
            metadata_source=MetadataSource.OPENALEX,
        )
        # f1 is APPROVED + is_removed=True on target, PENDING + is_removed=False on source -> target wins
        PublicationAuthor.objects.create(
            publication=target, faculty=self.f1, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.APPROVED, is_removed=True
        )
        PublicationAuthor.objects.create(
            publication=target, faculty=None, author_name="External Coauthor", author_position=2, approval_status=None
        )
        PublicationAuthor.objects.create(
            publication=source, faculty=self.f1, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.PENDING, is_removed=False
        )
        # f2 only on source with REJECTED -> transferred with REJECTED preserved (position collides with 2 -> shifts to 3)
        PublicationAuthor.objects.create(
            publication=source, faculty=self.f2, author_name="Bob Mehta", author_position=2, approval_status=ApprovalStatus.REJECTED, is_removed=True
        )
        # Duplicate external author on source + new external author on source
        PublicationAuthor.objects.create(
            publication=source, faculty=None, author_name="External Coauthor", author_position=3, approval_status=None
        )
        PublicationAuthor.objects.create(
            publication=source, faculty=None, author_name="New External", author_position=4, approval_status=None
        )

        # Unauthorized roles rejected
        for user in (self.u1, self.dept_admin):
            self.client.force_authenticate(user=user)
            self.assertEqual(
                self.client.post(
                    "/api/v1/publications/merge/",
                    {"source_publication_id": str(source.id), "target_publication_id": str(target.id)},
                    format="json",
                ).status_code,
                403,
            )

        self.client.force_authenticate(user=self.super_admin)
        # Same source and target -> 400
        self.assertEqual(
            self.client.post(
                "/api/v1/publications/merge/",
                {"source_publication_id": str(target.id), "target_publication_id": str(target.id)},
                format="json",
            ).status_code,
            400,
        )
        # Missing publication -> 404
        self.assertEqual(
            self.client.post(
                "/api/v1/publications/merge/",
                {"source_publication_id": str(uuid.uuid4()), "target_publication_id": str(target.id)},
                format="json",
            ).status_code,
            404,
        )

        # Rollback on failure mid-transaction
        with patch.object(Publication, "delete", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                merge_publications(source_publication_id=source.id, target_publication_id=target.id, user=self.super_admin)
        self.assertTrue(Publication.objects.filter(id=source.id).exists())
        target.refresh_from_db()
        self.assertIsNone(target.abstract)

        # Successful merge
        res = self.client.post(
            "/api/v1/publications/merge/",
            {"source_publication_id": str(source.id), "target_publication_id": str(target.id)},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertFalse(Publication.objects.filter(id=source.id).exists())
        target.refresh_from_db()
        self.assertEqual(target.venue_name, "Target Venue")
        self.assertEqual(target.abstract, "Filled abstract from source")
        self.assertEqual(target.normalized_doi, "10.1000/merged.1")
        self.assertEqual(target.last_updated_by_id, self.super_admin.id)

        f1_link = PublicationAuthor.objects.get(publication=target, faculty=self.f1)
        self.assertEqual(f1_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(f1_link.is_removed)

        f2_link = PublicationAuthor.objects.get(publication=target, faculty=self.f2)
        self.assertEqual(f2_link.approval_status, ApprovalStatus.REJECTED)
        self.assertTrue(f2_link.is_removed)

        ext_names = list(
            PublicationAuthor.objects.filter(publication=target, faculty__isnull=True)
            .order_by("author_position")
            .values_list("author_name", flat=True)
        )
        self.assertEqual(ext_names, ["External Coauthor", "New External"])

        # Conflicting DOI returns HTTP 400
        pub_conflict = Publication.objects.create(
            title="Conflict DOI", doi="10.1000/conflict.2", publication_year=2024, metadata_source=MetadataSource.MANUAL
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/publications/merge/",
                {"source_publication_id": str(pub_conflict.id), "target_publication_id": str(target.id)},
                format="json",
            ).status_code,
            400,
        )


class FacultyWorksDiscoveryPreviewEndpointTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(email="disc.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.profile = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept_ce,
            full_name="Dr. Alice Sharma",
            designation="Professor",
            openalex_id="A5023888391",
        )
        self.admin = User.objects.create_user(email="disc.admin@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN)
        self.user_no_profile = User.objects.create_user(email="noprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY)
        self.client = APIClient()

    def test_permissions_missing_profile_and_unconfigured_identifiers(self):
        self.assertEqual(self.client.post("/api/v1/discovery/faculty-works/", {}, format="json").status_code, 401)
        self.client.force_authenticate(user=self.admin)
        self.assertEqual(self.client.post("/api/v1/discovery/faculty-works/", {}, format="json").status_code, 403)
        self.client.force_authenticate(user=self.user_no_profile)
        self.assertEqual(self.client.post("/api/v1/discovery/faculty-works/", {}, format="json").status_code, 404)

        self.profile.openalex_id = None
        self.profile.save()
        self.client.force_authenticate(user=self.user)
        res = self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["status"], "IDENTIFIER_REQUIRED")

    def test_verified_discovery_preview_with_crossref_enrichment_is_read_only(self):
        existing_pub = Publication.objects.create(
            title="Existing Canonical Paper",
            doi="10.1000/existing.1",
            publication_year=2024,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=existing_pub, faculty=self.profile, author_name="Alice Sharma", author_position=1, approval_status=ApprovalStatus.APPROVED
        )

        def fake_verify(*, faculty_profile, provider, identifier):
            return {
                "provider": provider,
                "normalized_identifier": identifier,
                "status": "VERIFIED_MATCH",
                "warning": None,
                "comparison": {},
            }

        def fake_get(url, params=None):
            resp = MagicMock(status_code=200)
            if "api.openalex.org" in url:
                resp.json.return_value = {
                    "results": [
                        _oa_work(oa_id="https://openalex.org/W1", title="Existing Canonical Paper", doi="10.1000/existing.1"),
                        _oa_work(
                            oa_id="https://openalex.org/W2",
                            title="New Enriched Paper",
                            doi="10.1000/new.2",
                            abstract_idx={},  # missing abstract -> triggers Crossref enrichment
                        ),
                    ],
                    "meta": {"next_cursor": None},
                }
            else:
                resp.json.return_value = {
                    "message": {
                        "title": ["New Enriched Paper"],
                        "DOI": "10.1000/new.2",
                        "abstract": "<jats:p>Crossref abstract</jats:p>",
                        "issued": {"date-parts": [[2024]]},
                    }
                }
            return resp

        _, cm = _mock_httpx_client(fake_get)
        before_pubs = Publication.objects.count()
        before_authors = PublicationAuthor.objects.count()

        self.client.force_authenticate(user=self.user)
        with patch("publications.discovery.verify_researcher_identifier", side_effect=fake_verify):
            with patch("publications.providers.httpx.Client", return_value=cm):
                res = self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["status"], "SUCCESS")
        self.assertEqual(res.data["summary"]["total"], 2)
        self.assertEqual(res.data["summary"]["EXACT_DOI_MATCH"], 1)
        self.assertEqual(res.data["summary"]["NEW"], 1)
        self.assertEqual(res.data["candidates"][1]["candidate"]["abstract"], "Crossref abstract")
        self.assertEqual(res.data["candidates"][1]["author_matches"][0]["outcome"], "CONFIDENT_MATCH")

        # Strictly read-only
        self.assertEqual(Publication.objects.count(), before_pubs)
        self.assertEqual(PublicationAuthor.objects.count(), before_authors)


class Batch2RemediationRegressionTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.super_admin = User.objects.create_user(
            email="super.rem@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.u1 = User.objects.create_user(
            email="rem.f1@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.f1 = FacultyProfile.objects.create(
            user=self.u1,
            department=self.dept_ce,
            full_name="Dr. Brijesh S. Bhatt",
            designation="Professor",
            orcid="0000-0002-1825-0097",
            openalex_id="A5023888391",
        )
        self.u2 = User.objects.create_user(
            email="rem.f2@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.f2 = FacultyProfile.objects.create(
            user=self.u2,
            department=self.dept_ce,
            full_name="Dr. Bob Mehta",
            designation="Associate Professor",
        )
        self.client = APIClient()

    def test_no_duplicate_view_definitions_and_url_resolution(self):
        import ast
        from pathlib import Path
        from django.urls import resolve
        from publications.views import FacultyWorksDiscoveryPreviewView, PublicationMergeView

        views_path = Path(__file__).resolve().parent / "views.py"
        tree = ast.parse(views_path.read_text(encoding="utf-8"))
        class_names = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
        self.assertEqual(len(class_names), len(set(class_names)))
        self.assertIs(resolve("/api/v1/discovery/faculty-works/").func.view_class, FacultyWorksDiscoveryPreviewView)
        self.assertIs(resolve("/api/v1/publications/merge/").func.view_class, PublicationMergeView)

    def test_unverified_stored_identifiers_cannot_independently_confirm(self):
        matches = match_authors_to_faculty(
            [
                {"name": "B. Bhatt", "author_orcid": "0000-0002-1825-0097", "author_position": 1},
                {"name": "B. S. Bhatt", "author_openalex_id": "A5023888391", "author_position": 2},
                # Exact full name still confirms independently
                {"name": "Brijesh S. Bhatt", "author_orcid": "0000-0002-1825-0097", "author_position": 3},
            ]
        )
        self.assertEqual(matches[0]["outcome"], "AMBIGUOUS_MATCH")
        self.assertEqual(matches[0]["evidence_type"], "UNVERIFIED_ORCID")
        self.assertIsNone(matches[0]["matched_faculty_profile_id"])

        self.assertEqual(matches[1]["outcome"], "AMBIGUOUS_MATCH")
        self.assertEqual(matches[1]["evidence_type"], "UNVERIFIED_OPENALEX_ID")
        self.assertIsNone(matches[1]["matched_faculty_profile_id"])

        self.assertEqual(matches[2]["outcome"], "CONFIDENT_MATCH")
        self.assertEqual(matches[2]["evidence_type"], "EXACT_NAME")

    def test_multiset_surname_overlap_prevents_repeated_surname_inflation(self):
        pub = Publication.objects.create(
            title="Repeated Surname Test Paper",
            publication_year=2024,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.f1, author_name="Alice Smith", author_position=1, approval_status=ApprovalStatus.APPROVED
        )

        # 3 candidate authors (two Smiths + Carol Jones) vs 1 existing author -> 1/3 = 33.3% < 50%
        res_inflated = classify_publication_candidate(
            {
                "title": "Repeated Surname Test Paper",
                "doi": None,
                "publication_year": 2024,
                "authors": [{"name": "Alice Smith"}, {"name": "Bob Smith"}, {"name": "Carol Jones"}],
            }
        )
        self.assertEqual(res_inflated["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_inflated["safe_to_reuse"])

        # Missing / empty authors -> not strong match
        res_empty = classify_publication_candidate(
            {
                "title": "Repeated Surname Test Paper",
                "doi": None,
                "publication_year": 2024,
                "authors": [],
            }
        )
        self.assertEqual(res_empty["classification"], "FUZZY_DUPLICATE_CANDIDATE")

    def test_openalex_total_request_budget_hard_capped_at_four(self):
        request_count = 0

        def fake_get(url, params=None):
            nonlocal request_count
            request_count += 1
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "results": [_oa_work(oa_id=f"https://openalex.org/W{request_count}", doi=f"10.1000/b.{request_count}")],
                "meta": {"next_cursor": f"cursor-{request_count}"},
            }
            return resp

        _, cm = _mock_httpx_client(fake_get)
        with patch("publications.providers.httpx.Client", return_value=cm):
            res = OpenAlexClient().fetch_author_works(
                openalex_id="A5023888391",
                orcid="0000-0002-1825-0097",
                max_pages=100,
            )
        self.assertEqual(request_count, 4)
        self.assertEqual(len(res["candidates"]), 4)

    def test_discovery_verification_warnings_and_not_found_distinction(self):
        self.client.force_authenticate(user=self.u1)

        def fake_get_provider_errors(url, params=None):
            if "api.openalex.org/authors/" in url:
                raise httpx.TimeoutException("oa timeout")
            if "pub.orcid.org" in url:
                return MagicMock(status_code=500)
            return MagicMock(status_code=404)

        _, cm_err = _mock_httpx_client(fake_get_provider_errors)
        with patch("faculty.identifiers.httpx.Client", return_value=cm_err):
            res_both_fail = self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")
        self.assertEqual(res_both_fail.status_code, 200)
        self.assertEqual(res_both_fail.data["status"], "UNVERIFIED_IDENTIFIERS")
        self.assertEqual(len(res_both_fail.data["warnings"]), 2)
        self.assertTrue(any("timed out" in w["message"].lower() for w in res_both_fail.data["warnings"]))
        self.assertTrue(any("500" in w["message"] for w in res_both_fail.data["warnings"]))

        # One fails (ORCID 500), one verifies (OpenAlex), discovery proceeds with warning retained
        def fake_get_partial(url, params=None):
            if "api.openalex.org/authors/" in url:
                r = MagicMock(status_code=200)
                r.json.return_value = {
                    "id": "https://openalex.org/A5023888391",
                    "display_name": "Brijesh S. Bhatt",
                    "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                }
                return r
            if "pub.orcid.org" in url:
                return MagicMock(status_code=500)
            r_works = MagicMock(status_code=200)
            r_works.json.return_value = {"results": [], "meta": {"next_cursor": None}}
            return r_works

        _, cm_partial = _mock_httpx_client(fake_get_partial)
        with patch("faculty.identifiers.httpx.Client", return_value=cm_partial):
            with patch("publications.providers.httpx.Client", return_value=cm_partial):
                res_partial = self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")
        self.assertEqual(res_partial.status_code, 200)
        self.assertEqual(res_partial.data["verified_identifiers"]["openalex_id"], "A5023888391")
        self.assertIsNone(res_partial.data["verified_identifiers"]["orcid"])
        self.assertTrue(any("500" in w["message"] for w in res_partial.data["warnings"]))

        # Genuine 404 NOT_FOUND without provider error
        _, cm_404 = _mock_httpx_client(MagicMock(status_code=404))
        with patch("faculty.identifiers.httpx.Client", return_value=cm_404):
            res_404 = self.client.post("/api/v1/discovery/faculty-works/", {}, format="json")
        self.assertEqual(res_404.status_code, 200)
        self.assertTrue(any("NOT_FOUND" in w["message"] for w in res_404.data["warnings"]))

    def test_merge_replaces_matching_external_slot_and_rejects_ambiguous_slots(self):
        target = Publication.objects.create(
            title="External Slot Target", publication_year=2024, metadata_source=MetadataSource.MANUAL
        )
        PublicationAuthor.objects.create(
            publication=target, faculty=self.f1, author_name="Brijesh S. Bhatt", author_position=1, approval_status=ApprovalStatus.APPROVED
        )
        # Unlinked external slot on target for Bob Mehta at position 2, plus Carol Smith at position 3
        PublicationAuthor.objects.create(
            publication=target, faculty=None, author_name="Dr. Bob Mehta", author_position=2, approval_status=None
        )
        PublicationAuthor.objects.create(
            publication=target, faculty=None, author_name="Carol Smith", author_position=3, approval_status=None
        )

        source = Publication.objects.create(
            title="External Slot Source", publication_year=2024, metadata_source=MetadataSource.OPENALEX
        )
        PublicationAuthor.objects.create(
            publication=source, faculty=self.f2, author_name="Bob Mehta", author_position=1, approval_status=ApprovalStatus.REJECTED, is_removed=True
        )

        res = merge_publications(
            source_publication_id=source.id,
            target_publication_id=target.id,
            user=self.super_admin,
        )
        self.assertEqual(res["transferred_faculty_count"], 1)
        bob_link = PublicationAuthor.objects.get(publication=target, faculty=self.f2)
        self.assertEqual(bob_link.author_position, 2)
        self.assertEqual(bob_link.approval_status, ApprovalStatus.REJECTED)
        self.assertTrue(bob_link.is_removed)
        # No duplicate external slot for Bob Mehta remains; Carol Smith remains intact
        ext_names = list(
            PublicationAuthor.objects.filter(publication=target, faculty__isnull=True).values_list("author_name", flat=True)
        )
        self.assertEqual(ext_names, ["Carol Smith"])

        # Ambiguous multiple external slots with same normalized name -> aborts and rolls back
        target_ambig = Publication.objects.create(
            title="Ambig Target", publication_year=2024, metadata_source=MetadataSource.MANUAL
        )
        PublicationAuthor.objects.create(publication=target_ambig, faculty=None, author_name="Bob Mehta", author_position=1)
        PublicationAuthor.objects.create(publication=target_ambig, faculty=None, author_name="Dr. Bob Mehta", author_position=2)
        source_ambig = Publication.objects.create(
            title="Ambig Source", publication_year=2024, metadata_source=MetadataSource.OPENALEX
        )
        PublicationAuthor.objects.create(
            publication=source_ambig, faculty=self.f2, author_name="Bob Mehta", author_position=1, approval_status=ApprovalStatus.PENDING
        )
        self.client.force_authenticate(user=self.super_admin)
        err_res = self.client.post(
            "/api/v1/publications/merge/",
            {"source_publication_id": str(source_ambig.id), "target_publication_id": str(target_ambig.id)},
            format="json",
        )
        self.assertEqual(err_res.status_code, 400)
        self.assertTrue(Publication.objects.filter(id=source_ambig.id).exists())
        self.assertEqual(PublicationAuthor.objects.filter(publication=target_ambig).count(), 2)

    def test_strong_match_rejects_surname_coincidence_and_enforces_venue_compatibility(self):
        pub_venue = Publication.objects.create(
            title="Federated Learning Systems",
            publication_year=2024,
            venue_name="IEEE Access",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=pub_venue, faculty=self.f1, author_name="Alice Smith", author_position=1, approval_status=ApprovalStatus.APPROVED
        )
        PublicationAuthor.objects.create(
            publication=pub_venue, faculty=None, author_name="Bob Jones", author_position=2, approval_status=None
        )

        # 1. Same surnames, different full names -> must NOT be STRONG_BIBLIOGRAPHIC_MATCH
        res_diff_first = classify_publication_candidate(
            {
                "title": "Federated Learning Systems",
                "doi": None,
                "publication_year": 2024,
                "venue_name": "IEEE Access",
                "authors": [{"name": "Carol Smith"}, {"name": "David Jones"}],
            }
        )
        self.assertEqual(res_diff_first["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_diff_first["safe_to_reuse"])

        # 2. Repeated surnames, different authors -> must NOT be STRONG_BIBLIOGRAPHIC_MATCH
        pub_rep = Publication.objects.create(
            title="Repeated Surnames Study",
            publication_year=2023,
            venue_name="ICML",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(publication=pub_rep, faculty=None, author_name="Alice Smith", author_position=1)
        PublicationAuthor.objects.create(publication=pub_rep, faculty=None, author_name="Bob Smith", author_position=2)
        res_rep = classify_publication_candidate(
            {
                "title": "Repeated Surnames Study",
                "doi": None,
                "publication_year": 2023,
                "venue_name": "ICML",
                "authors": [{"name": "Carol Smith"}, {"name": "David Smith"}],
            }
        )
        self.assertEqual(res_rep["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_rep["safe_to_reuse"])

        # 3. Matching full authors + compatible venue -> STRONG_BIBLIOGRAPHIC_MATCH
        res_match = classify_publication_candidate(
            {
                "title": "Federated Learning Systems",
                "doi": None,
                "publication_year": 2024,
                "venue_name": "IEEE Access",
                "authors": [{"name": "Bob Jones"}, {"name": "Alice Smith"}],  # order-independent
            }
        )
        self.assertEqual(res_match["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertTrue(res_match["safe_to_reuse"])

        # 4. Conflicting venues -> must NOT qualify for automatic strong reuse
        res_venue_conflict = classify_publication_candidate(
            {
                "title": "Federated Learning Systems",
                "doi": None,
                "publication_year": 2024,
                "venue_name": "ACM Computing Surveys",
                "authors": [{"name": "Alice Smith"}, {"name": "Bob Jones"}],
            }
        )
        self.assertEqual(res_venue_conflict["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_venue_conflict["safe_to_reuse"])

        # 5. Missing venue: partial (50%) author match is insufficient -> requires 100%
        res_missing_venue_partial = classify_publication_candidate(
            {
                "title": "Federated Learning Systems",
                "doi": None,
                "publication_year": 2024,
                "venue_name": None,
                "authors": [{"name": "Alice Smith"}, {"name": "Other Author"}],
            }
        )
        self.assertEqual(res_missing_venue_partial["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_missing_venue_partial["safe_to_reuse"])

        res_missing_venue_full = classify_publication_candidate(
            {
                "title": "Federated Learning Systems",
                "doi": None,
                "publication_year": 2024,
                "venue_name": None,
                "authors": [{"name": "Alice Smith"}, {"name": "Bob Jones"}],
            }
        )
        self.assertEqual(res_missing_venue_full["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")

    def test_merge_target_linked_plus_duplicate_external_slot_and_ambiguous_rollback(self):
        target = Publication.objects.create(
            title="Duplicate External Cleanup Target",
            publication_year=2024,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=target,
            faculty=self.f1,
            author_name="Brijesh S. Bhatt",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        PublicationAuthor.objects.create(
            publication=target,
            faculty=None,
            author_name="Dr. Brijesh S. Bhatt",
            author_position=2,
            approval_status=None,
        )
        PublicationAuthor.objects.create(
            publication=target,
            faculty=None,
            author_name="External Coauthor",
            author_position=3,
            approval_status=None,
        )

        source = Publication.objects.create(
            title="Duplicate External Cleanup Source",
            publication_year=2024,
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=source,
            faculty=self.f1,
            author_name="Brijesh S. Bhatt",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )

        res = merge_publications(
            source_publication_id=source.id,
            target_publication_id=target.id,
            user=self.super_admin,
        )
        self.assertEqual(res["preserved_target_faculty_count"], 1)
        self.assertFalse(Publication.objects.filter(id=source.id).exists())
        f1_link = PublicationAuthor.objects.get(publication=target, faculty=self.f1)
        self.assertEqual(f1_link.approval_status, ApprovalStatus.APPROVED)
        self.assertTrue(f1_link.is_removed)
        ext_names = list(
            PublicationAuthor.objects.filter(publication=target, faculty__isnull=True)
            .order_by("author_position")
            .values_list("author_name", flat=True)
        )
        self.assertEqual(ext_names, ["External Coauthor"])

        # Multiple ambiguous matching external slots on target when f1 is on both -> rollback
        target_amb = Publication.objects.create(
            title="Ambig Case A Target",
            publication_year=2024,
            venue_name="Target Venue",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=target_amb,
            faculty=self.f1,
            author_name="Brijesh S. Bhatt",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        PublicationAuthor.objects.create(
            publication=target_amb,
            faculty=None,
            author_name="Brijesh S. Bhatt",
            author_position=2,
            approval_status=None,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=target_amb,
            faculty=None,
            author_name="Dr. Brijesh S. Bhatt",
            author_position=3,
            approval_status=None,
            is_removed=False,
        )
        source_amb = Publication.objects.create(
            title="Ambig Case A Source",
            publication_year=2024,
            abstract="Source abstract should not copy on rollback",
            venue_name="Source Venue",
            metadata_source=MetadataSource.OPENALEX,
        )
        PublicationAuthor.objects.create(
            publication=source_amb,
            faculty=self.f1,
            author_name="Brijesh S. Bhatt",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )

        before_target_meta = (target_amb.title, target_amb.abstract, target_amb.venue_name, target_amb.last_updated_by_id)
        before_source_meta = (source_amb.title, source_amb.abstract, source_amb.venue_name, source_amb.last_updated_by_id)
        before_target_authors = list(
            PublicationAuthor.objects.filter(publication=target_amb)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )
        before_source_authors = list(
            PublicationAuthor.objects.filter(publication=source_amb)
            .order_by("author_position")
            .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
        )

        self.client.force_authenticate(user=self.super_admin)
        err = self.client.post(
            "/api/v1/publications/merge/",
            {"source_publication_id": str(source_amb.id), "target_publication_id": str(target_amb.id)},
            format="json",
        )
        self.assertEqual(err.status_code, 400)

        target_amb.refresh_from_db()
        source_amb.refresh_from_db()
        self.assertEqual(
            (target_amb.title, target_amb.abstract, target_amb.venue_name, target_amb.last_updated_by_id),
            before_target_meta,
        )
        self.assertEqual(
            (source_amb.title, source_amb.abstract, source_amb.venue_name, source_amb.last_updated_by_id),
            before_source_meta,
        )
        self.assertEqual(
            list(
                PublicationAuthor.objects.filter(publication=target_amb)
                .order_by("author_position")
                .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
            ),
            before_target_authors,
        )
        self.assertEqual(
            list(
                PublicationAuthor.objects.filter(publication=source_amb)
                .order_by("author_position")
                .values_list("id", "faculty_id", "author_name", "author_position", "approval_status", "is_removed")
            ),
            before_source_authors,
        )

    def test_initial_only_and_mixed_author_matches_require_review(self):
        pub_single = Publication.objects.create(
            title="Initial Only Verification Paper",
            publication_year=2024,
            venue_name="IEEE Access",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=pub_single, faculty=None, author_name="John Smith", author_position=1
        )

        # A. Initial-only match ("J Smith" vs "John Smith") -> FUZZY_DUPLICATE_CANDIDATE
        res_init = classify_publication_candidate(
            {
                "title": "Initial Only Verification Paper",
                "doi": None,
                "publication_year": 2024,
                "venue_name": "IEEE Access",
                "authors": [{"name": "J Smith"}],
            }
        )
        self.assertEqual(res_init["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_init["safe_to_reuse"])
        self.assertTrue(res_init["requires_review"])

        # C. Mixed exact + initial-only matches where strong match depends on initial-only -> review required
        pub_mixed = Publication.objects.create(
            title="Mixed Exact And Initial Paper",
            publication_year=2024,
            venue_name=None,  # Missing venue requires 100% exact author match
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(publication=pub_mixed, faculty=None, author_name="Alice Brown", author_position=1)
        PublicationAuthor.objects.create(publication=pub_mixed, faculty=None, author_name="John Smith", author_position=2)

        res_mixed_missing_venue = classify_publication_candidate(
            {
                "title": "Mixed Exact And Initial Paper",
                "doi": None,
                "publication_year": 2024,
                "venue_name": None,
                "authors": [{"name": "Alice Brown"}, {"name": "J Smith"}],
            }
        )
        self.assertEqual(res_mixed_missing_venue["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_mixed_missing_venue["safe_to_reuse"])
        self.assertTrue(res_mixed_missing_venue["requires_review"])

        # Also with 3 authors + venue: 1 exact (1/3 = 33%) + 1 initial-only (would be 2/3 if counted) -> NOT strong
        pub_mixed_3 = Publication.objects.create(
            title="Three Author Mixed Initial Paper",
            publication_year=2024,
            venue_name="ICML",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(publication=pub_mixed_3, faculty=None, author_name="Alice Brown", author_position=1)
        PublicationAuthor.objects.create(publication=pub_mixed_3, faculty=None, author_name="John Smith", author_position=2)
        PublicationAuthor.objects.create(publication=pub_mixed_3, faculty=None, author_name="Carol White", author_position=3)

        res_mixed_3 = classify_publication_candidate(
            {
                "title": "Three Author Mixed Initial Paper",
                "doi": None,
                "publication_year": 2024,
                "venue_name": "ICML",
                "authors": [{"name": "Alice Brown"}, {"name": "J Smith"}, {"name": "Other Person"}],
            }
        )
        self.assertEqual(res_mixed_3["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_mixed_3["safe_to_reuse"])
        self.assertTrue(res_mixed_3["requires_review"])
