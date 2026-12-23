"""Tests for faculty-initiated Crossref/OpenAlex metadata enrichment on Scholar imports."""

from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import MetadataSource, Publication


class ScholarMetadataEnrichmentTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="enrich.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

    @patch("publications.discovery.search_enrichment_candidates")
    def test_doi_based_enrichment_recovers_missing_fields_without_overwriting(self, mock_search):
        mock_search.return_value = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Provider Overwrite Title",
                    "doi": "10.1000/enrich-doi-1",
                    "publication_year": 2024,
                    "venue_name": "IEEE Transactions on Security",
                    "publisher": "IEEE",
                    "paper_url": "https://ieeexplore.ieee.org/document/12345",
                    "source_url": "https://api.crossref.org/works/10.1000%2Fenrich-doi-1",
                    "metadata_source": MetadataSource.CROSSREF,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
        }

        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": "Original Scholar Title",
                        "doi": "https://doi.org/10.1000/enrich-doi-1",
                        "publication_year": None,
                        "venue_name": "Keep Existing Venue",
                        "publisher": "",
                        "paper_url": "",
                        "source_url": "",
                        "authors": ["Alice Patel"],
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        # Zero DB writes during enrichment
        self.assertEqual(Publication.objects.count(), 0)
        item = res.data["items"][0]
        self.assertEqual(item["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(item["search_mode"], "doi")
        self.assertTrue(item["missing_required_year"])
        fillable = item["suggestions"][0]["fillable_fields"]
        # Only missing fields are filled; existing venue_name is NEVER overwritten
        self.assertNotIn("venue_name", fillable)
        self.assertEqual(fillable["publication_year"], 2024)
        self.assertEqual(fillable["publisher"], "IEEE")
        self.assertEqual(fillable["paper_url"], "https://ieeexplore.ieee.org/document/12345")
        self.assertEqual(
            fillable["source_url"], "https://api.crossref.org/works/10.1000%2Fenrich-doi-1"
        )
        self.assertEqual(item["original"]["metadata_source"], MetadataSource.GOOGLE_SCHOLAR)

    @patch("publications.discovery.search_enrichment_candidates")
    def test_title_based_enrichment_without_doi_or_year_and_query_dedup(self, mock_search):
        mock_search.return_value = {
            "search_mode": "query",
            "candidates": [
                {
                    "title": "Keystroke Dynamics for Continuous Authentication",
                    "doi": "10.1000/keystroke-99",
                    "publication_year": 2025,
                    "venue_name": "COMS2",
                    "publisher": "Springer",
                    "paper_url": "https://link.springer.com/chapter/10.1000/keystroke-99",
                    "source_url": "https://openalex.org/W12345",
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
        }

        record = {
            "title": "Keystroke Dynamics for Continuous Authentication",
            "authors": ["Alice Patel"],
        }
        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {"records": [record, record]},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        # Identical query cached within one enrichment operation
        self.assertEqual(mock_search.call_count, 1)
        self.assertEqual(res.data["items"][0]["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(res.data["items"][0]["suggestions"][0]["provider"], MetadataSource.OPENALEX)
        self.assertEqual(
            res.data["items"][0]["suggestions"][0]["fillable_fields"]["doi"],
            "10.1000/keystroke-99",
        )
        self.assertEqual(
            res.data["items"][0]["suggestions"][0]["fillable_fields"]["publication_year"],
            2025,
        )

    @patch("publications.discovery.search_enrichment_candidates")
    def test_ambiguous_candidates_not_auto_selected(self, mock_search):
        mock_search.return_value = {
            "search_mode": "query",
            "candidates": [
                {
                    "title": "Deep Learning Intrusion Detection System",
                    "doi": "10.1000/dl-v1",
                    "publication_year": 2023,
                    "venue_name": "Conf A",
                    "publisher": "IEEE",
                    "paper_url": "https://example.org/v1",
                    "source_url": "https://api.crossref.org/works/v1",
                    "metadata_source": MetadataSource.CROSSREF,
                    "authors": [{"author_name": "Alice Patel"}],
                },
                {
                    "title": "Deep Learning Intrusion Detection System",
                    "doi": "10.1000/dl-v2",
                    "publication_year": 2024,
                    "venue_name": "Journal B",
                    "publisher": "Elsevier",
                    "paper_url": "https://example.org/v2",
                    "source_url": "https://openalex.org/W2",
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                },
            ],
            "warnings": [],
        }
        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {"records": [{"title": "Deep Learning Intrusion Detection System", "authors": ["Alice Patel"]}]},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        item = res.data["items"][0]
        self.assertEqual(item["status"], "AMBIGUOUS")
        self.assertTrue(item["requires_manual_selection"])
        self.assertEqual(len(item["suggestions"]), 2)

    @patch("publications.providers.OpenAlexClient.search")
    @patch("publications.providers.CrossrefClient.search")
    def test_provider_partial_failures_empty_and_both_failed(self, mock_cr, mock_oa):
        rec = [{"title": "Fault Tolerance in Metadata Enrichment", "authors": ["Alice Patel"]}]
        good_cand = {
            "title": "Fault Tolerance in Metadata Enrichment",
            "doi": "10.1000/ft-1",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "publisher": "Springer",
            "paper_url": "https://example.org/ft",
            "source_url": "https://api.crossref.org/works/ft",
            "metadata_source": MetadataSource.CROSSREF,
            "authors": [{"author_name": "Alice Patel"}],
        }

        # 1. Crossref fails, OpenAlex succeeds
        mock_cr.return_value = ([], "Crossref request timed out.")
        mock_oa.return_value = ([{**good_cand, "metadata_source": MetadataSource.OPENALEX}], None)
        r1 = self.client.post("/api/v1/discovery/enrich/", {"records": rec}, format="json")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.data["items"][0]["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(len(r1.data["items"][0]["warnings"]), 1)

        # 2. OpenAlex fails, Crossref succeeds
        mock_cr.return_value = ([good_cand], None)
        mock_oa.return_value = ([], "OpenAlex returned HTTP 500.")
        r2 = self.client.post("/api/v1/discovery/enrich/", {"records": rec}, format="json")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.data["items"][0]["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(len(r2.data["items"][0]["warnings"]), 1)

        # 3. Both return empty
        mock_cr.return_value = ([], None)
        mock_oa.return_value = ([], None)
        r3 = self.client.post("/api/v1/discovery/enrich/", {"records": rec}, format="json")
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.data["items"][0]["status"], "NO_MATCH")

        # 4. Both fail
        mock_cr.return_value = ([], "Crossref request timed out.")
        mock_oa.return_value = ([], "OpenAlex request timed out.")
        r4 = self.client.post("/api/v1/discovery/enrich/", {"records": rec}, format="json")
        self.assertEqual(r4.status_code, 200)
        self.assertEqual(r4.data["items"][0]["status"], "PROVIDER_ERROR")

    def test_missing_year_blocks_import_and_accepted_enrichment_preserves_provenance(self):
        # Missing publication_year must still be blocked on import
        res_missing = self.client.post(
            "/api/v1/discovery/import/",
            {
                "records": [
                    {
                        "title": "No Year Yet Paper",
                        "authors": ["Alice Patel"],
                    }
                ],
                "author_positions": {"0": 1},
            },
            format="json",
        )
        self.assertEqual(res_missing.status_code, 200)
        self.assertEqual(res_missing.data["created_publications"], 0)
        self.assertEqual(Publication.objects.count(), 0)

        # Once year is enriched (metadata_source preserved as GOOGLE_SCHOLAR), preview + import works
        enriched_rec = {
            "title": "No Year Yet Paper",
            "doi": "10.1000/recovered-year",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "publisher": "Springer",
            "paper_url": "https://link.springer.com/article/10.1000/recovered-year",
            "source_url": "https://api.crossref.org/works/10.1000%2Frecovered-year",
            "metadata_source": MetadataSource.GOOGLE_SCHOLAR,
            "authors": ["Alice Patel"],
        }
        prev = self.client.post("/api/v1/discovery/preview/", {"records": [enriched_rec]}, format="json")
        self.assertEqual(prev.status_code, 200)
        self.assertEqual(prev.data["items"][0]["classification"], "NEW")

        imp = self.client.post(
            "/api/v1/discovery/import/",
            {"records": [enriched_rec], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.data["created_publications"], 1)
        pub = Publication.objects.get()
        self.assertEqual(pub.metadata_source, MetadataSource.GOOGLE_SCHOLAR)
        self.assertEqual(pub.publication_year, 2025)
        self.assertEqual(pub.publisher, "Springer")
