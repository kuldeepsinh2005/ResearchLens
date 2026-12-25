"""Tests for faculty-initiated Crossref/OpenAlex metadata enrichment on Scholar imports."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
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
            "provider_results": [
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False}
            ],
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

    @patch("publications.providers.OpenAlexClient.search")
    @patch("publications.providers.CrossrefClient.search")
    def test_partial_provider_failure_returns_partial_error_not_no_match(self, mock_cr, mock_oa):
        rec = [{"title": "Partial Provider Failure Paper", "authors": ["Alice Patel"]}]

        # Crossref fails, OpenAlex returns empty -> PARTIAL_ERROR
        mock_cr.return_value = ([], "Crossref request timed out.")
        mock_oa.return_value = ([], None)
        r1 = self.client.post("/api/v1/discovery/enrich/", {"records": rec}, format="json")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.data["items"][0]["status"], "PARTIAL_ERROR")
        self.assertEqual(r1.data["summary"]["partial_error"], 1)
        self.assertEqual(r1.data["summary"]["no_match"], 0)
        self.assertEqual(r1.data["summary"]["provider_error"], 0)

        # OpenAlex fails, Crossref returns empty -> PARTIAL_ERROR
        mock_cr.return_value = ([], None)
        mock_oa.return_value = ([], "OpenAlex rate limit exceeded (HTTP 429).")
        r2 = self.client.post("/api/v1/discovery/enrich/", {"records": rec}, format="json")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.data["items"][0]["status"], "PARTIAL_ERROR")
        self.assertEqual(r2.data["summary"]["partial_error"], 1)
        self.assertEqual(r2.data["summary"]["no_match"], 0)

    @patch("publications.providers.httpx.Client")
    def test_provider_and_batch_timing_logs_cover_success_empty_timeout_and_429(self, mock_client_cls):
        def _make_response(status_code, json_data=None, headers=None):
            resp = MagicMock()
            resp.status_code = status_code
            resp.headers = headers or {}
            resp.json.return_value = json_data if json_data is not None else {}
            return resp

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # 1. Success (Crossref) + Empty (OpenAlex); allow OpenAlex per-provider fallback
        oa_empty = _make_response(200, {"results": []})
        mock_client.get.side_effect = [
            _make_response(
                200,
                {
                    "message": {
                        "items": [
                            {
                                "title": ["Timing Log Success Paper"],
                                "DOI": "10.1000/timing-1",
                                "issued": {"date-parts": [[2025]]},
                                "publisher": "IEEE",
                                "author": [{"given": "Alice", "family": "Patel"}],
                            }
                        ]
                    }
                },
            ),
            oa_empty,
            oa_empty,
        ]
        with self.assertLogs("publications.providers", level="INFO") as prov_logs, self.assertLogs(
            "publications.discovery", level="INFO"
        ) as disc_logs:
            res = self.client.post(
                "/api/v1/discovery/enrich/",
                {"records": [{"title": "Timing Log Success Paper", "authors": ["Alice Patel"]}]},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["items"][0]["status"], "SUGGESTIONS_FOUND")
        prov_joined = "\n".join(prov_logs.output)
        disc_joined = "\n".join(disc_logs.output)
        self.assertIn("provider=CROSSREF search_mode=query outcome=success duration_ms=", prov_joined)
        self.assertIn("status_code=200 exception_type=none retry_count=0", prov_joined)
        self.assertIn("provider=OPENALEX search_mode=query outcome=empty duration_ms=", prov_joined)
        # Ensure titles/authors are never logged
        self.assertNotIn("Timing Log Success Paper", prov_joined)
        self.assertNotIn("Timing Log Success Paper", disc_joined)
        self.assertNotIn("Alice Patel", disc_joined)
        self.assertIn("enrichment_item index=0 status=SUGGESTIONS_FOUND total_ms=", disc_joined)
        self.assertIn("enrichment_batch duration_ms=", disc_joined)
        self.assertIn("provider_requests=3 provider_success=1 provider_empty=2 provider_failures=0 http_429=0 timeouts=0", disc_joined)

        # 2. Timeout (Crossref) + HTTP 429 with Retry-After (OpenAlex)
        mock_client.get.side_effect = [
            httpx.ReadTimeout("timed out"),
            _make_response(429, headers={"Retry-After": "12"}),
        ]
        with self.assertLogs("publications.providers", level="INFO") as prov_logs, self.assertLogs(
            "publications.discovery", level="INFO"
        ) as disc_logs:
            res2 = self.client.post(
                "/api/v1/discovery/enrich/",
                {"records": [{"title": "Secret Sensitive Title", "authors": ["Alice Patel"]}]},
                format="json",
            )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.data["items"][0]["status"], "PROVIDER_ERROR")
        prov_joined2 = "\n".join(prov_logs.output)
        disc_joined2 = "\n".join(disc_logs.output)
        self.assertIn("provider=CROSSREF search_mode=query outcome=timeout", prov_joined2)
        self.assertIn("exception_type=ReadTimeout retry_count=0", prov_joined2)
        self.assertIn("provider=OPENALEX search_mode=query outcome=rate_limited", prov_joined2)
        self.assertIn("status_code=429 exception_type=none retry_count=0", prov_joined2)
        self.assertIn("retry_after=12", prov_joined2)
        self.assertIn("provider_requests=2 provider_success=0 provider_empty=0 provider_failures=2 http_429=1 timeouts=1", disc_joined2)
        self.assertTrue(any("WARNING:" in line for line in disc_logs.output if "enrichment_batch" in line))
        self.assertNotIn("Secret Sensitive Title", prov_joined2)
        self.assertNotIn("Secret Sensitive Title", disc_joined2)

    @patch("publications.providers.httpx.Client")
    def test_enrichment_reuses_single_http_client_and_closes_on_success(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        empty_cr = MagicMock(status_code=200, headers={})
        empty_cr.json.return_value = {"message": {"items": []}}
        empty_oa = MagicMock(status_code=200, headers={})
        empty_oa.json.return_value = {"results": []}
        mock_client.get.side_effect = (
            lambda url, *a, **kw: empty_cr if "crossref" in url else empty_oa
        )

        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {"title": "First Shared Client Paper", "authors": ["Alice Patel"]},
                    {"title": "Second Shared Client Paper", "authors": ["Alice Patel"]},
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        # Exactly one httpx.Client per provider (2 total) created and closed across all requests
        self.assertEqual(mock_client_cls.call_count, 2)
        self.assertEqual(mock_client.__enter__.call_count, 2)
        self.assertEqual(mock_client.__exit__.call_count, 2)
        self.assertGreaterEqual(mock_client.get.call_count, 4)
        # Per-provider headers are passed when constructing each provider client
        for call in mock_client_cls.call_args_list:
            self.assertIn("headers", call.kwargs)
            self.assertIn("User-Agent", call.kwargs["headers"])

    @patch("publications.providers.httpx.Client")
    def test_enrichment_closes_http_client_when_provider_raises(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        mock_client.get.side_effect = [
            httpx.ReadTimeout("timeout"),
            httpx.ConnectError("connection reset"),
        ]

        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {"records": [{"title": "Exception Close Test Paper", "authors": ["Alice Patel"]}]},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["items"][0]["status"], "PROVIDER_ERROR")
        self.assertEqual(mock_client_cls.call_count, 2)
        self.assertEqual(mock_client.__exit__.call_count, 2)

    def test_build_enrichment_query_decodes_html_entities_and_bounds_verbosity(self):
        from publications.discovery import (
            _build_enrichment_query,
            _build_fallback_title_query,
            _build_provider_queries,
        )

        long_venue = (
            "Proceedings of the International Conference on Advanced Computing, "
            "Communication, Security, and Intelligent Systems, Vol. 12, Part 3."
        )
        rec = {
            "title": "  ML &amp; NLP&#39;s {Role} in   Healthcare.\n",
            "authors": ["Alice Patel", "Bob Mehta", "Carol Shah"],
            "venue_name": f"  {long_venue}  ",
            "publication_year": 2025,
        }
        query = _build_enrichment_query(rec)
        self.assertIsNotNone(query)
        self.assertNotIn("&amp;", query)
        self.assertNotIn("&#39;", query)
        self.assertNotIn("{", query)
        self.assertNotIn("}", query)
        self.assertNotIn("\n", query)
        self.assertIn("ML & NLP's Role in Healthcare", query)
        self.assertIn("Alice Patel Bob Mehta", query)
        # Third author and verbose venue omitted from primary query
        self.assertNotIn("Carol Shah", query)
        self.assertNotIn("Proceedings of the International Conference", query)
        self.assertIn("2025", query)

        # Provider-specific queries: OpenAlex is concise title + year (no authors/venue)
        prov_queries = _build_provider_queries(rec)
        self.assertEqual(prov_queries["CROSSREF"], query)
        self.assertEqual(prov_queries["OPENALEX"], "ML & NLP's Role in Healthcare 2025")

        # Fallback query is pure title only
        self.assertEqual(
            _build_fallback_title_query(rec), "ML & NLP's Role in Healthcare"
        )

    @patch("publications.providers.httpx.Client")
    def test_crossref_query_normalization_decodes_html_entities(self, mock_client_cls):
        from publications.providers import CrossrefClient

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        resp = MagicMock(status_code=200, headers={})
        resp.json.return_value = {"message": {"items": []}}
        mock_client.get.return_value = resp
        mock_client_cls.return_value = mock_client

        candidates, warning = CrossrefClient().search(
            query="  Security &amp;   Privacy\tfor IoT  "
        )
        self.assertEqual(candidates, [])
        self.assertIsNone(warning)
        sent_params = mock_client.get.call_args.kwargs["params"]
        self.assertEqual(sent_params["query.bibliographic"], "Security & Privacy for IoT")

    @patch("publications.providers.httpx.Client")
    def test_retry_crossref_only_and_openalex_only_do_not_call_other_provider(self, mock_client_cls):
        from publications.discovery import _attach_retry_tokens

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        rec = {"title": "Retry Single Provider Paper", "authors": ["Alice Patel"]}
        cr_token = _attach_retry_tokens(
            [{"provider": "CROSSREF", "outcome": "TIMEOUT", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]
        oa_token = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]

        cr_resp = MagicMock(status_code=200, headers={})
        cr_resp.json.return_value = {
            "message": {
                "items": [
                    {
                        "title": ["Retry Single Provider Paper"],
                        "DOI": "10.1000/retry-cr",
                        "issued": {"date-parts": [[2025]]},
                        "publisher": "IEEE",
                        "author": [{"given": "Alice", "family": "Patel"}],
                    }
                ]
            }
        }
        mock_client.get.return_value = cr_resp

        res_cr = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": rec,
                "providers": ["CROSSREF"],
                "index": 2,
                "attempt": 1,
                "retry_token": cr_token,
            },
            format="json",
        )
        self.assertEqual(res_cr.status_code, 200)
        self.assertEqual(Publication.objects.count(), 0)
        self.assertEqual(mock_client.get.call_count, 1)
        self.assertIn("api.crossref.org", mock_client.get.call_args.args[0])
        self.assertEqual(res_cr.data["index"], 2)
        self.assertEqual(res_cr.data["providers_retried"], ["CROSSREF"])
        self.assertEqual(res_cr.data["provider_results"][0]["provider"], "CROSSREF")
        self.assertEqual(res_cr.data["provider_results"][0]["outcome"], "SUCCESS")
        self.assertFalse(res_cr.data["provider_results"][0]["retryable"])
        self.assertIsNone(res_cr.data["provider_results"][0]["retry_token"])
        self.assertEqual(len(res_cr.data["suggestions"]), 1)

        # OpenAlex-only empty response -> EMPTY, retryable=False, Crossref not called
        oa_resp = MagicMock(status_code=200, headers={})
        oa_resp.json.return_value = {"results": []}
        mock_client.get.reset_mock()
        mock_client.get.return_value = oa_resp

        res_oa = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": rec,
                "providers": ["OPENALEX"],
                "index": 2,
                "attempt": 1,
                "retry_token": oa_token,
            },
            format="json",
        )
        self.assertEqual(res_oa.status_code, 200)
        self.assertEqual(mock_client.get.call_count, 1)
        self.assertIn("api.openalex.org", mock_client.get.call_args.args[0])
        self.assertEqual(res_oa.data["provider_results"][0]["provider"], "OPENALEX")
        self.assertEqual(res_oa.data["provider_results"][0]["outcome"], "EMPTY")
        self.assertFalse(res_oa.data["provider_results"][0]["retryable"])
        self.assertIsNone(res_oa.data["provider_results"][0]["retry_token"])

    @patch("publications.providers.time.sleep")
    @patch("publications.providers.httpx.Client")
    def test_retry_after_short_waits_and_excessive_does_not_sleep(self, mock_client_cls, mock_sleep):
        from publications.discovery import _attach_retry_tokens

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # 1. First 429, short Retry-After (1s), second request returns SUCCESS
        rec_short = {"title": "Short Retry After Paper", "authors": ["Alice Patel"]}
        tok_short = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec_short,
            next_attempt=1,
        )[0]["retry_token"]
        rate_resp_short = MagicMock(status_code=429, headers={"Retry-After": "1"})
        ok_resp = MagicMock(status_code=200, headers={})
        ok_resp.json.return_value = {
            "results": [
                {
                    "id": "https://openalex.org/W999",
                    "title": "Short Retry After Paper",
                    "doi": "https://doi.org/10.1000/oa-short",
                    "publication_year": 2025,
                    "authorships": [{"author": {"display_name": "Alice Patel"}}],
                }
            ]
        }
        mock_client.get.side_effect = [rate_resp_short, ok_resp]

        res_short = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": rec_short,
                "providers": ["OPENALEX"],
                "attempt": 1,
                "retry_token": tok_short,
            },
            format="json",
        )
        self.assertEqual(res_short.status_code, 200)
        mock_sleep.assert_called_once_with(1.0)
        self.assertEqual(mock_client.get.call_count, 2)
        pr = res_short.data["provider_results"][0]
        self.assertEqual(pr["outcome"], "SUCCESS")
        self.assertFalse(pr["retryable"])
        self.assertEqual(pr["retry_after_action"], "waited")
        self.assertFalse(pr["retry_deferred"])
        self.assertEqual(len(res_short.data["suggestions"]), 1)

        # 2. First 429, short Retry-After (1s), second request ALSO returns 429
        mock_sleep.reset_mock()
        mock_client.get.reset_mock()
        rec_double = {"title": "Double 429 Paper", "authors": ["Alice Patel"]}
        tok_double = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec_double,
            next_attempt=1,
        )[0]["retry_token"]
        mock_client.get.side_effect = [
            MagicMock(status_code=429, headers={"Retry-After": "1"}),
            MagicMock(status_code=429, headers={"Retry-After": "30"}),
        ]

        res_double = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": rec_double,
                "providers": ["OPENALEX"],
                "attempt": 1,
                "retry_token": tok_double,
            },
            format="json",
        )
        self.assertEqual(res_double.status_code, 200)
        mock_sleep.assert_called_once_with(1.0)
        self.assertEqual(mock_client.get.call_count, 2)
        pr_double = res_double.data["provider_results"][0]
        self.assertEqual(pr_double["outcome"], "RATE_LIMITED")
        self.assertTrue(pr_double["retryable"])
        self.assertTrue(pr_double["retry_deferred"])
        self.assertEqual(pr_double["retry_after_action"], "deferred")
        self.assertEqual(pr_double["retry_after_seconds"], 30.0)
        self.assertIsNotNone(pr_double["retry_token"])

        # 3. Excessive Retry-After (120s) must NOT sleep and stays deferred
        mock_sleep.reset_mock()
        mock_client.get.reset_mock()
        rec_long = {"title": "Long Retry After Paper", "authors": ["Alice Patel"]}
        tok_long = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec_long,
            next_attempt=1,
        )[0]["retry_token"]
        mock_client.get.side_effect = [MagicMock(status_code=429, headers={"Retry-After": "120"})]

        res_long = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": rec_long,
                "providers": ["OPENALEX"],
                "attempt": 1,
                "retry_token": tok_long,
            },
            format="json",
        )
        self.assertEqual(res_long.status_code, 200)
        mock_sleep.assert_not_called()
        self.assertEqual(mock_client.get.call_count, 1)
        pr_long = res_long.data["provider_results"][0]
        self.assertEqual(pr_long["outcome"], "RATE_LIMITED")
        self.assertTrue(pr_long["retryable"])
        self.assertTrue(pr_long["retry_deferred"])
        self.assertEqual(pr_long["retry_after_seconds"], 120.0)

    @patch("publications.providers.httpx.Client")
    def test_retry_timeout_is_retryable_and_permanent_400_is_not(self, mock_client_cls):
        from publications.discovery import _attach_retry_tokens

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        rec = {"title": "Outcome Flags Paper", "authors": ["Alice Patel"]}
        cr_tok = _attach_retry_tokens(
            [{"provider": "CROSSREF", "outcome": "TIMEOUT", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]
        oa_tok = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]

        mock_client.get.side_effect = [
            httpx.ReadTimeout("timed out"),
            MagicMock(status_code=400, headers={}),
        ]
        res_cr = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["CROSSREF"], "attempt": 1, "retry_token": cr_tok},
            format="json",
        )
        self.assertEqual(res_cr.status_code, 200)
        pr_cr = res_cr.data["provider_results"][0]
        self.assertEqual(pr_cr["outcome"], "TIMEOUT")
        self.assertTrue(pr_cr["retryable"])
        self.assertIsNotNone(pr_cr["retry_token"])

        res_oa = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "attempt": 1, "retry_token": oa_tok},
            format="json",
        )
        self.assertEqual(res_oa.status_code, 200)
        pr_oa = res_oa.data["provider_results"][0]
        self.assertEqual(pr_oa["outcome"], "PERMANENT_ERROR")
        self.assertFalse(pr_oa["retryable"])
        self.assertIsNone(pr_oa["retry_token"])

    @patch("publications.providers.httpx.Client")
    def test_retry_attempt_limit_exhausts_token_and_rejects_tampering(self, mock_client_cls):
        from datetime import timedelta
        from django.utils import timezone
        from publications.discovery import _attach_retry_tokens, _record_retry_fingerprint
        from publications.models import EnrichmentRetryState

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client.get.return_value = MagicMock(status_code=503, headers={})
        mock_client_cls.return_value = mock_client

        rec = {"title": "Attempt Limit Paper", "authors": ["Alice Patel"]}
        fp = _record_retry_fingerprint(rec)
        tok = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]

        # Attempts 1 through 5 succeed when cooldown has expired
        for expected_attempt in range(1, 6):
            if expected_attempt > 1:
                EnrichmentRetryState.objects.filter(
                    record_fingerprint=fp, provider="OPENALEX"
                ).update(next_retry_at=timezone.now() - timedelta(seconds=1))
            r = self.client.post(
                "/api/v1/discovery/enrich/retry/",
                {
                    "record": rec,
                    "providers": ["OPENALEX"],
                    "attempt": expected_attempt,
                    "retry_token": tok,
                },
                format="json",
            )
            self.assertEqual(r.status_code, 200)
            pr = r.data["provider_results"][0]
            self.assertEqual(pr["retry_count"], expected_attempt)
            self.assertEqual(pr["max_retries"], 5)
            self.assertEqual(pr["retries_remaining"], 5 - expected_attempt)
            if expected_attempt < 5:
                tok = pr["retry_token"]
                self.assertIsNotNone(tok)
                # Client trying to downgrade attempt=1 with tok for next attempt is rejected
                if expected_attempt == 1:
                    r_downgrade = self.client.post(
                        "/api/v1/discovery/enrich/retry/",
                        {"record": rec, "providers": ["OPENALEX"], "attempt": 1, "retry_token": tok},
                        format="json",
                    )
                    self.assertEqual(r_downgrade.status_code, 400)
            else:
                self.assertFalse(pr["retryable"])
                self.assertIsNone(pr["retry_token"])

        # 6th attempt rejected by backend even with a freshly constructed token
        tok_6 = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
            record=rec,
            next_attempt=5,
        )[0]["retry_token"]
        r6 = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": tok_6},
            format="json",
        )
        self.assertEqual(r6.status_code, 400)
        self.assertEqual(r6.data.get("code"), "RETRY_LIMIT_REACHED")

        # Crossref retry budget on the same paper is independent (0/5 used)
        cr_tok = _attach_retry_tokens(
            [{"provider": "CROSSREF", "outcome": "TIMEOUT", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]
        r_cr = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["CROSSREF"], "retry_token": cr_tok},
            format="json",
        )
        self.assertEqual(r_cr.status_code, 200)
        self.assertEqual(r_cr.data["provider_results"][0]["retry_count"], 1)

        # Different paper has completely independent retry budget (0/5 used)
        other_rec = {"title": "Completely Different Paper", "authors": ["Alice Patel"]}
        other_tok = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
            record=other_rec,
            next_attempt=1,
        )[0]["retry_token"]
        r_other = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": other_rec, "providers": ["OPENALEX"], "retry_token": other_tok},
            format="json",
        )
        self.assertEqual(r_other.status_code, 200)
        self.assertEqual(r_other.data["provider_results"][0]["retry_count"], 1)

        # Token bound to different record or provider is rejected
        r_other_rec = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Mismatch Paper"}, "providers": ["OPENALEX"], "retry_token": tok},
            format="json",
        )
        self.assertEqual(r_other_rec.status_code, 400)
        r_other_prov = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["CROSSREF"], "retry_token": tok},
            format="json",
        )
        self.assertEqual(r_other_prov.status_code, 400)

        # Non-retryable outcomes (SUCCESS, EMPTY) do not receive tokens
        non_retryable = _attach_retry_tokens(
            [
                {"provider": "CROSSREF", "outcome": "SUCCESS", "retryable": False},
                {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
            ],
            record=rec,
            next_attempt=1,
        )
        self.assertIsNone(non_retryable[0]["retry_token"])
        self.assertIsNone(non_retryable[1]["retry_token"])

    def test_retry_validation_and_permissions(self):
        # Missing retry_token rejected
        r_no_tok = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Test Paper"}, "providers": ["OPENALEX"]},
            format="json",
        )
        self.assertEqual(r_no_tok.status_code, 400)

        # Multi-provider retry rejected
        r_multi = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Test Paper"},
                "providers": ["CROSSREF", "OPENALEX"],
                "retry_token": "dummy",
            },
            format="json",
        )
        self.assertEqual(r_multi.status_code, 400)

        # Unsupported provider rejected
        r_bad_prov = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Test Paper"},
                "providers": ["GOOGLE_SCHOLAR"],
                "retry_token": "dummy",
            },
            format="json",
        )
        self.assertEqual(r_bad_prov.status_code, 400)

        # Arbitrary URL / header field rejected
        r_extra = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Test Paper"},
                "providers": ["OPENALEX"],
                "retry_token": "dummy",
                "url": "https://evil.example.com",
            },
            format="json",
        )
        self.assertEqual(r_extra.status_code, 400)

        # Attempt > 5 rejected
        r_attempt = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Test Paper"},
                "providers": ["OPENALEX"],
                "attempt": 6,
                "retry_token": "dummy",
            },
            format="json",
        )
        self.assertEqual(r_attempt.status_code, 400)

        # Unauthenticated rejected
        anon = APIClient()
        r_anon = anon.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Test Paper"}, "providers": ["OPENALEX"], "retry_token": "dummy"},
            format="json",
        )
        self.assertEqual(r_anon.status_code, 401)

        # Non-faculty rejected
        admin = User.objects.create_user(
            email="enrich.admin@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        admin_client = APIClient()
        admin_client.force_authenticate(user=admin)
        r_admin = admin_client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Test Paper"}, "providers": ["OPENALEX"], "retry_token": "dummy"},
            format="json",
        )
        self.assertEqual(r_admin.status_code, 403)

    def test_scholar_preview_preserves_original_order_and_indices_for_19_records(self):
        # Mixed years including missing year; preview must preserve exact input indices 0..18
        records = [
            {
                "title": f"Ordered Paper {i + 1}",
                "authors": ["Alice Patel"],
                "publication_year": None if i == 4 else 2010 + ((19 - i) % 15),
            }
            for i in range(19)
        ]
        res = self.client.post(
            "/api/v1/discovery/preview/",
            {"records": records},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        indices = [item["index"] for item in res.data["items"]]
        self.assertEqual(indices, list(range(19)))
        titles = [item["record"]["title"] for item in res.data["items"]]
        self.assertEqual(titles, [f"Ordered Paper {i + 1}" for i in range(19)])

        # Simulate accepting metadata that fills the missing year on index 4 (item #5)
        updated_records = [dict(r) for r in records]
        updated_records[4]["publication_year"] = 2026
        re_res = self.client.post(
            "/api/v1/discovery/preview/",
            {"records": updated_records},
            format="json",
        )
        self.assertEqual(re_res.status_code, 200)
        self.assertEqual([item["index"] for item in re_res.data["items"]], list(range(19)))
        self.assertEqual(re_res.data["items"][4]["record"]["title"], "Ordered Paper 5")
        self.assertEqual(re_res.data["items"][4]["record"]["publication_year"], 2026)

    def test_title_normalization_handles_html_entities_and_latex_ampersand(self):
        from publications.services import normalize_title
        from publications.providers import _clean_bibliographic_str

        variants = [
            "A & B",
            "A &amp; B",
            "A &amp;amp; B",
            r"A \& B",
        ]
        normalized = [normalize_title(v) for v in variants]
        self.assertEqual(normalized, ["a b", "a b", "a b", "a b"])
        for val in normalized:
            self.assertNotIn("amp", val.split())

        # Provider string normalization decodes single/double-encoded entities
        self.assertEqual(_clean_bibliographic_str("AI &amp;amp; ML"), "AI & ML")
        self.assertEqual(_clean_bibliographic_str(r"AI \& SOCIETY"), "AI & SOCIETY")

    @patch("publications.providers.httpx.Client")
    def test_candidate_beyond_rank_five_retrieved_with_new_limit(self, mock_client_cls):
        from publications.providers import MAX_QUERY_RESULTS

        self.assertGreaterEqual(MAX_QUERY_RESULTS, 10)
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # Place matching candidate at rank #7 (index 6) in OpenAlex results
        oa_results = [
            {
                "id": f"https://openalex.org/W{i}",
                "title": f"Unrelated Filler Paper Number {i}",
                "publication_year": 2020,
                "authorships": [{"author": {"display_name": "Other Author"}}],
            }
            for i in range(6)
        ] + [
            {
                "id": "https://openalex.org/Wtarget",
                "title": "Deep Rank Gujarati Morphology Paper",
                "doi": "https://doi.org/10.1000/deep-rank-7",
                "publication_year": 2021,
                "authorships": [{"author": {"display_name": "Alice Patel"}}],
            }
        ]
        cr_empty = MagicMock(status_code=200, headers={})
        cr_empty.json.return_value = {"message": {"items": []}}
        oa_resp = MagicMock(status_code=200, headers={})
        oa_resp.json.return_value = {"results": oa_results}
        mock_client.get.side_effect = [cr_empty, oa_resp, cr_empty]

        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": "Deep Rank Gujarati Morphology Paper",
                        "authors": ["Alice Patel"],
                        "publication_year": 2021,
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        item = res.data["items"][0]
        self.assertEqual(item["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(item["suggestions"][0]["fillable_fields"]["doi"], "10.1000/deep-rank-7")

    @patch("publications.providers.httpx.Client")
    def test_fallback_query_recovers_candidate_without_repeating_on_failure(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        cr_empty = MagicMock(status_code=200, headers={})
        cr_empty.json.return_value = {"message": {"items": []}}
        oa_429 = MagicMock(status_code=429, headers={"Retry-After": "60"})
        cr_fb_hit = MagicMock(status_code=200, headers={})
        cr_fb_hit.json.return_value = {
            "message": {
                "items": [
                    {
                        "title": ["Fallback Recovery &amp;amp; Test Paper"],
                        "DOI": "10.1000/fb-hit",
                        "issued": {"date-parts": [[2025]]},
                        "container-title": ["arXiv"],
                        "publisher": "arXiv",
                        "author": [{"given": "Alice", "family": "Patel"}],
                    }
                ]
            }
        }
        # Primary: Crossref empty, OpenAlex 429; Fallback: Crossref ONLY (never re-hit 429 OpenAlex)
        mock_client.get.side_effect = [cr_empty, oa_429, cr_fb_hit]

        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": r"Fallback Recovery \& Test Paper",
                        "authors": ["Alice Patel"],
                        "venue_name": "ICON Proceedings",
                        "publication_year": 2024,
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(mock_client.get.call_count, 3)
        self.assertIn("api.crossref.org", mock_client.get.call_args_list[2].args[0])
        item = res.data["items"][0]
        self.assertTrue(item["fallback_used"])
        self.assertEqual(item["status"], "SUGGESTIONS_FOUND")
        sug = item["suggestions"][0]
        self.assertEqual(sug["search_stage"], "fallback")
        # Year discrepancy (2024 vs 2025) and venue conflict (ICON vs arXiv) flagged without overwriting
        self.assertTrue(sug["has_year_discrepancy"])
        self.assertEqual(sug["scholar_year"], 2024)
        self.assertEqual(sug["candidate_year"], 2025)
        self.assertTrue(sug["has_venue_conflict"])
        self.assertNotIn("publication_year", sug["fillable_fields"])
        self.assertEqual(sug["fillable_fields"]["doi"], "10.1000/fb-hit")

    @patch("publications.providers.httpx.Client")
    def test_match_no_fillable_fields_distinct_from_no_match_and_diagnostics(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # Matching candidate has no DOI/URLs/publisher to fill
        cr_resp = MagicMock(status_code=200, headers={})
        cr_resp.json.return_value = {
            "message": {
                "items": [
                    {
                        "title": ["Complete Match Without New Fields"],
                        "issued": {"date-parts": [[2024]]},
                        "container-title": ["Same Venue"],
                        "author": [{"given": "Alice", "family": "Patel"}],
                    }
                ]
            }
        }
        oa_empty = MagicMock(status_code=200, headers={})
        oa_empty.json.return_value = {"results": []}
        mock_client.get.side_effect = [cr_resp, oa_empty, oa_empty]

        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": "Complete Match Without New Fields",
                        "authors": ["Alice Patel"],
                        "venue_name": "Same Venue",
                        "publication_year": 2024,
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        item = res.data["items"][0]
        self.assertEqual(item["status"], "MATCH_NO_FILLABLE_FIELDS")
        self.assertEqual(res.data["summary"]["match_no_fillable_fields"], 1)
        self.assertEqual(res.data["summary"]["no_match"], 0)
        # OpenAlex primary was EMPTY, so OpenAlex fallback independently ran
        self.assertTrue(item["fallback_used"])
        self.assertTrue(len(item["diagnostics"]) >= 1)
        cr_diag = next(d for d in item["diagnostics"] if d["provider"] == "CROSSREF")
        self.assertEqual(cr_diag["rejection_reasons"].get("NO_FILLABLE_FIELDS"), 1)

    @patch("publications.discovery.search_enrichment_candidates")
    def test_matching_ms_excludes_primary_and_fallback_search_time(self, mock_search):
        """Mocked monotonic clock proves matching_ms measures ONLY candidate evaluation."""
        clock_state = {"t": 0.0}

        def fake_monotonic():
            return clock_state["t"]

        def fake_search(*, doi=None, query=None, provider_queries=None, providers=None, retry_attempt=0):
            # Simulate slow network I/O (5.0s primary, 3.0s fallback)
            clock_state["t"] += 5.0 if providers is None else 3.0
            if providers is None:
                return {
                    "search_mode": "query",
                    "candidates": [],
                    "warnings": [],
                    "provider_results": [
                        {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                        {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
                    ],
                }
            return {
                "search_mode": "query",
                "candidates": [],
                "warnings": [],
                "provider_results": [
                    {"provider": providers[0], "outcome": "EMPTY", "retryable": False}
                ],
            }

        def fake_eval(record, missing_fields, raw_candidates, *, search_stage="primary"):
            # Simulate 0.025s (25ms) CPU evaluation per call
            clock_state["t"] += 0.025
            return [], 0, []

        mock_search.side_effect = fake_search
        with patch("publications.discovery.time.monotonic", side_effect=fake_monotonic), patch(
            "publications.discovery._evaluate_candidates_with_diagnostics", side_effect=fake_eval
        ), self.assertLogs("publications.discovery", level="INFO") as logs:
            res = self.client.post(
                "/api/v1/discovery/enrich/",
                {
                    "records": [
                        {
                            "title": "Clock Separation Test Paper",
                            "authors": ["Alice Patel"],
                            "publication_year": 2024,
                        }
                    ]
                },
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        item_log = next(line for line in logs.output if "enrichment_item" in line)
        # Primary (5s) + Crossref fb (3s) + OpenAlex fb (3s) = 11000.0ms
        self.assertIn("provider_search_ms=11000.0", item_log)
        # 3 eval calls * 25ms = 75.0ms (NO network time leaked into matching_ms!)
        self.assertIn("matching_ms=75.0", item_log)
        self.assertIn("total_ms=11075.0", item_log)

    @patch("publications.discovery.search_enrichment_candidates")
    def test_per_provider_fallback_eligibility_cases_a_through_e(self, mock_search):
        # Case A: Crossref matches with NO_FILLABLE_FIELDS; OpenAlex returns EMPTY -> OpenAlex fallback runs
        no_fill_cr = {
            "title": "Case A Paper",
            "publication_year": 2024,
            "venue_name": "Same Venue",
            "metadata_source": MetadataSource.CROSSREF,
            "authors": [{"author_name": "Alice Patel"}],
        }
        oa_fb_hit = {
            "title": "Case A Paper",
            "doi": "10.1000/case-a-oa",
            "publication_year": 2024,
            "metadata_source": MetadataSource.OPENALEX,
            "authors": [{"author_name": "Alice Patel"}],
        }
        mock_search.side_effect = [
            {
                "search_mode": "query",
                "candidates": [no_fill_cr],
                "warnings": [],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "SUCCESS", "retryable": False},
                    {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
                ],
            },
            {
                "search_mode": "query",
                "candidates": [oa_fb_hit],
                "warnings": [],
                "provider_results": [
                    {"provider": "OPENALEX", "outcome": "SUCCESS", "retryable": False}
                ],
            },
        ]
        res_a = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": "Case A Paper",
                        "authors": ["Alice Patel"],
                        "venue_name": "Same Venue",
                        "publication_year": 2024,
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res_a.status_code, 200)
        self.assertEqual(mock_search.call_count, 2)
        self.assertEqual(mock_search.call_args_list[1].kwargs["providers"], ["OPENALEX"])

        self.assertEqual(res_a.data["items"][0]["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(
            res_a.data["items"][0]["suggestions"][0]["fillable_fields"]["doi"],
            "10.1000/case-a-oa",
        )

        # Case B: OpenAlex matches with NO_FILLABLE_FIELDS; Crossref returns EMPTY -> Crossref fallback runs
        mock_search.reset_mock()
        no_fill_oa = {**no_fill_cr, "title": "Case B Paper", "metadata_source": MetadataSource.OPENALEX}
        cr_fb_hit = {
            "title": "Case B Paper",
            "doi": "10.1000/case-b-cr",
            "publication_year": 2024,
            "metadata_source": MetadataSource.CROSSREF,
            "authors": [{"author_name": "Alice Patel"}],
        }
        mock_search.side_effect = [
            {
                "search_mode": "query",
                "candidates": [no_fill_oa],
                "warnings": [],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                    {"provider": "OPENALEX", "outcome": "SUCCESS", "retryable": False},
                ],
            },
            {
                "search_mode": "query",
                "candidates": [cr_fb_hit],
                "warnings": [],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "SUCCESS", "retryable": False}
                ],
            },
        ]
        res_b = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": "Case B Paper",
                        "authors": ["Alice Patel"],
                        "venue_name": "Same Venue",
                        "publication_year": 2024,
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res_b.status_code, 200)
        self.assertEqual(mock_search.call_count, 2)
        self.assertEqual(mock_search.call_args_list[1].kwargs["providers"], ["CROSSREF"])
        self.assertEqual(
            res_b.data["items"][0]["suggestions"][0]["fillable_fields"]["doi"],
            "10.1000/case-b-cr",
        )

        # Case C: Both providers produce suggestions on primary -> NO fallback
        mock_search.reset_mock()
        mock_search.side_effect = [
            {
                "search_mode": "query",
                "candidates": [
                    {**cr_fb_hit, "title": "Case C Paper", "doi": "10.1000/case-c"},
                    {**oa_fb_hit, "title": "Case C Paper", "doi": "10.1000/case-c"},
                ],
                "warnings": [],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "SUCCESS", "retryable": False},
                    {"provider": "OPENALEX", "outcome": "SUCCESS", "retryable": False},
                ],
            }
        ]
        res_c = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {"title": "Case C Paper", "authors": ["Alice Patel"], "publication_year": 2024}
                ]
            },
            format="json",
        )
        self.assertEqual(res_c.status_code, 200)
        self.assertEqual(mock_search.call_count, 1)
        self.assertFalse(res_c.data["items"][0]["fallback_used"])

        # Case D: Crossref RATE_LIMITED, OpenAlex EMPTY -> ONLY OpenAlex gets fallback
        mock_search.reset_mock()
        mock_search.side_effect = [
            {
                "search_mode": "query",
                "candidates": [],
                "warnings": [{"provider": "CROSSREF", "message": "429"}],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "RATE_LIMITED", "retryable": True},
                    {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
                ],
            },
            {
                "search_mode": "query",
                "candidates": [],
                "warnings": [],
                "provider_results": [
                    {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False}
                ],
            },
        ]
        res_d = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {"title": "Case D Paper", "authors": ["Alice Patel"], "publication_year": 2024}
                ]
            },
            format="json",
        )
        self.assertEqual(res_d.status_code, 200)
        self.assertEqual(mock_search.call_count, 2)
        self.assertEqual(mock_search.call_args_list[1].kwargs["providers"], ["OPENALEX"])

        # Case E: Crossref primary has a usable suggestion, OpenAlex primary returns EMPTY
        # -> Crossref must NOT run fallback; OpenAlex MUST run fallback; both suggestions retained.
        mock_search.reset_mock()
        cr_e_hit = {
            "title": "Case E Paper",
            "doi": "10.1000/case-e-shared",
            "publication_year": 2024,
            "publisher": "IEEE",
            "metadata_source": MetadataSource.CROSSREF,
            "authors": [{"author_name": "Alice Patel"}],
        }
        oa_e_fb_hit = {
            "title": "Case E Paper",
            "doi": "10.1000/case-e-shared",
            "publication_year": 2024,
            "source_url": "https://openalex.org/Wcase-e",
            "metadata_source": MetadataSource.OPENALEX,
            "authors": [{"author_name": "Alice Patel"}],
        }
        mock_search.side_effect = [
            {
                "search_mode": "query",
                "candidates": [cr_e_hit],
                "warnings": [],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "SUCCESS", "retryable": False},
                    {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
                ],
            },
            {
                "search_mode": "query",
                "candidates": [oa_e_fb_hit],
                "warnings": [],
                "provider_results": [
                    {"provider": "OPENALEX", "outcome": "SUCCESS", "retryable": False}
                ],
            },
        ]
        res_e = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {"title": "Case E Paper", "authors": ["Alice Patel"], "publication_year": 2024}
                ]
            },
            format="json",
        )
        self.assertEqual(res_e.status_code, 200)
        self.assertEqual(mock_search.call_count, 2)
        self.assertEqual(mock_search.call_args_list[1].kwargs["providers"], ["OPENALEX"])
        item_e = res_e.data["items"][0]
        self.assertTrue(item_e["fallback_used"])
        self.assertEqual(item_e["status"], "SUGGESTIONS_FOUND")
        sugs_by_prov = {s["provider"]: s for s in item_e["suggestions"]}
        self.assertEqual(set(sugs_by_prov.keys()), {"CROSSREF", "OPENALEX"})
        self.assertEqual(sugs_by_prov["CROSSREF"]["fillable_fields"]["publisher"], "IEEE")
        self.assertEqual(sugs_by_prov["CROSSREF"]["search_stage"], "primary")
        self.assertEqual(
            sugs_by_prov["OPENALEX"]["fillable_fields"]["source_url"],
            "https://openalex.org/Wcase-e",
        )
        self.assertEqual(sugs_by_prov["OPENALEX"]["search_stage"], "fallback")

    @patch("publications.discovery.search_enrichment_candidates")
    def test_fallback_failure_preserves_healthy_primary_and_no_invalid_retry_token(self, mock_search):
        # Crossref primary EMPTY + fallback TIMEOUT; OpenAlex primary SUCCESS with suggestion
        oa_sug = {
            "title": "Preserve Primary Paper",
            "doi": "10.1000/preserve-1",
            "publication_year": 2024,
            "metadata_source": MetadataSource.OPENALEX,
            "authors": [{"author_name": "Alice Patel"}],
        }
        mock_search.side_effect = [
            {
                "search_mode": "query",
                "candidates": [oa_sug],
                "warnings": [],
                "provider_results": [
                    {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                    {"provider": "OPENALEX", "outcome": "SUCCESS", "retryable": False},
                ],
            },
            {
                "search_mode": "query",
                "candidates": [],
                "warnings": [{"provider": "CROSSREF", "message": "Crossref request timed out."}],
                "provider_results": [
                    {
                        "provider": "CROSSREF",
                        "outcome": "TIMEOUT",
                        "retryable": True,
                        "message": "Crossref request timed out.",
                    }
                ],
            },
        ]
        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {
                        "title": "Preserve Primary Paper",
                        "authors": ["Alice Patel"],
                        "publication_year": 2024,
                    }
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        item = res.data["items"][0]
        self.assertEqual(item["status"], "SUGGESTIONS_FOUND")
        self.assertEqual(len(item["suggestions"]), 1)
        by_prov = {pr["provider"]: pr for pr in item["provider_results"]}
        # Primary EMPTY preserved; no retry token issued for healthy primary
        self.assertEqual(by_prov["CROSSREF"]["outcome"], "EMPTY")
        self.assertFalse(by_prov["CROSSREF"]["retryable"])
        self.assertIsNone(by_prov["CROSSREF"]["retry_token"])
        # Fallback warning is still visible
        self.assertTrue(any(w["provider"] == "CROSSREF" for w in item["warnings"]))

    @patch("publications.discovery.search_enrichment_candidates")
    def test_fallback_cache_reuses_empty_success_and_does_not_cache_failures(self, mock_search):
        # Two different authors -> different primary keys, SAME fallback title-only query
        fb_calls = []

        def fake_search(*, doi=None, query=None, provider_queries=None, providers=None, retry_attempt=0):
            if providers is None:
                return {
                    "search_mode": "query",
                    "candidates": [],
                    "warnings": [],
                    "provider_results": [
                        {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False},
                        {"provider": "OPENALEX", "outcome": "EMPTY", "retryable": False},
                    ],
                }
            prov = providers[0]
            fb_calls.append((prov, query))
            if prov == "CROSSREF":
                return {
                    "search_mode": "query",
                    "candidates": [],
                    "warnings": [],
                    "provider_results": [
                        {"provider": "CROSSREF", "outcome": "EMPTY", "retryable": False}
                    ],
                }
            # OpenAlex fallback returns RATE_LIMITED -> must NOT be cached
            return {
                "search_mode": "query",
                "candidates": [],
                "warnings": [{"provider": "OPENALEX", "message": "429"}],
                "provider_results": [
                    {"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}
                ],
            }

        mock_search.side_effect = fake_search
        res = self.client.post(
            "/api/v1/discovery/enrich/",
            {
                "records": [
                    {"title": "Shared Fallback Title", "authors": ["Alice Patel"], "publication_year": 2024},
                    {"title": "Shared Fallback Title", "authors": ["Bob Mehta"], "publication_year": 2024},
                ]
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        # Crossref EMPTY fallback executed ONCE (2nd item hit cache)
        cr_fb_calls = [c for c in fb_calls if c[0] == "CROSSREF"]
        self.assertEqual(len(cr_fb_calls), 1)
        # OpenAlex RATE_LIMITED fallback was NOT cached (executed twice)
        oa_fb_calls = [c for c in fb_calls if c[0] == "OPENALEX"]
        self.assertEqual(len(oa_fb_calls), 2)
        # Both items remain NO_MATCH (healthy primary EMPTY not overwritten by fallback 429)
        self.assertEqual(res.data["items"][0]["status"], "NO_MATCH")
        self.assertEqual(res.data["items"][1]["status"], "NO_MATCH")

    @patch("publications.providers.httpx.Client")
    def test_persistent_cooldown_blocks_while_in_progress_and_after_response(self, mock_client_cls):
        from datetime import timedelta
        from django.utils import timezone
        from publications.discovery import _attach_retry_tokens, _record_retry_fingerprint
        from publications.models import EnrichmentRetryState

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client.get.return_value = MagicMock(status_code=503, headers={})
        mock_client_cls.return_value = mock_client

        rec = {"title": "Persistent Cooldown Paper", "authors": ["Alice Patel"]}
        fp = _record_retry_fingerprint(rec)
        tok1 = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]

        # 1. Simulate active in_progress reservation -> rejected with HTTP 409
        EnrichmentRetryState.objects.create(
            record_fingerprint=fp,
            provider="OPENALEX",
            retry_count=1,
            last_outcome="TRANSIENT_ERROR",
            is_retryable=True,
            in_progress=True,
            last_initiated_at=timezone.now(),
            next_retry_at=timezone.now() + timedelta(seconds=10),
        )
        r_busy = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": tok1},
            format="json",
        )
        self.assertEqual(r_busy.status_code, 409)
        self.assertEqual(r_busy.data.get("code"), "RETRY_IN_PROGRESS")

        # 2. Simulate completed response with active cooldown -> rejected with HTTP 429
        EnrichmentRetryState.objects.filter(record_fingerprint=fp, provider="OPENALEX").update(
            in_progress=False,
            next_retry_at=timezone.now() + timedelta(seconds=10),
        )
        r_cool = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": tok1},
            format="json",
        )
        self.assertEqual(r_cool.status_code, 429)
        self.assertEqual(r_cool.data.get("code"), "COOLDOWN_ACTIVE")
        self.assertGreater(r_cool.data.get("cooldown_remaining_seconds"), 0)

        # 3. Stale in_progress lock (> 30s old) is safely recovered when cooldown expired
        tok2 = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
            record=rec,
            next_attempt=2,
        )[0]["retry_token"]
        EnrichmentRetryState.objects.filter(record_fingerprint=fp, provider="OPENALEX").update(
            in_progress=True,
            last_initiated_at=timezone.now() - timedelta(seconds=60),
            next_retry_at=timezone.now() - timedelta(seconds=5),
        )
        # Replaying old tok1 (attempt=1) when state.retry_count=1 is rejected as stale
        r_stale = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": tok1},
            format="json",
        )
        self.assertEqual(r_stale.status_code, 400)
        self.assertEqual(r_stale.data.get("code"), "STALE_RETRY_TOKEN")

        r_recov = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": tok2},
            format="json",
        )
        self.assertEqual(r_recov.status_code, 200)
        state = EnrichmentRetryState.objects.get(record_fingerprint=fp, provider="OPENALEX")
        self.assertFalse(state.in_progress)
        self.assertEqual(state.retry_count, 2)

    @patch("publications.providers.time.sleep")
    @patch("publications.providers.httpx.Client")
    def test_openalex_daily_budget_429_and_crossref_429_headers(self, mock_client_cls, mock_sleep):
        from publications.providers import (
            CrossrefClient,
            OpenAlexClient,
            compute_provider_retry_cooldown,
        )

        # Exponential backoff curves
        self.assertEqual(
            [compute_provider_retry_cooldown(provider="CROSSREF", attempt=i, outcome="TIMEOUT")[0] for i in range(1, 6)],
            [3.0, 6.0, 12.0, 24.0, 30.0],
        )
        self.assertEqual(
            [compute_provider_retry_cooldown(provider="OPENALEX", attempt=i, outcome="TIMEOUT")[0] for i in range(1, 6)],
            [4.0, 8.0, 16.0, 32.0, 60.0],
        )

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # OpenAlex daily budget exhaustion (reason=daily_budget, X-RateLimit-Reset=7200) -> no sleep!
        daily_resp = MagicMock(
            status_code=429,
            headers={"Retry-After": "1", "X-RateLimit-Reset": "7200"},
        )
        daily_resp.json.return_value = {"reason": "daily_budget"}
        mock_client.get.return_value = daily_resp

        from publications.discovery import _attach_retry_tokens

        rec = {"title": "Daily Budget Test Paper", "authors": ["Alice Patel"]}
        oa_tok = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]
        res = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": oa_tok},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        mock_sleep.assert_not_called()
        pr = res.data["provider_results"][0]
        self.assertEqual(pr["cooldown_reason"], "DAILY_BUDGET_EXHAUSTED")
        self.assertGreaterEqual(pr["cooldown_remaining_seconds"], 7100)

        # Crossref 429 parses polite pool & interval headers
        cr_resp = MagicMock(
            status_code=429,
            headers={
                "x-api-pool": "polite",
                "X-Rate-Limit-Limit": "3",
                "X-Rate-Limit-Interval": "2s",
                "X-Concurrency-Limit": "5",
            },
        )
        mock_client.get.return_value = cr_resp
        _, cr_warn = CrossrefClient().search(query="Test Crossref Limit")
        self.assertIn("polite pool", cr_warn)

        # OpenAlex client directly returns daily budget message
        mock_client.get.return_value = daily_resp
        _, oa_warn = OpenAlexClient().search(query="Test OpenAlex Daily")
        self.assertIn("daily API budget exhausted", oa_warn)

    def test_parse_retry_after_supports_seconds_http_date_and_rejects_malformed(self):
        from datetime import datetime, timedelta, timezone as dt_tz
        from email.utils import format_datetime
        from publications.providers import _parse_retry_after_seconds

        self.assertEqual(_parse_retry_after_seconds("15"), 15.0)
        self.assertEqual(_parse_retry_after_seconds("2.5"), 2.5)
        self.assertEqual(_parse_retry_after_seconds("0"), 0.0)
        # Future HTTP-date (~60s from now)
        future_dt = datetime.now(dt_tz.utc) + timedelta(seconds=60)
        parsed_future = _parse_retry_after_seconds(format_datetime(future_dt, usegmt=True))
        self.assertIsNotNone(parsed_future)
        self.assertTrue(50.0 <= parsed_future <= 65.0)
        # Past HTTP-date clamps to 0.0
        past_dt = datetime.now(dt_tz.utc) - timedelta(seconds=60)
        self.assertEqual(_parse_retry_after_seconds(format_datetime(past_dt, usegmt=True)), 0.0)
        # Invalid/negative/infinite/blank values return None
        for bad in (None, "", "   ", "-5", "NaN", "inf", "not-a-date"):
            self.assertIsNone(_parse_retry_after_seconds(bad))

    @patch("publications.providers.httpx.Client")
    def test_openalex_daily_budget_without_reset_disables_retry_instead_of_guessing(
        self, mock_client_cls
    ):
        from publications.discovery import _attach_retry_tokens
        from publications.models import EnrichmentRetryState
        from publications.providers import compute_provider_retry_cooldown

        wait, reason = compute_provider_retry_cooldown(
            provider="OPENALEX",
            attempt=1,
            outcome="RATE_LIMITED",
            retry_after_seconds=None,
            cooldown_reason="DAILY_BUDGET_EXHAUSTED",
        )
        self.assertIsNone(wait)
        self.assertEqual(reason, "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET")

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        no_reset_resp = MagicMock(status_code=429, headers={})
        no_reset_resp.json.return_value = {"reason": "daily_budget"}
        mock_client.get.return_value = no_reset_resp
        mock_client_cls.return_value = mock_client

        rec = {"title": "Daily Budget Unknown Reset Paper", "authors": ["Alice Patel"]}
        tok = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec,
            next_attempt=1,
        )[0]["retry_token"]
        res = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "retry_token": tok},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        pr = res.data["provider_results"][0]
        self.assertEqual(pr["cooldown_reason"], "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET")
        self.assertFalse(pr["retryable"])
        self.assertIsNone(pr["retry_token"])
        self.assertIsNone(pr["next_retry_at"])
        state = EnrichmentRetryState.objects.get(provider="OPENALEX")
        self.assertFalse(state.is_retryable)
        self.assertIsNone(state.next_retry_at)

    @patch("publications.providers.httpx.Client")
    def test_openalex_api_key_header_isolation_and_no_secret_exposure(self, mock_client_cls):
        from django.test import override_settings
        from publications.providers import CrossrefClient, OpenAlexClient

        secret_key = "test-openalex-secret-key-do-not-leak"
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # 1. With API key configured: Bearer header sent, mailto preserved, key NEVER leaked
        rate_resp = MagicMock(
            status_code=429,
            headers={"X-RateLimit-Reset": "3600", "X-RateLimit-Remaining": "0"},
        )
        rate_resp.json.return_value = {"reason": "daily_budget"}
        mock_client.get.return_value = rate_resp

        with override_settings(
            OPENALEX_API_KEY=secret_key,
            OPENALEX_MAILTO="faculty@ddu.ac.in",
        ), self.assertLogs("publications.providers", level="INFO") as prov_logs:
            oa_headers = OpenAlexClient()._headers()
            cr_headers = CrossrefClient()._headers()
            self.assertEqual(oa_headers.get("Authorization"), f"Bearer {secret_key}")
            self.assertIn("mailto:faculty@ddu.ac.in", oa_headers["User-Agent"])
            self.assertNotIn("Authorization", cr_headers)

            res = self.client.post(
                "/api/v1/discovery/enrich/",
                {"records": [{"title": "API Key Isolation Paper", "authors": ["Alice Patel"]}]},
                format="json",
            )
            self.assertEqual(res.status_code, 200)

        joined_logs = "\n".join(prov_logs.output)
        self.assertNotIn(secret_key, joined_logs)
        self.assertNotIn(secret_key, str(res.data))
        self.assertIn("auth_enabled=true", joined_logs)
        self.assertIn("rate_limit_reason=DAILY_BUDGET_EXHAUSTED", joined_logs)
        self.assertIn("rate_limit_remaining=0", joined_logs)
        self.assertIn("reset_seconds=3600.0", joined_logs)

        # Verify request-scoped HTTP client reuse sends Authorization to OpenAlex ONLY
        oa_client_calls = [
            c
            for c in mock_client_cls.call_args_list
            if "Authorization" in (c.kwargs.get("headers") or {})
        ]
        cr_client_calls = [
            c
            for c in mock_client_cls.call_args_list
            if "Authorization" not in (c.kwargs.get("headers") or {})
        ]
        self.assertEqual(len(oa_client_calls), 1)
        self.assertEqual(len(cr_client_calls), 1)

        # 2. Without API key: no Authorization header, mailto still sent, auth_enabled=false
        with override_settings(
            OPENALEX_API_KEY="",
            OPENALEX_MAILTO="faculty@ddu.ac.in",
        ), self.assertLogs("publications.providers", level="INFO") as no_key_logs:
            oa_headers_no_key = OpenAlexClient()._headers()
            self.assertNotIn("Authorization", oa_headers_no_key)
            self.assertIn("mailto:faculty@ddu.ac.in", oa_headers_no_key["User-Agent"])
            OpenAlexClient().search(query="No Key Search")
        self.assertIn("auth_enabled=false", "\n".join(no_key_logs.output))

    @patch("publications.providers.httpx.Client")
    def test_terminal_outcomes_clear_stale_cooldown_and_retryable_preserve_it(self, mock_client_cls):
        from datetime import timedelta
        from django.utils import timezone
        from publications.discovery import (
            _attach_retry_tokens,
            _record_retry_fingerprint,
            _sync_initial_retry_states,
        )
        from publications.models import EnrichmentRetryState

        future_dt = timezone.now() + timedelta(seconds=34000)
        rec = {"title": "Stale Cooldown Clear Paper", "authors": ["Alice Patel"]}
        fp = _record_retry_fingerprint(rec)

        # 1. Initial SUCCESS, EMPTY, PERMANENT_ERROR all clear stale future next_retry_at
        for outcome in ("SUCCESS", "EMPTY", "PERMANENT_ERROR"):
            EnrichmentRetryState.objects.update_or_create(
                record_fingerprint=fp,
                provider="OPENALEX",
                defaults={
                    "retry_count": 0,
                    "last_outcome": "RATE_LIMITED",
                    "is_retryable": True,
                    "in_progress": False,
                    "next_retry_at": future_dt,
                    "cooldown_reason": "DAILY_BUDGET_EXHAUSTED",
                },
            )
            synced = _sync_initial_retry_states(
                [{"provider": "OPENALEX", "outcome": outcome, "retryable": False}],
                record=rec,
            )
            state = EnrichmentRetryState.objects.get(record_fingerprint=fp, provider="OPENALEX")
            self.assertIsNone(state.next_retry_at)
            self.assertEqual(state.cooldown_reason, "")
            self.assertFalse(state.is_retryable)
            self.assertIsNone(synced[0]["next_retry_at"])
            self.assertEqual(synced[0]["cooldown_remaining_seconds"], 0.0)

        # 2. Initial RATE_LIMITED, TIMEOUT, TRANSIENT_ERROR preserve existing longer cooldown
        for outcome in ("RATE_LIMITED", "TIMEOUT", "TRANSIENT_ERROR"):
            EnrichmentRetryState.objects.update_or_create(
                record_fingerprint=fp,
                provider="OPENALEX",
                defaults={
                    "retry_count": 0,
                    "last_outcome": "RATE_LIMITED",
                    "is_retryable": True,
                    "in_progress": False,
                    "next_retry_at": future_dt,
                    "cooldown_reason": "DAILY_BUDGET_EXHAUSTED",
                },
            )
            _sync_initial_retry_states(
                [
                    {
                        "provider": "OPENALEX",
                        "outcome": outcome,
                        "retryable": True,
                        "retry_after_seconds": 10.0 if outcome == "RATE_LIMITED" else None,
                    }
                ],
                record=rec,
            )
            state = EnrichmentRetryState.objects.get(record_fingerprint=fp, provider="OPENALEX")
            self.assertIsNotNone(state.next_retry_at)
            self.assertGreaterEqual(state.next_retry_at, future_dt)

        # 3. Explicit retry SUCCESS, EMPTY, PERMANENT_ERROR clear next_retry_at
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        success_resp = MagicMock(status_code=200, headers={})
        success_resp.json.return_value = {
            "results": [
                {
                    "id": "https://openalex.org/Wclr",
                    "title": "Stale Cooldown Clear Paper",
                    "doi": "https://doi.org/10.1000/clr-1",
                    "publication_year": 2024,
                    "authorships": [{"author": {"display_name": "Alice Patel"}}],
                }
            ]
        }
        empty_resp = MagicMock(status_code=200, headers={})
        empty_resp.json.return_value = {"results": []}
        perm_resp = MagicMock(status_code=400, headers={})

        for label, resp in (("SUCCESS", success_resp), ("EMPTY", empty_resp), ("PERMANENT_ERROR", perm_resp)):
            EnrichmentRetryState.objects.update_or_create(
                record_fingerprint=fp,
                provider="OPENALEX",
                defaults={
                    "retry_count": 0,
                    "last_outcome": "TRANSIENT_ERROR",
                    "is_retryable": True,
                    "in_progress": False,
                    "next_retry_at": timezone.now() - timedelta(seconds=1),
                    "cooldown_reason": "TRANSIENT_BACKOFF",
                },
            )
            tok = _attach_retry_tokens(
                [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
                record=rec,
                next_attempt=1,
            )[0]["retry_token"]
            mock_client.get.return_value = resp
            res = self.client.post(
                "/api/v1/discovery/enrich/retry/",
                {"record": rec, "providers": ["OPENALEX"], "retry_token": tok},
                format="json",
            )
            self.assertEqual(res.status_code, 200)
            state = EnrichmentRetryState.objects.get(record_fingerprint=fp, provider="OPENALEX")
            self.assertEqual(state.last_outcome, label)
            self.assertIsNone(state.next_retry_at)
            self.assertEqual(state.cooldown_reason, "")
            self.assertFalse(state.is_retryable)
            self.assertIsNone(res.data["provider_results"][0]["next_retry_at"])
            self.assertEqual(res.data["provider_results"][0]["cooldown_remaining_seconds"], 0.0)

        # 4. Explicit retry RATE_LIMITED (with longer Retry-After), TIMEOUT, and TRANSIENT_ERROR
        #    must preserve/extend the cooldown and reflect it in both DB state and API response.
        rl_resp = MagicMock(status_code=429, headers={"Retry-After": "120"})
        rl_resp.json.return_value = {"reason": "requests_per_second"}
        timeout_side_effect = httpx.ReadTimeout("timed out")
        transient_resp = MagicMock(status_code=503, headers={})

        for label, effect in (
            ("RATE_LIMITED", rl_resp),
            ("TIMEOUT", timeout_side_effect),
            ("TRANSIENT_ERROR", transient_resp),
        ):
            EnrichmentRetryState.objects.update_or_create(
                record_fingerprint=fp,
                provider="OPENALEX",
                defaults={
                    "retry_count": 0,
                    "last_outcome": "TRANSIENT_ERROR",
                    "is_retryable": True,
                    "in_progress": False,
                    "next_retry_at": timezone.now() - timedelta(seconds=1),
                    "cooldown_reason": "TRANSIENT_BACKOFF",
                },
            )
            tok = _attach_retry_tokens(
                [{"provider": "OPENALEX", "outcome": "TRANSIENT_ERROR", "retryable": True}],
                record=rec,
                next_attempt=1,
            )[0]["retry_token"]
            if isinstance(effect, Exception):
                mock_client.get.side_effect = effect
            else:
                mock_client.get.side_effect = None
                mock_client.get.return_value = effect

            before_call = timezone.now()
            res = self.client.post(
                "/api/v1/discovery/enrich/retry/",
                {"record": rec, "providers": ["OPENALEX"], "retry_token": tok},
                format="json",
            )
            self.assertEqual(res.status_code, 200)
            state = EnrichmentRetryState.objects.get(record_fingerprint=fp, provider="OPENALEX")
            self.assertEqual(state.last_outcome, label)
            self.assertTrue(state.is_retryable)
            self.assertIsNotNone(state.next_retry_at)
            # OpenAlex attempt-1 base cooldown is 4s; RATE_LIMITED with Retry-After=120 extends to >=120s
            min_expected = 115.0 if label == "RATE_LIMITED" else 3.5
            self.assertGreaterEqual(
                (state.next_retry_at - before_call).total_seconds(), min_expected
            )
            pr = res.data["provider_results"][0]
            self.assertEqual(pr["outcome"], label)
            self.assertTrue(pr["retryable"])
            self.assertIsNotNone(pr["next_retry_at"])
            self.assertGreaterEqual(pr["cooldown_remaining_seconds"], min_expected)
            self.assertIsNotNone(pr["retry_token"])

    @patch("publications.providers.httpx.Client")
    def test_fifth_retry_rate_limited_clears_cooldown_and_disables_retry(self, mock_client_cls):
        from datetime import timedelta
        from django.utils import timezone
        from publications.discovery import _attach_retry_tokens, _record_retry_fingerprint
        from publications.models import EnrichmentRetryState

        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        rl_resp = MagicMock(status_code=429, headers={"Retry-After": "120"})
        rl_resp.json.return_value = {"reason": "requests_per_second"}
        mock_client.get.return_value = rl_resp
        mock_client_cls.return_value = mock_client

        rec = {"title": "Fifth Retry Rate Limited Paper", "authors": ["Alice Patel"]}
        fp = _record_retry_fingerprint(rec)
        EnrichmentRetryState.objects.create(
            record_fingerprint=fp,
            provider="OPENALEX",
            retry_count=4,
            last_outcome="RATE_LIMITED",
            is_retryable=True,
            in_progress=False,
            next_retry_at=timezone.now() - timedelta(seconds=1),
            cooldown_reason="RATE_LIMITED_PER_SECOND",
        )
        tok5 = _attach_retry_tokens(
            [{"provider": "OPENALEX", "outcome": "RATE_LIMITED", "retryable": True}],
            record=rec,
            next_attempt=5,
        )[0]["retry_token"]

        res = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": rec, "providers": ["OPENALEX"], "attempt": 5, "retry_token": tok5},
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        state = EnrichmentRetryState.objects.get(record_fingerprint=fp, provider="OPENALEX")
        self.assertEqual(state.retry_count, 5)
        self.assertEqual(state.last_outcome, "RATE_LIMITED")
        self.assertFalse(state.is_retryable)
        self.assertIsNone(state.next_retry_at)
        self.assertEqual(state.cooldown_reason, "")

        pr = res.data["provider_results"][0]
        self.assertEqual(pr["retry_count"], 5)
        self.assertEqual(pr["retries_remaining"], 0)
        self.assertFalse(pr["retryable"])
        self.assertIsNone(pr["next_retry_at"])
        self.assertEqual(pr["cooldown_remaining_seconds"], 0.0)
        self.assertEqual(pr["cooldown_reason"], "")
        self.assertIsNone(pr["retry_token"])

    def test_manual_publication_year_workflow_validation_and_provenance(self):
        base_rec = {
            "title": "Manual Year Verification Paper",
            "authors": ["Alice Patel"],
            "publication_year": None,
            "metadata_source": MetadataSource.GOOGLE_SCHOLAR,
        }

        # 1. Missing year is flagged as invalid in preview and blocked on import
        prev_missing = self.client.post(
            "/api/v1/discovery/preview/", {"records": [base_rec]}, format="json"
        )
        self.assertEqual(prev_missing.status_code, 200)
        self.assertTrue(
            any("publication_year" in e for e in prev_missing.data["items"][0]["errors"])
        )
        imp_missing = self.client.post(
            "/api/v1/discovery/import/",
            {"records": [base_rec], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(imp_missing.status_code, 200)
        self.assertEqual(imp_missing.data["created_publications"], 0)

        # 2. Invalid manual years remain blocked on backend even if frontend validation is bypassed
        for bad_year in (0, -2024, 2024.5, "abc", True, ""):
            bad_rec = {**base_rec, "publication_year": bad_year}
            imp_bad = self.client.post(
                "/api/v1/discovery/import/",
                {"records": [bad_rec], "author_positions": {"0": 1}},
                format="json",
            )
            self.assertEqual(imp_bad.status_code, 200)
            self.assertEqual(imp_bad.data["created_publications"], 0)
        self.assertEqual(Publication.objects.count(), 0)

        # 3. Valid manual year clears missing-year validation and imports with GOOGLE_SCHOLAR provenance
        valid_rec = {**base_rec, "publication_year": 2023}
        prev_valid = self.client.post(
            "/api/v1/discovery/preview/", {"records": [valid_rec]}, format="json"
        )
        self.assertEqual(prev_valid.status_code, 200)
        self.assertEqual(prev_valid.data["items"][0]["errors"], [])
        self.assertEqual(prev_valid.data["items"][0]["classification"], "NEW")

        imp_valid = self.client.post(
            "/api/v1/discovery/import/",
            {"records": [valid_rec], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(imp_valid.status_code, 200)
        self.assertEqual(imp_valid.data["created_publications"], 1)
        pub = Publication.objects.get()
        self.assertEqual(pub.publication_year, 2023)
        self.assertEqual(pub.metadata_source, MetadataSource.GOOGLE_SCHOLAR)

        # 4. Other missing required metadata (title) continues blocking import even with a valid year
        no_title_rec = {"title": "", "authors": ["Alice Patel"], "publication_year": 2023}
        imp_no_title = self.client.post(
            "/api/v1/discovery/import/",
            {"records": [no_title_rec], "author_positions": {"0": 1}},
            format="json",
        )
        self.assertEqual(imp_no_title.status_code, 200)
        self.assertEqual(imp_no_title.data["created_publications"], 0)
