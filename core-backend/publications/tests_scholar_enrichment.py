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

        # 1. Success (Crossref) + Empty (OpenAlex)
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
            _make_response(200, {"results": []}),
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
        self.assertIn("provider_requests=2 provider_success=1 provider_empty=1 provider_failures=0 http_429=0 timeouts=0", disc_joined)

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
        mock_client.get.side_effect = [empty_cr, empty_oa, empty_cr, empty_oa]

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
        # Exactly one httpx.Client per provider (2 total) created and closed across all 4 requests
        self.assertEqual(mock_client_cls.call_count, 2)
        self.assertEqual(mock_client.__enter__.call_count, 2)
        self.assertEqual(mock_client.__exit__.call_count, 2)
        self.assertEqual(mock_client.get.call_count, 4)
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
        from publications.discovery import _build_enrichment_query

        long_venue = (
            "Proceedings of the International Conference on Advanced Computing, "
            "Communication, Security, and Intelligent Systems, Vol. 12, Part 3."
        )
        query = _build_enrichment_query(
            {
                "title": "  ML &amp; NLP&#39;s {Role} in   Healthcare.\n",
                "authors": ["Alice Patel", "Bob Mehta", "Carol Shah"],
                "venue_name": f"  {long_venue}  ",
                "publication_year": 2025,
            }
        )
        self.assertIsNotNone(query)
        self.assertNotIn("&amp;", query)
        self.assertNotIn("&#39;", query)
        self.assertNotIn("{", query)
        self.assertNotIn("}", query)
        self.assertNotIn("\n", query)
        self.assertIn("ML & NLP's Role in Healthcare", query)
        self.assertIn("Alice Patel Bob Mehta", query)
        # Third author omitted to keep bibliographic query concise
        self.assertNotIn("Carol Shah", query)
        self.assertIn("2025", query)
        self.assertIn("Proceedings of the International Conference", query)
        self.assertLess(len(query), len(long_venue) + 80)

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
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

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
                "record": {"title": "Retry Single Provider Paper", "authors": ["Alice Patel"]},
                "providers": ["CROSSREF"],
                "index": 2,
                "attempt": 1,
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
        self.assertEqual(len(res_cr.data["suggestions"]), 1)

        # OpenAlex-only empty response -> EMPTY, retryable=False, Crossref not called
        oa_resp = MagicMock(status_code=200, headers={})
        oa_resp.json.return_value = {"results": []}
        mock_client.get.reset_mock()
        mock_client.get.return_value = oa_resp

        res_oa = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Retry Single Provider Paper", "authors": ["Alice Patel"]},
                "providers": ["OPENALEX"],
                "index": 2,
                "attempt": 1,
            },
            format="json",
        )
        self.assertEqual(res_oa.status_code, 200)
        self.assertEqual(mock_client.get.call_count, 1)
        self.assertIn("api.openalex.org", mock_client.get.call_args.args[0])
        self.assertEqual(res_oa.data["provider_results"][0]["provider"], "OPENALEX")
        self.assertEqual(res_oa.data["provider_results"][0]["outcome"], "EMPTY")
        self.assertFalse(res_oa.data["provider_results"][0]["retryable"])

    @patch("publications.providers.time.sleep")
    @patch("publications.providers.httpx.Client")
    def test_retry_after_short_waits_and_excessive_does_not_sleep(self, mock_client_cls, mock_sleep):
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        # Short Retry-After (1s) waits once and succeeds
        rate_resp_short = MagicMock(status_code=429, headers={"Retry-After": "1"})
        ok_resp = MagicMock(status_code=200, headers={})
        ok_resp.json.return_value = {"results": []}
        mock_client.get.side_effect = [rate_resp_short, ok_resp]

        res_short = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Short Retry After Paper", "authors": ["Alice Patel"]},
                "providers": ["OPENALEX"],
                "attempt": 1,
            },
            format="json",
        )
        self.assertEqual(res_short.status_code, 200)
        mock_sleep.assert_called_once_with(1.0)
        self.assertEqual(mock_client.get.call_count, 2)
        pr = res_short.data["provider_results"][0]
        self.assertEqual(pr["outcome"], "EMPTY")
        self.assertEqual(pr["retry_after_action"], "waited")
        self.assertFalse(pr["retry_deferred"])

        # Excessive Retry-After (120s) must NOT sleep and returns RATE_LIMITED + retry_deferred=True
        mock_sleep.reset_mock()
        mock_client.get.reset_mock()
        mock_client.get.side_effect = [MagicMock(status_code=429, headers={"Retry-After": "120"})]

        res_long = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Long Retry After Paper", "authors": ["Alice Patel"]},
                "providers": ["OPENALEX"],
                "attempt": 1,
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
        mock_client = MagicMock()
        mock_client.__enter__.return_value = mock_client
        mock_client.__exit__.return_value = False
        mock_client_cls.return_value = mock_client

        mock_client.get.side_effect = [
            httpx.ReadTimeout("timed out"),
            MagicMock(status_code=400, headers={}),
        ]
        res = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Outcome Flags Paper", "authors": ["Alice Patel"]},
                "providers": ["CROSSREF", "OPENALEX"],
                "attempt": 1,
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        by_prov = {r["provider"]: r for r in res.data["provider_results"]}
        self.assertEqual(by_prov["CROSSREF"]["outcome"], "TIMEOUT")
        self.assertTrue(by_prov["CROSSREF"]["retryable"])
        self.assertEqual(by_prov["OPENALEX"]["outcome"], "PERMANENT_ERROR")
        self.assertFalse(by_prov["OPENALEX"]["retryable"])

    def test_retry_validation_and_permissions(self):
        # Unsupported provider rejected
        r_bad_prov = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Test Paper"}, "providers": ["GOOGLE_SCHOLAR"]},
            format="json",
        )
        self.assertEqual(r_bad_prov.status_code, 400)

        # Arbitrary URL / header field rejected
        r_extra = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {
                "record": {"title": "Test Paper"},
                "providers": ["OPENALEX"],
                "url": "https://evil.example.com",
            },
            format="json",
        )
        self.assertEqual(r_extra.status_code, 400)

        # Attempt > 2 rejected
        r_attempt = self.client.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Test Paper"}, "providers": ["OPENALEX"], "attempt": 3},
            format="json",
        )
        self.assertEqual(r_attempt.status_code, 400)

        # Unauthenticated rejected
        anon = APIClient()
        r_anon = anon.post(
            "/api/v1/discovery/enrich/retry/",
            {"record": {"title": "Test Paper"}, "providers": ["OPENALEX"]},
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
            {"record": {"title": "Test Paper"}, "providers": ["OPENALEX"]},
            format="json",
        )
        self.assertEqual(r_admin.status_code, 403)
