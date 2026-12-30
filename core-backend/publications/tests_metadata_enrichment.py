"""Tests for abstract enrichment across discovery/manual workflows and on-demand Find Missing Metadata."""

from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .discovery import enrich_scholar_records, parse_bibtex_entries, parse_structured_records
from .embedding_client import EXPECTED_EMBEDDING_DIMENSIONS, EmbeddingClientError
from .embedding_text import build_publication_embedding_text, compute_content_hash
from .models import (
    ApprovalStatus,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
    VenueType,
)
from .providers import CrossrefClient, OpenAlexClient, _reconstruct_openalex_abstract
from .services import normalize_abstract_text

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _vec(seed: float = 0.02) -> list[float]:
    return [seed] * EXPECTED_EMBEDDING_DIMENSIONS


def _fake_embed(texts: list[str], **kwargs) -> dict:
    return {
        "model": kwargs.get("expected_model") or MODEL_NAME,
        "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
        "embeddings": [_vec(0.05 + 0.01 * i) for i in range(len(texts))],
    }


class AbstractExtractionAndNormalizationTests(TestCase):
    def test_normalize_abstract_text_handles_jats_entities_and_edge_cases(self):
        raw_jats = (
            "<jats:title>Abstract</jats:title>"
            "<jats:p>We study <jats:italic>graph &amp; neural</jats:italic> models "
            "for\u00a0NLP&#x2019;s hardest tasks.</jats:p>"
        )
        cleaned = normalize_abstract_text(raw_jats)
        self.assertEqual(cleaned, "We study graph & neural models for NLP’s hardest tasks.")

        # Double-encoded JATS markup + script/style blocks + unclosed tag
        dirty = (
            "&lt;jats:p&gt;Abstract: Clean body text.&lt;/jats:p&gt;"
            "<script>alert(1)</script><style>.x{color:red}</style><jats:p unclosed"
        )
        self.assertEqual(normalize_abstract_text(dirty), "Clean body text.")

        # Preserve legitimate phrase starting with "Abstract " (no colon/dash)
        self.assertEqual(
            normalize_abstract_text("Abstract algebra underpins modern cryptography."),
            "Abstract algebra underpins modern cryptography.",
        )

        # Missing / empty / markup-only / punctuation-only / non-string -> None
        for bad in (None, "", "   ", "<jats:p></jats:p>", "Abstract:", " ... --- ", 123, ["a"]):
            self.assertIsNone(normalize_abstract_text(bad))

    def test_scholar_bibtex_and_structured_json_abstract_extraction(self):
        bibtex = """
        @article{patel2025,
          title={Neural Parsing for Gujarati},
          author={Alice Patel and Bob Shah},
          journal={IEEE Access},
          year={2025},
          abstract={{<jats:p>Abstract: We propose a &amp; fast parser.</jats:p>}}
        }
        @inproceedings{patel2024,
          title={No Abstract Entry},
          author={Alice Patel},
          booktitle={COMS2},
          year={2024}
        }
        """
        items = parse_bibtex_entries(bibtex)
        self.assertEqual(len(items), 2)
        self.assertTrue(items[0]["valid"])
        self.assertEqual(items[0]["record"]["abstract"], "We propose a & fast parser.")
        self.assertTrue(items[1]["valid"])
        self.assertIsNone(items[1]["record"]["abstract"])

        structured = parse_structured_records(
            [
                {
                    "title": "Structured With Abstract",
                    "publication_year": 2025,
                    "authors": ["Alice Patel"],
                    "abstract": "  <p>Clean &amp; readable abstract.</p>  ",
                },
                {
                    "title": "Structured Null Abstract",
                    "publication_year": 2025,
                    "authors": ["Alice Patel"],
                    "abstract": None,
                },
                {
                    "title": "Structured Malformed Abstract",
                    "publication_year": 2025,
                    "authors": ["Alice Patel"],
                    "abstract": {"nested": "bad"},
                },
            ]
        )
        self.assertEqual(structured[0]["record"]["abstract"], "Clean & readable abstract.")
        self.assertIsNone(structured[1]["record"]["abstract"])
        self.assertIsNone(structured[2]["record"]["abstract"])

    def test_crossref_and_openalex_abstract_extraction(self):
        cr_client = CrossrefClient()
        cr_item = cr_client._normalize_item(
            {
                "title": ["Crossref Paper"],
                "DOI": "10.1000/cr.1",
                "abstract": "<jats:p>CrossRef <jats:bold>abstract</jats:bold> &amp; details.</jats:p>",
                "published-print": {"date-parts": [[2025, 3, 12]]},
                "author": [{"given": "Alice", "family": "Patel"}],
            }
        )
        self.assertEqual(cr_item["abstract"], "CrossRef abstract & details.")

        # OpenAlex inverted index reconstruction preserving word order and rejecting bool/negative/malformed
        oa_client = OpenAlexClient()
        oa_item = oa_client._normalize_item(
            {
                "id": "https://openalex.org/W1",
                "title": "OpenAlex Paper",
                "publication_year": 2025,
                "abstract_inverted_index": {
                    "Neural": [0, True],
                    "networks": [1, 4],
                    "improve": [2],
                    "neural": [3],
                    "BAD": [-1, "x", False],
                    "   ": [5],
                },
                "authorships": [{"author": {"display_name": "Alice Patel"}}],
            }
        )
        self.assertEqual(oa_item["abstract"], "Neural networks improve neural networks")

        for malformed in (None, [], {}, {"word": "not-a-list"}, {"word": [-5, True, False]}):
            self.assertIsNone(_reconstruct_openalex_abstract(malformed))


class ScholarEnrichmentAbstractWorkflowTests(TestCase):
    @patch("publications.discovery.search_enrichment_candidates")
    def test_scholar_enrichment_discovers_abstract_keywords_venue_type_and_date(self, mock_search):
        mock_search.return_value = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Scholar Abstract Recovery",
                    "doi": "10.1000/abs-rec",
                    "abstract": "Recovered abstract text from OpenAlex.",
                    "publication_year": 2025,
                    "publication_date": "2025-05-01",
                    "venue_name": "Override Venue Ignored",
                    "venue_type": VenueType.JOURNAL,
                    "publisher": "IEEE",
                    "keywords": ["NLP", "Transformers"],
                    "paper_url": "https://example.org/abs-rec",
                    "source_url": "https://openalex.org/W999",
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False}
            ],
        }
        parsed = parse_structured_records(
            [
                {
                    "title": "Scholar Abstract Recovery",
                    "doi": "10.1000/abs-rec",
                    "publication_year": 2025,
                    "venue_name": "Keep Existing Venue",
                    "authors": ["Alice Patel"],
                }
            ]
        )
        res = enrich_scholar_records(parsed)
        item = res["items"][0]
        self.assertEqual(item["status"], "SUGGESTIONS_FOUND")
        fillable = item["suggestions"][0]["fillable_fields"]
        self.assertEqual(fillable["abstract"], "Recovered abstract text from OpenAlex.")
        self.assertEqual(fillable["keywords"], ["NLP", "Transformers"])
        self.assertEqual(fillable["venue_type"], VenueType.JOURNAL)
        self.assertEqual(fillable["publication_date"], "2025-05-01")
        self.assertNotIn("venue_name", fillable)
        self.assertEqual(
            item["suggestions"][0]["candidate"]["abstract"],
            "Recovered abstract text from OpenAlex.",
        )


@override_settings(EMBEDDING_MODEL=MODEL_NAME, EMBEDDING_DIMENSIONS=EXPECTED_EMBEDDING_DIMENSIONS)
class OnDemandEnrichmentAndManualSubmitTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="ode.super@ddu.ac.in", password="StrongPassword123!", role=UserRole.SUPER_ADMIN
        )
        self.ce_admin = User.objects.create_user(
            email="ode.ceadmin@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.it_admin = User.objects.create_user(
            email="ode.itadmin@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_it,
        )
        self.u_fac = User.objects.create_user(
            email="ode.fac@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_other = User.objects.create_user(
            email="ode.other@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_inactive = User.objects.create_user(
            email="ode.inact@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )

        self.fac = FacultyProfile.objects.create(
            user=self.u_fac, department=self.dept_ce, full_name="Alice Patel", designation="Professor"
        )
        self.fac_other = FacultyProfile.objects.create(
            user=self.u_other, department=self.dept_ce, full_name="Bob Shah", designation="Professor"
        )
        self.fac_inactive = FacultyProfile.objects.create(
            user=self.u_inactive,
            department=self.dept_ce,
            full_name="Inactive Fac",
            designation="Professor",
            is_active=False,
        )

        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed),
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.pub = Publication.objects.create(
                title="Adaptive Retrieval for Academic Archives",
                doi="10.1000/ode.1",
                abstract=None,
                publication_year=2025,
                venue_name="Keep This Venue",
                publisher=None,
                keywords=[],
                metadata_source=MetadataSource.GOOGLE_SCHOLAR,
            )
            self.link_fac = PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=self.fac,
                author_name="Alice Patel",
                author_position=1,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )
            PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=self.fac_inactive,
                author_name="Inactive Fac",
                author_position=2,
                approval_status=ApprovalStatus.PENDING,
                is_removed=False,
            )

        self.client = APIClient()

    def test_authorization_matrix_for_enrich_missing(self):
        url = f"/api/v1/publications/{self.pub.id}/enrich-missing/"

        # Unauthenticated -> 401
        self.assertEqual(self.client.post(url, format="json").status_code, 401)

        # Unassociated faculty, inactive profile, and other-dept admin -> 403
        for denied in (self.u_other, self.u_inactive, self.it_admin):
            self.client.force_authenticate(user=denied)
            with patch("publications.metadata_enrichment.search_enrichment_candidates") as mock_s:
                res = self.client.post(url, format="json")
            self.assertEqual(res.status_code, 403, f"Expected 403 for {denied.email}")
            mock_s.assert_not_called()

        # Authorized roles -> 200 (mock empty providers so test is deterministic)
        empty_res = {
            "search_mode": "doi",
            "candidates": [],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.CROSSREF, "outcome": "EMPTY", "retryable": False},
                {"provider": MetadataSource.OPENALEX, "outcome": "EMPTY", "retryable": False},
            ],
        }
        for allowed in (self.u_fac, self.ce_admin, self.super_admin):
            self.client.force_authenticate(user=allowed)
            with patch(
                "publications.metadata_enrichment.search_enrichment_candidates",
                return_value=empty_res,
            ):
                res = self.client.post(url, format="json")
            self.assertEqual(res.status_code, 200, f"Expected 200 for {allowed.email}")

    def test_complementary_merge_preserves_existing_and_provenance_and_syncs_embedding(self):
        url = f"/api/v1/publications/{self.pub.id}/enrich-missing/"
        emb = PublicationEmbedding.objects.get(publication=self.pub)
        initial_hash = emb.content_hash

        # Crossref provides publisher + paper_url + source_url (no abstract);
        # OpenAlex provides abstract + keywords + venue_type + publication_date.
        mock_provider_res = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Adaptive Retrieval for Academic Archives",
                    "doi": "10.1000/ode.1",
                    "abstract": None,
                    "publication_year": 2025,
                    "venue_name": "Keep This Venue",
                    "publisher": "IEEE",
                    "paper_url": "https://ieeexplore.ieee.org/document/999",
                    "source_url": "https://api.crossref.org/works/10.1000%2Fode.1",
                    "keywords": [],
                    "metadata_source": MetadataSource.CROSSREF,
                    "authors": [{"author_name": "Alice Patel"}],
                },
                {
                    "title": "Adaptive Retrieval for Academic Archives",
                    "doi": "10.1000/ode.1",
                    "abstract": "Detailed abstract reconstructed from OpenAlex.",
                    "publication_year": 2025,
                    "publication_date": "2025-06-15",
                    "venue_name": "Keep This Venue",
                    "venue_type": VenueType.JOURNAL,
                    "publisher": "OpenAlex Publisher Ignored",
                    "keywords": ["Retrieval", "Embeddings"],
                    "paper_url": "https://openalex.org/paper",
                    "source_url": "https://openalex.org/W555",
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                },
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.CROSSREF, "outcome": "SUCCESS", "retryable": False},
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False},
            ],
        }

        self.client.force_authenticate(user=self.u_fac)
        with (
            patch(
                "publications.metadata_enrichment.search_enrichment_candidates",
                return_value=mock_provider_res,
            ),
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.post(url, format="json")

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["status"], "UPDATED")
        self.assertTrue(res.data["embedding_sync_triggered"])
        self.assertEqual(mock_gen.call_count, 1)

        self.pub.refresh_from_db()
        # Preserved existing fields & provenance
        self.assertEqual(self.pub.venue_name, "Keep This Venue")
        self.assertEqual(self.pub.metadata_source, MetadataSource.GOOGLE_SCHOLAR)
        self.assertEqual(self.pub.last_updated_by_id, self.u_fac.id)
        # Newly filled complementary fields
        self.assertEqual(self.pub.abstract, "Detailed abstract reconstructed from OpenAlex.")
        self.assertEqual(self.pub.publisher, "IEEE")
        self.assertEqual(self.pub.keywords, ["Retrieval", "Embeddings"])
        self.assertEqual(self.pub.venue_type, VenueType.JOURNAL)
        self.assertEqual(str(self.pub.publication_date), "2025-06-15")
        self.assertEqual(res.data["field_sources"]["abstract"], MetadataSource.OPENALEX)
        self.assertEqual(res.data["field_sources"]["publisher"], MetadataSource.CROSSREF)
        self.assertIn("venue_name", res.data["preserved_fields"])
        self.assertIn("doi", res.data["preserved_fields"])

        # No duplicate publications or associations created; approval states preserved
        self.assertEqual(Publication.objects.count(), 1)
        self.assertEqual(PublicationAuthor.objects.filter(publication=self.pub).count(), 2)
        self.link_fac.refresh_from_db()
        self.assertEqual(self.link_fac.approval_status, ApprovalStatus.APPROVED)

        # Embedding updated and hash matches new canonical text
        emb.refresh_from_db()
        self.assertNotEqual(emb.content_hash, initial_hash)
        self.assertEqual(
            emb.content_hash,
            compute_content_hash(build_publication_embedding_text(self.pub)),
        )

        # Idempotent repeat call -> NO_MISSING_FIELDS, zero external HTTP or embedding calls
        with (
            patch("publications.metadata_enrichment.search_enrichment_candidates") as mock_s,
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed) as mock_gen2,
            self.captureOnCommitCallbacks(execute=True),
        ):
            res2 = self.client.post(url, format="json")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.data["status"], "NO_MISSING_FIELDS")
        mock_s.assert_not_called()
        mock_gen2.assert_not_called()

    def test_discrepant_exact_doi_match_returns_review_candidate_and_supports_selective_approval(self):
        url = f"/api/v1/publications/{self.pub.id}/enrich-missing/"
        self.client.force_authenticate(user=self.u_fac)
        discrepant = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Adaptive Retrieval for Academic Archives",
                    "doi": "10.1000/ode.1",
                    "abstract": "Recovered abstract with venue conflict.",
                    "publication_date": "2025-07-01",
                    "publication_year": 2025,
                    "venue_name": "Completely Different Venue",
                    "metadata_source": MetadataSource.CROSSREF,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.CROSSREF, "outcome": "SUCCESS", "retryable": False},
                {"provider": MetadataSource.OPENALEX, "outcome": "EMPTY", "retryable": False},
            ],
        }
        with patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value=discrepant,
        ):
            res = self.client.post(url, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["status"], "AMBIGUOUS")
        self.pub.refresh_from_db()
        self.assertIsNone(self.pub.abstract)
        self.assertIsNone(self.pub.publication_date)

        # Returns review candidate with fillable fields and discrepancy flag
        self.assertEqual(len(res.data["review_candidates"]), 1)
        rc = res.data["review_candidates"][0]
        self.assertEqual(rc["provider"], MetadataSource.CROSSREF)
        self.assertEqual(rc["discrepancies"], ["VENUE_CONFLICT"])
        self.assertEqual(rc["fillable_fields"]["abstract"], "Recovered abstract with venue conflict.")
        self.assertEqual(rc["fillable_fields"]["publication_date"], "2025-07-01")
        self.assertNotIn("venue_name", rc["fillable_fields"])

        # Unauthorized faculty cannot approve fields -> 403
        self.client.force_authenticate(user=self.u_other)
        self.assertEqual(
            self.client.post(
                url,
                {"approved_fields": {"abstract": "Hijack"}, "provider": "CROSSREF"},
                format="json",
            ).status_code,
            403,
        )

        # Disallowed/protected field rejected -> 400
        self.client.force_authenticate(user=self.u_fac)
        self.assertEqual(
            self.client.post(
                url,
                {"approved_fields": {"metadata_source": "CROSSREF"}, "provider": "CROSSREF"},
                format="json",
            ).status_code,
            400,
        )

        # User approves ONLY abstract (skips publication_date); existing venue_name never overwritten;
        # embedding syncs automatically; original GOOGLE_SCHOLAR provenance preserved!
        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            approve_res = self.client.post(
                url,
                {
                    "approved_fields": {
                        "abstract": "Recovered abstract with venue conflict.",
                        "venue_name": "Attempted Overwrite Ignored",
                    },
                    "provider": "CROSSREF",
                },
                format="json",
            )
        self.assertEqual(approve_res.status_code, 200)
        self.assertEqual(approve_res.data["status"], "UPDATED")
        self.assertEqual(approve_res.data["updated_fields"], ["abstract"])
        self.assertEqual(approve_res.data["field_sources"]["abstract"], MetadataSource.CROSSREF)
        self.assertTrue(approve_res.data["embedding_sync_triggered"])
        self.assertEqual(mock_gen.call_count, 1)

        self.pub.refresh_from_db()
        self.assertEqual(self.pub.abstract, "Recovered abstract with venue conflict.")
        self.assertIsNone(self.pub.publication_date)
        self.assertEqual(self.pub.venue_name, "Keep This Venue")
        self.assertEqual(self.pub.metadata_source, MetadataSource.GOOGLE_SCHOLAR)
        emb = PublicationEmbedding.objects.get(publication=self.pub)
        self.assertEqual(
            emb.content_hash,
            compute_content_hash(build_publication_embedding_text(self.pub)),
        )

    def test_ambiguous_and_partial_failure_handling(self):
        # Create publication without DOI so fuzzy title candidates are evaluated
        no_doi_pub = Publication.objects.create(
            title="Deep Learning Intrusion Detection",
            publication_year=2024,
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(
            publication=no_doi_pub,
            faculty=self.fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        url = f"/api/v1/publications/{no_doi_pub.id}/enrich-missing/"
        self.client.force_authenticate(user=self.u_fac)

        # Fuzzy / low-confidence match must NOT auto-update
        fuzzy_res = {
            "search_mode": "query",
            "candidates": [
                {
                    "title": "Deep Learning Intrusion Detection Systems",
                    "doi": "10.1000/fuzzy.1",
                    "abstract": "Should not auto-apply.",
                    "publication_year": 2024,
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Different Author"}],
                }
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False},
                {"provider": MetadataSource.CROSSREF, "outcome": "EMPTY", "retryable": False},
            ],
        }
        with patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value=fuzzy_res,
        ):
            res = self.client.post(url, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["status"], "AMBIGUOUS")
        self.assertIn("abstract", res.data["skipped_ambiguous_fields"])
        no_doi_pub.refresh_from_db()
        self.assertIsNone(no_doi_pub.abstract)

        # Partial failure: Crossref times out, OpenAlex returns confident match -> still fills abstract!
        partial_res = {
            "search_mode": "query",
            "candidates": [
                {
                    "title": "Deep Learning Intrusion Detection",
                    "doi": "10.1000/good.1",
                    "abstract": "Abstract from surviving provider.",
                    "publication_year": 2024,
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [{"provider": MetadataSource.CROSSREF, "message": "Crossref request timed out."}],
            "provider_results": [
                {"provider": MetadataSource.CROSSREF, "outcome": "TIMEOUT", "retryable": True, "message": "Crossref request timed out."},
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False},
            ],
        }
        with patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            return_value=partial_res,
        ):
            res2 = self.client.post(url, format="json")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.data["status"], "UPDATED")
        self.assertEqual(len(res2.data["unavailable_providers"]), 1)
        self.assertEqual(res2.data["unavailable_providers"][0]["provider"], MetadataSource.CROSSREF)
        no_doi_pub.refresh_from_db()
        self.assertEqual(no_doi_pub.abstract, "Abstract from surviving provider.")

    def test_manual_submit_attempts_abstract_enrichment_and_skips_when_present(self):
        self.client.force_authenticate(user=self.u_fac)

        # Case 1: missing abstract -> enriches from OpenAlex, keeps MANUAL provenance
        oa_match = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Manual Paper Missing Abstract",
                    "doi": "10.1000/man.abs.1",
                    "abstract": "Auto-discovered abstract after manual submit.",
                    "publication_year": 2025,
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.CROSSREF, "outcome": "EMPTY", "retryable": False},
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False},
            ],
        }
        with (
            patch(
                "publications.metadata_enrichment.search_enrichment_candidates",
                return_value=oa_match,
            ) as mock_s,
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed),
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.post(
                "/api/v1/publications/manual-submit/",
                {
                    "title": "Manual Paper Missing Abstract",
                    "doi": "10.1000/man.abs.1",
                    "publication_year": 2025,
                    "authors": [
                        {
                            "author_name": "Alice Patel",
                            "author_position": 1,
                            "faculty_profile_id": str(self.fac.id),
                        }
                    ],
                },
                format="json",
            )
        self.assertEqual(res.status_code, 201)
        self.assertEqual(mock_s.call_count, 1)
        self.assertEqual(
            res.data["publication"]["abstract"],
            "Auto-discovered abstract after manual submit.",
        )
        self.assertEqual(res.data["publication"]["metadata_source"], MetadataSource.MANUAL)
        self.assertEqual(res.data["abstract_enrichment"]["status"], "UPDATED")

        # Case 2: manual abstract provided -> zero provider calls, preserved
        with patch("publications.metadata_enrichment.search_enrichment_candidates") as mock_s2:
            res2 = self.client.post(
                "/api/v1/publications/manual-submit/",
                {
                    "title": "Manual Paper With Abstract",
                    "abstract": "Manually authored abstract.",
                    "publication_year": 2025,
                    "authors": [
                        {
                            "author_name": "Alice Patel",
                            "author_position": 1,
                            "faculty_profile_id": str(self.fac.id),
                        }
                    ],
                },
                format="json",
            )
        self.assertEqual(res2.status_code, 201)
        mock_s2.assert_not_called()
        self.assertEqual(res2.data["publication"]["abstract"], "Manually authored abstract.")

        # Case 3: provider failure does NOT fail manual submission
        with patch(
            "publications.metadata_enrichment.search_enrichment_candidates",
            side_effect=RuntimeError("boom"),
        ):
            res3 = self.client.post(
                "/api/v1/publications/manual-submit/",
                {
                    "title": "Manual Paper Provider Outage",
                    "publication_year": 2025,
                    "authors": [
                        {
                            "author_name": "Alice Patel",
                            "author_position": 1,
                            "faculty_profile_id": str(self.fac.id),
                        }
                    ],
                },
                format="json",
            )
        self.assertEqual(res3.status_code, 201)
        self.assertEqual(res3.data["abstract_enrichment"]["status"], "PROVIDER_ERROR")

    def test_enrich_non_embedding_field_skips_nlp_and_failure_keeps_old_hash_stale(self):
        # First give pub an abstract so enriching publisher only skips NLP inference
        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed),
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.pub.abstract = "Existing abstract."
            self.pub.save(update_fields=["abstract", "updated_at"])
        emb = PublicationEmbedding.objects.get(publication=self.pub)
        valid_hash = emb.content_hash

        url = f"/api/v1/publications/{self.pub.id}/enrich-missing/"
        self.client.force_authenticate(user=self.u_fac)

        non_emb_match = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Adaptive Retrieval for Academic Archives",
                    "doi": "10.1000/ode.1",
                    "publication_year": 2025,
                    "publisher": "Springer",
                    "metadata_source": MetadataSource.CROSSREF,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.CROSSREF, "outcome": "SUCCESS", "retryable": False},
                {"provider": MetadataSource.OPENALEX, "outcome": "EMPTY", "retryable": False},
            ],
        }
        with (
            patch(
                "publications.metadata_enrichment.search_enrichment_candidates",
                return_value=non_emb_match,
            ),
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_embed) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.post(url, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["updated_fields"], ["publisher"])
        self.assertFalse(res.data["embedding_sync_triggered"])
        mock_gen.assert_not_called()

        # Now clear abstract and enrich while NLP fails -> abstract saved, old hash NOT marked current
        self.pub.abstract = None
        self.pub.save(update_fields=["abstract", "updated_at"])
        abs_match = {
            "search_mode": "doi",
            "candidates": [
                {
                    "title": "Adaptive Retrieval for Academic Archives",
                    "doi": "10.1000/ode.1",
                    "abstract": "New enriched abstract during NLP outage.",
                    "publication_year": 2025,
                    "metadata_source": MetadataSource.OPENALEX,
                    "authors": [{"author_name": "Alice Patel"}],
                }
            ],
            "warnings": [],
            "provider_results": [
                {"provider": MetadataSource.OPENALEX, "outcome": "SUCCESS", "retryable": False},
                {"provider": MetadataSource.CROSSREF, "outcome": "EMPTY", "retryable": False},
            ],
        }
        with (
            patch(
                "publications.metadata_enrichment.search_enrichment_candidates",
                return_value=abs_match,
            ),
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("NLP down", code="connection_error"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            res2 = self.client.post(url, format="json")
        self.assertEqual(res2.status_code, 200)
        self.assertTrue(res2.data["embedding_sync_triggered"])
        self.pub.refresh_from_db()
        self.assertEqual(self.pub.abstract, "New enriched abstract during NLP outage.")
        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, valid_hash)
        self.assertNotEqual(
            emb.content_hash,
            compute_content_hash(build_publication_embedding_text(self.pub)),
        )
