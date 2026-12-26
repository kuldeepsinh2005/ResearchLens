"""Automated tests for Step 4: PostgreSQL FTS and pgvector similarity retrieval."""

from __future__ import annotations

from unittest.mock import patch

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .embedding_client import EXPECTED_EMBEDDING_DIMENSIONS, EmbeddingClientError
from .models import (
    ApprovalStatus,
    FacultyEmbedding,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _basis_vector(axis: int) -> list[float]:
    vec = [0.0] * EXPECTED_EMBEDDING_DIMENSIONS
    vec[axis] = 1.0
    return vec


def _mixed_vector(w0: float, w1: float) -> list[float]:
    vec = [0.0] * EXPECTED_EMBEDDING_DIMENSIONS
    vec[0] = w0
    vec[1] = w1
    return vec


@override_settings(EMBEDDING_MODEL=MODEL_NAME, EMBEDDING_DIMENSIONS=EXPECTED_EMBEDDING_DIMENSIONS)
class RetrievalTests(TestCase):
    """Tests FTS and vector retrieval correctness, ranking, visibility, and error handling."""

    def setUp(self):
        self.client = APIClient()
        self.dept_active = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        self.dept_inactive = Department.objects.create(code="OLD", name="Inactive Dept", is_active=False)

        self.user_active = User.objects.create_user(
            email="alice@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY, is_active=True
        )
        self.user_inactive = User.objects.create_user(
            email="inactive@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY, is_active=False
        )
        self.user_inact_prof = User.objects.create_user(
            email="inactprof@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY, is_active=True
        )
        self.user_inact_dept = User.objects.create_user(
            email="inactdept@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY, is_active=True
        )
        self.user_active_2 = User.objects.create_user(
            email="bob@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY, is_active=True
        )

        self.fac_active = FacultyProfile.objects.create(
            user=self.user_active,
            department=self.dept_active,
            full_name="Dr. Alice Patel",
            designation="Professor",
            research_interests="Medical Imaging, Deep Learning",
            institutional_email="alice.private@ddu.ac.in",
            is_active=True,
        )
        self.fac_active_2 = FacultyProfile.objects.create(
            user=self.user_active_2,
            department=self.dept_active,
            full_name="Dr. Bob Mehta",
            designation="Assistant Professor",
            research_interests="Cryptography, Network Security",
            is_active=True,
        )
        self.fac_inactive = FacultyProfile.objects.create(
            user=self.user_inact_prof,
            department=self.dept_active,
            full_name="Dr. Inactive Profile",
            designation="Professor",
            is_active=False,
        )
        self.fac_inactive_user = FacultyProfile.objects.create(
            user=self.user_inactive,
            department=self.dept_active,
            full_name="Dr. Inactive User",
            designation="Professor",
            is_active=True,
        )
        self.fac_inactive_dept = FacultyProfile.objects.create(
            user=self.user_inact_dept,
            department=self.dept_inactive,
            full_name="Dr. Inactive Dept",
            designation="Professor",
            is_active=True,
        )

        # Publicly visible publications
        self.pub_title_match = Publication.objects.create(
            title="Deep Learning for Retinal Disease Detection",
            abstract="Evaluates convolutional networks on fundus photographs.",
            keywords=["Computer Vision", "Healthcare"],
            venue_name="IEEE Transactions on Medical Imaging",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        self.pub_abstract_match = Publication.objects.create(
            title="Automated Screening Pipeline in Ophthalmology",
            abstract="Uses deep learning models for retinal disease screening.",
            keywords=["Ophthalmology", "Automation"],
            venue_name="Journal of Clinical Systems",
            publication_year=2024,
            metadata_source=MetadataSource.OPENALEX,
        )
        self.pub_keyword_match = Publication.objects.create(
            title="Post-Quantum Signatures for Edge Devices",
            abstract="Benchmarks lattice cryptography on ARM microcontrollers.",
            keywords=["Quantum Resistant Cryptography", "Lattice Security"],
            venue_name="ACM Security Symposium",
            publication_year=2025,
            metadata_source=MetadataSource.CROSSREF,
        )
        self.pub_no_embedding = Publication.objects.create(
            title="Retinal Vessel Segmentation Without Embedding",
            abstract="Deep learning study intentionally missing an embedding row.",
            keywords=["Retinal"],
            publication_year=2023,
        )

        for p in (
            self.pub_title_match,
            self.pub_abstract_match,
            self.pub_keyword_match,
            self.pub_no_embedding,
        ):
            PublicationAuthor.objects.create(
                publication=p,
                faculty=self.fac_active,
                author_name="Alice Patel",
                author_position=1,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )

        # Non-public publications (must NEVER appear in public retrieval)
        self.pub_pending = Publication.objects.create(
            title="Deep Learning Pending Secret Paper",
            abstract="Deep learning abstract pending approval.",
            publication_year=2025,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_pending,
            faculty=self.fac_active,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        self.pub_removed = Publication.objects.create(
            title="Deep Learning Removed Secret Paper",
            abstract="Deep learning abstract removed by faculty.",
            publication_year=2025,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_removed,
            faculty=self.fac_active,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=True,
        )
        self.pub_inactive_fac = Publication.objects.create(
            title="Deep Learning Inactive Faculty Paper",
            publication_year=2025,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_inactive_fac,
            faculty=self.fac_inactive,
            author_name="Inactive Profile",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self.pub_inactive_user = Publication.objects.create(
            title="Deep Learning Inactive User Paper",
            publication_year=2025,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_inactive_user,
            faculty=self.fac_inactive_user,
            author_name="Inactive User",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self.pub_inactive_dept = Publication.objects.create(
            title="Deep Learning Inactive Dept Paper",
            publication_year=2025,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_inactive_dept,
            faculty=self.fac_inactive_dept,
            author_name="Inactive Dept",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # Embeddings (pub_no_embedding intentionally omitted)
        PublicationEmbedding.objects.create(
            publication=self.pub_title_match,
            embedding=_basis_vector(0),
            model_name=MODEL_NAME,
            content_hash="1" * 64,
        )
        PublicationEmbedding.objects.create(
            publication=self.pub_abstract_match,
            embedding=_mixed_vector(0.8, 0.6),
            model_name=MODEL_NAME,
            content_hash="2" * 64,
        )
        PublicationEmbedding.objects.create(
            publication=self.pub_keyword_match,
            embedding=_basis_vector(1),
            model_name=MODEL_NAME,
            content_hash="3" * 64,
        )
        # Non-public pubs also have perfect-match embeddings — must still be excluded!
        for hidden in (
            self.pub_pending,
            self.pub_removed,
            self.pub_inactive_fac,
            self.pub_inactive_user,
            self.pub_inactive_dept,
        ):
            PublicationEmbedding.objects.create(
                publication=hidden,
                embedding=_basis_vector(0),
                model_name=MODEL_NAME,
                content_hash="4" * 64,
            )

        # Faculty embeddings (fac_active closest to axis 0, fac_active_2 closest to axis 1)
        FacultyEmbedding.objects.create(
            faculty=self.fac_active,
            embedding=_basis_vector(0),
            model_name=MODEL_NAME,
            content_hash="a" * 64,
        )
        FacultyEmbedding.objects.create(
            faculty=self.fac_active_2,
            embedding=_basis_vector(1),
            model_name=MODEL_NAME,
            content_hash="b" * 64,
        )
        for hidden_fac in (self.fac_inactive, self.fac_inactive_user, self.fac_inactive_dept):
            FacultyEmbedding.objects.create(
                faculty=hidden_fac,
                embedding=_basis_vector(0),
                model_name=MODEL_NAME,
                content_hash="c" * 64,
            )

    def test_fts_exact_partial_keyword_abstract_ranking_and_visibility(self):
        # Exact title + ranking: title match ranks above abstract-only match
        res = self.client.get("/api/v1/publications/search/fts/", {"q": "deep learning"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["method"], "fts")
        ids = [r["publication"]["id"] for r in res.data["results"]]
        self.assertEqual(ids[0], str(self.pub_title_match.id))
        self.assertIn(str(self.pub_abstract_match.id), ids)
        # Non-public publications must NEVER leak
        for hidden in (
            self.pub_pending,
            self.pub_removed,
            self.pub_inactive_fac,
            self.pub_inactive_user,
            self.pub_inactive_dept,
        ):
            self.assertNotIn(str(hidden.id), ids)
        # Scores descending
        scores = [r["score"] for r in res.data["results"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # Partial title search
        res_partial = self.client.get("/api/v1/publications/search/fts/", {"q": "Retinal"})
        self.assertEqual(res_partial.status_code, 200)
        partial_ids = [r["publication"]["id"] for r in res_partial.data["results"]]
        self.assertIn(str(self.pub_title_match.id), partial_ids)

        # Keyword search from JSONField
        res_kw = self.client.get("/api/v1/publications/search/fts/", {"q": "lattice security"})
        self.assertEqual(res_kw.status_code, 200)
        self.assertEqual(
            [r["publication"]["id"] for r in res_kw.data["results"]],
            [str(self.pub_keyword_match.id)],
        )

        # Empty result
        res_empty = self.client.get("/api/v1/publications/search/fts/", {"q": "zzzznonexistentterm"})
        self.assertEqual(res_empty.status_code, 200)
        self.assertEqual(res_empty.data["count"], 0)
        self.assertEqual(res_empty.data["results"], [])

    def test_publication_vector_search_ordering_visibility_and_no_raw_vector(self):
        with patch(
            "publications.retrieval.generate_embeddings",
            return_value={
                "model": MODEL_NAME,
                "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
                "embeddings": [_basis_vector(0)],
            },
        ) as mock_gen:
            res = self.client.get(
                "/api/v1/publications/search/vector/",
                {"q": "neural networks for eye disease", "limit": 5},
            )
        self.assertEqual(res.status_code, 200)
        self.assertTrue(mock_gen.call_args.kwargs.get("is_query"))
        self.assertEqual(res.data["method"], "vector")
        self.assertEqual(res.data["model"], MODEL_NAME)

        ids = [r["publication"]["id"] for r in res.data["results"]]
        self.assertEqual(
            ids,
            [
                str(self.pub_title_match.id),
                str(self.pub_abstract_match.id),
                str(self.pub_keyword_match.id),
            ],
        )
        # Missing embedding and non-public publications excluded
        self.assertNotIn(str(self.pub_no_embedding.id), ids)
        for hidden in (
            self.pub_pending,
            self.pub_removed,
            self.pub_inactive_fac,
            self.pub_inactive_user,
            self.pub_inactive_dept,
        ):
            self.assertNotIn(str(hidden.id), ids)

        # Similarity ordered descending, raw vector never exposed
        sims = [r["similarity"] for r in res.data["results"]]
        self.assertEqual(sims, sorted(sims, reverse=True))
        self.assertAlmostEqual(sims[0], 1.0, places=3)
        self.assertNotIn("embedding", res.data["results"][0])
        self.assertNotIn("embedding", res.data["results"][0]["publication"])

    def test_publication_vector_excludes_wrong_model_embeddings(self):
        PublicationEmbedding.objects.filter(publication=self.pub_keyword_match).update(
            model_name="other/model-v1"
        )
        with patch(
            "publications.retrieval.generate_embeddings",
            return_value={
                "model": MODEL_NAME,
                "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
                "embeddings": [_basis_vector(1)],
            },
        ):
            res = self.client.get("/api/v1/publications/search/vector/", {"q": "quantum"})
        self.assertEqual(res.status_code, 200)
        ids = [r["publication"]["id"] for r in res.data["results"]]
        self.assertNotIn(str(self.pub_keyword_match.id), ids)

    def test_faculty_vector_search_ordering_visibility_and_privacy(self):
        with patch(
            "publications.retrieval.generate_embeddings",
            return_value={
                "model": MODEL_NAME,
                "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
                "embeddings": [_basis_vector(0)],
            },
        ):
            res = self.client.get(
                "/api/v1/faculty/search/vector/",
                {"q": "experts in medical computer vision"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["method"], "vector")
        ids = [r["faculty"]["id"] for r in res.data["results"]]
        self.assertEqual(ids, [str(self.fac_active.id), str(self.fac_active_2.id)])
        for hidden_fac in (self.fac_inactive, self.fac_inactive_user, self.fac_inactive_dept):
            self.assertNotIn(str(hidden_fac.id), ids)
        self.assertNotIn("embedding", res.data["results"][0])
        self.assertNotIn("institutional_email", res.data["results"][0]["faculty"])

    def test_validation_and_service_failure_handling(self):
        # Missing/blank/invalid params
        self.assertEqual(self.client.get("/api/v1/publications/search/fts/").status_code, 400)
        self.assertEqual(self.client.get("/api/v1/publications/search/fts/", {"q": "   "}).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/publications/search/fts/", {"q": "a" * 501}).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/publications/search/vector/", {"q": "ai", "limit": 0}).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/publications/search/vector/", {"q": "ai", "limit": 51}).status_code, 400)
        self.assertEqual(self.client.get("/api/v1/faculty/search/vector/", {"q": "ai", "limit": "abc"}).status_code, 400)

        # NLP service failure returns 503 with structured error
        with patch(
            "publications.retrieval.generate_embeddings",
            side_effect=EmbeddingClientError("NLP unavailable", code="connection_error"),
        ):
            r_pub = self.client.get("/api/v1/publications/search/vector/", {"q": "deep learning"})
            r_fac = self.client.get("/api/v1/faculty/search/vector/", {"q": "deep learning"})
        self.assertEqual(r_pub.status_code, 503)
        self.assertEqual(r_pub.data["code"], "connection_error")
        self.assertEqual(r_fac.status_code, 503)
        self.assertEqual(r_fac.data["code"], "connection_error")

        # Existing public list APIs unaffected
        self.assertEqual(self.client.get("/api/v1/publications/").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/faculty/").status_code, 200)
