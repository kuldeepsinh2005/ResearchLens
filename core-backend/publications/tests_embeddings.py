"""Unit tests for Step 1 embedding models, text builders, and FastAPI embedding client."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
from django.db import DataError, IntegrityError, transaction
from django.test import TestCase

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .embedding_client import (
    EXPECTED_EMBEDDING_DIMENSIONS,
    EmbeddingClientError,
    generate_embeddings,
)
from .embedding_text import (
    build_faculty_embedding_text,
    build_publication_embedding_text,
    compute_content_hash,
)
from .models import (
    EMBEDDING_DIMENSIONS,
    FacultyEmbedding,
    MetadataSource,
    Publication,
    PublicationEmbedding,
)


def _unit_vector(dim: int = EMBEDDING_DIMENSIONS, value: float = 0.01) -> list[float]:
    return [value] * dim


class EmbeddingModelsTests(TestCase):
    """Verify pgvector-backed embedding models, constraints, and cascading deletes."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="alice@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Dr. Alice Patel",
            designation="Assistant Professor",
            qualifications="PhD in Computer Engineering",
            research_interests="Machine Learning, Computer Vision",
        )
        self.publication = Publication.objects.create(
            title="Deep Learning Based Medical Image Classification",
            abstract="A convolutional approach for medical imaging.",
            keywords=["Deep Learning", "Medical Imaging", "CNN"],
            venue_name="Example Conference",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )

    def test_publication_embedding_create_retrieve_and_hash(self):
        text = build_publication_embedding_text(self.publication)
        content_hash = compute_content_hash(text)
        vec = _unit_vector()

        emb = PublicationEmbedding.objects.create(
            publication=self.publication,
            embedding=vec,
            model_name="BAAI/bge-small-en-v1.5",
            content_hash=content_hash,
        )
        fetched = PublicationEmbedding.objects.get(pk=emb.pk)
        self.assertEqual(fetched.publication_id, self.publication.id)
        self.assertEqual(len(fetched.embedding), 384)
        self.assertEqual(fetched.model_name, "BAAI/bge-small-en-v1.5")
        self.assertEqual(fetched.content_hash, content_hash)
        self.assertEqual(self.publication.embedding.id, emb.id)

    def test_faculty_embedding_create_retrieve_and_hash(self):
        text = build_faculty_embedding_text(self.faculty)
        content_hash = compute_content_hash(text)
        vec = _unit_vector(value=-0.02)

        emb = FacultyEmbedding.objects.create(
            faculty=self.faculty,
            embedding=vec,
            model_name="BAAI/bge-small-en-v1.5",
            content_hash=content_hash,
        )
        fetched = FacultyEmbedding.objects.get(pk=emb.pk)
        self.assertEqual(fetched.faculty_id, self.faculty.id)
        self.assertEqual(len(fetched.embedding), 384)
        self.assertEqual(fetched.content_hash, content_hash)
        self.assertEqual(self.faculty.embedding.id, emb.id)

    def test_one_to_one_constraint_enforced(self):
        PublicationEmbedding.objects.create(
            publication=self.publication,
            embedding=_unit_vector(),
            model_name="BAAI/bge-small-en-v1.5",
            content_hash="a" * 64,
        )
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationEmbedding.objects.create(
                    publication=self.publication,
                    embedding=_unit_vector(),
                    model_name="BAAI/bge-small-en-v1.5",
                    content_hash="b" * 64,
                )

        FacultyEmbedding.objects.create(
            faculty=self.faculty,
            embedding=_unit_vector(),
            model_name="BAAI/bge-small-en-v1.5",
            content_hash="c" * 64,
        )
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                FacultyEmbedding.objects.create(
                    faculty=self.faculty,
                    embedding=_unit_vector(),
                    model_name="BAAI/bge-small-en-v1.5",
                    content_hash="d" * 64,
                )

    def test_wrong_vector_dimension_rejected_by_database(self):
        with self.assertRaises((DataError, ValueError)):
            PublicationEmbedding.objects.create(
                publication=self.publication,
                embedding=_unit_vector(dim=128),
                model_name="BAAI/bge-small-en-v1.5",
                content_hash="e" * 64,
            )

    def test_cascading_delete_removes_embedding_only(self):
        pub_emb = PublicationEmbedding.objects.create(
            publication=self.publication,
            embedding=_unit_vector(),
            model_name="BAAI/bge-small-en-v1.5",
            content_hash="f" * 64,
        )
        pub_emb_id = pub_emb.id
        self.publication.delete()
        self.assertFalse(PublicationEmbedding.objects.filter(pk=pub_emb_id).exists())

        fac_emb = FacultyEmbedding.objects.create(
            faculty=self.faculty,
            embedding=_unit_vector(),
            model_name="BAAI/bge-small-en-v1.5",
            content_hash="1" * 64,
        )
        fac_emb_id = fac_emb.id
        self.faculty.delete()
        self.assertFalse(FacultyEmbedding.objects.filter(pk=fac_emb_id).exists())
        # User and Department must remain intact
        self.assertTrue(User.objects.filter(pk=self.user.id).exists())
        self.assertTrue(Department.objects.filter(pk=self.dept.id).exists())


class EmbeddingTextBuildersTests(TestCase):
    """Verify deterministic, clean, privacy-safe embedding text construction."""

    def test_publication_text_deterministic_and_ordered(self):
        pub = Publication(
            title="  Deep   Learning\nBased  Imaging ",
            abstract="  Line one.\n\nLine   two. ",
            keywords=["Deep Learning", "  ", "CNN", "deep learning", "Medical Imaging"],
            venue_name="  IEEE   Example Conference ",
            publication_year=2025,
        )
        t1 = build_publication_embedding_text(pub)
        t2 = build_publication_embedding_text(pub)
        self.assertEqual(t1, t2)
        self.assertEqual(
            t1,
            "Title: Deep Learning Based Imaging\n\n"
            "Abstract: Line one. Line two.\n\n"
            "Keywords: Deep Learning, CNN, Medical Imaging\n\n"
            "Venue: IEEE Example Conference",
        )

    def test_publication_text_handles_null_empty_and_unicode(self):
        pub = Publication(
            title="Morphological Analyzer for Gujarati — ગુજરાતી",
            abstract=None,
            keywords=[],
            venue_name="",
            publication_year=2024,
        )
        text = build_publication_embedding_text(pub)
        self.assertEqual(text, "Title: Morphological Analyzer for Gujarati — ગુજરાતી")
        self.assertNotIn("Abstract:", text)
        self.assertNotIn("Keywords:", text)
        self.assertNotIn("Venue:", text)
        self.assertNotIn("[", text)
        self.assertNotIn("None", text)

    def test_faculty_text_deterministic_and_excludes_private_fields(self):
        faculty = FacultyProfile(
            full_name="  Example   Faculty ",
            designation=" Assistant   Professor ",
            qualifications="  PhD in Computer Engineering ",
            research_interests=" Machine Learning,  Computer Vision ",
            institutional_email="secret.email@ddu.ac.in",
            scholar_id="PRIVATE_SCHOLAR_ID",
        )
        text = build_faculty_embedding_text(faculty)
        self.assertEqual(
            text,
            "Name: Example Faculty\n\n"
            "Designation: Assistant Professor\n\n"
            "Qualifications: PhD in Computer Engineering\n\n"
            "Research Interests: Machine Learning, Computer Vision",
        )
        self.assertNotIn("secret.email@ddu.ac.in", text)
        self.assertNotIn("PRIVATE_SCHOLAR_ID", text)

    def test_faculty_text_handles_null_and_unicode(self):
        faculty = FacultyProfile(
            full_name="Dr. José Núñez",
            designation="Professor",
            qualifications=None,
            research_interests="   ",
        )
        text = build_faculty_embedding_text(faculty)
        self.assertEqual(text, "Name: Dr. José Núñez\n\nDesignation: Professor")
        self.assertNotIn("Qualifications:", text)
        self.assertNotIn("Research Interests:", text)


class EmbeddingClientTests(TestCase):
    """Verify Django-to-FastAPI embedding client validation and error handling."""

    def _mock_client(self, *, response=None, side_effect=None):
        cm = MagicMock()
        inst = cm.__enter__.return_value
        if side_effect is not None:
            inst.post.side_effect = side_effect
        else:
            inst.post.return_value = response
        return cm

    def test_generate_embeddings_success(self):
        vec1 = _unit_vector(value=0.01)
        vec2 = _unit_vector(value=-0.02)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "model": "BAAI/bge-small-en-v1.5",
            "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
            "embeddings": [vec1, vec2],
        }
        with patch("publications.embedding_client.httpx.Client", return_value=self._mock_client(response=resp)):
            result = generate_embeddings(
                ["Title: Paper A", "Name: Faculty B"],
                expected_model="BAAI/bge-small-en-v1.5",
            )
        self.assertEqual(result["model"], "BAAI/bge-small-en-v1.5")
        self.assertEqual(result["dimensions"], 384)
        self.assertEqual(len(result["embeddings"]), 2)
        self.assertEqual(len(result["embeddings"][0]), 384)

    def test_rejects_invalid_input(self):
        with self.assertRaises(EmbeddingClientError):
            generate_embeddings([])
        with self.assertRaises(EmbeddingClientError):
            generate_embeddings(["   "])

    def test_rejects_invalid_dimensions(self):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "model": "BAAI/bge-small-en-v1.5",
            "dimensions": 384,
            "embeddings": [_unit_vector(dim=128)],
        }
        with patch("publications.embedding_client.httpx.Client", return_value=self._mock_client(response=resp)):
            with self.assertRaises(EmbeddingClientError) as ctx:
                generate_embeddings(["Title: Paper A"])
        self.assertEqual(ctx.exception.code, "dimension_mismatch")

    def test_rejects_nan_and_inf(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            bad_vec = _unit_vector()
            bad_vec[5] = bad_val
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "model": "BAAI/bge-small-en-v1.5",
                "dimensions": 384,
                "embeddings": [bad_vec],
            }
            with patch("publications.embedding_client.httpx.Client", return_value=self._mock_client(response=resp)):
                with self.assertRaises(EmbeddingClientError) as ctx:
                    generate_embeddings(["Title: Paper A"])
            self.assertEqual(ctx.exception.code, "non_finite_value")

    def test_rejects_wrong_response_count(self):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "model": "BAAI/bge-small-en-v1.5",
            "dimensions": 384,
            "embeddings": [_unit_vector()],
        }
        with patch("publications.embedding_client.httpx.Client", return_value=self._mock_client(response=resp)):
            with self.assertRaises(EmbeddingClientError) as ctx:
                generate_embeddings(["One", "Two"])
        self.assertEqual(ctx.exception.code, "count_mismatch")

    def test_handles_connection_error_timeout_and_malformed_json(self):
        with patch(
            "publications.embedding_client.httpx.Client",
            return_value=self._mock_client(side_effect=httpx.ConnectError("refused")),
        ):
            with self.assertRaises(EmbeddingClientError) as ctx:
                generate_embeddings(["Title: Paper A"])
        self.assertEqual(ctx.exception.code, "connection_error")

        with patch(
            "publications.embedding_client.httpx.Client",
            return_value=self._mock_client(side_effect=httpx.ReadTimeout("timeout")),
        ):
            with self.assertRaises(EmbeddingClientError) as ctx:
                generate_embeddings(["Title: Paper A"])
        self.assertEqual(ctx.exception.code, "timeout")

        bad_json_resp = MagicMock()
        bad_json_resp.raise_for_status.return_value = None
        bad_json_resp.json.side_effect = ValueError("bad json")
        with patch(
            "publications.embedding_client.httpx.Client",
            return_value=self._mock_client(response=bad_json_resp),
        ):
            with self.assertRaises(EmbeddingClientError) as ctx:
                generate_embeddings(["Title: Paper A"])
        self.assertEqual(ctx.exception.code, "invalid_json")

        malformed_resp = MagicMock()
        malformed_resp.raise_for_status.return_value = None
        malformed_resp.json.return_value = ["not-an-object"]
        with patch(
            "publications.embedding_client.httpx.Client",
            return_value=self._mock_client(response=malformed_resp),
        ):
            with self.assertRaises(EmbeddingClientError) as ctx:
                generate_embeddings(["Title: Paper A"])
        self.assertEqual(ctx.exception.code, "malformed_response")
