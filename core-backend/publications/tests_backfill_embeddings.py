"""Comprehensive tests for the backfill_embeddings management command (Step 2)."""

from __future__ import annotations

from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import TestCase, override_settings

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .embedding_client import EXPECTED_EMBEDDING_DIMENSIONS, MAX_EMBEDDING_BATCH_SIZE, EmbeddingClientError
from .embedding_text import (
    build_faculty_embedding_text,
    build_publication_embedding_text,
    compute_content_hash,
)
from .models import (
    ApprovalStatus,
    FacultyEmbedding,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _make_vector(seed: float = 0.01) -> list[float]:
    return [seed] * EXPECTED_EMBEDDING_DIMENSIONS


def _fake_generate(texts: list[str], **kwargs) -> dict:
    expected_model = kwargs.get("expected_model") or MODEL_NAME
    return {
        "model": expected_model,
        "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
        "embeddings": [_make_vector(0.01 * (i + 1)) for i in range(len(texts))],
    }


@override_settings(EMBEDDING_MODEL=MODEL_NAME, EMBEDDING_DIMENSIONS=EXPECTED_EMBEDDING_DIMENSIONS)
class BackfillEmbeddingsCommandTests(TestCase):
    """Covers generation, idempotency, batching, retries, isolation, dry-run, and concurrency safety."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_1 = User.objects.create_user(
            email="alice@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
        )
        self.user_2 = User.objects.create_user(
            email="bob@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
            is_active=False,  # Ensure inactive users' faculty profiles are still embedded
        )
        self.fac_1 = FacultyProfile.objects.create(
            user=self.user_1,
            department=self.dept,
            full_name="Dr. Alice Patel",
            designation="Assistant Professor",
            qualifications="PhD",
            research_interests="Machine Learning",
            is_active=True,
        )
        self.fac_2 = FacultyProfile.objects.create(
            user=self.user_2,
            department=self.dept,
            full_name="Dr. Bob Mehta",
            designation="Associate Professor",
            qualifications="PhD",
            research_interests="Distributed Systems",
            is_active=False,
        )
        self.pub_1 = Publication.objects.create(
            title="Deep Learning for Medical Imaging",
            abstract="CNN-based segmentation.",
            keywords=["Deep Learning", "Medical Imaging"],
            venue_name="IEEE Conf",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        self.pub_2 = Publication.objects.create(
            title="Byzantine Fault Tolerance in Edge Networks",
            abstract="Consensus algorithms.",
            keywords=["Distributed Systems"],
            venue_name="ACM Symp",
            publication_year=2024,
            metadata_source=MetadataSource.OPENALEX,
        )
        self.link_1 = PublicationAuthor.objects.create(
            publication=self.pub_1,
            faculty=self.fac_1,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        self.link_2 = PublicationAuthor.objects.create(
            publication=self.pub_2,
            faculty=self.fac_2,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=True,
        )

    def _run(self, **options) -> str:
        out = StringIO()
        call_command("backfill_embeddings", stdout=out, **options)
        return out.getvalue()

    def test_generates_both_publications_and_faculty_by_default(self):
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ):
            output = self._run()

        self.assertEqual(PublicationEmbedding.objects.count(), 2)
        self.assertEqual(FacultyEmbedding.objects.count(), 2)
        for emb in PublicationEmbedding.objects.all():
            self.assertEqual(len(emb.embedding), 384)
            self.assertEqual(emb.model_name, MODEL_NAME)
        for emb in FacultyEmbedding.objects.all():
            self.assertEqual(len(emb.embedding), 384)
            self.assertEqual(emb.model_name, MODEL_NAME)
        self.assertIn("Backfill completed successfully.", output)

    def test_publications_only_and_faculty_only_flags(self):
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ):
            self._run(publications_only=True)
        self.assertEqual(PublicationEmbedding.objects.count(), 2)
        self.assertEqual(FacultyEmbedding.objects.count(), 0)

        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ):
            self._run(faculty_only=True)
        self.assertEqual(FacultyEmbedding.objects.count(), 2)

        with self.assertRaises(CommandError):
            self._run(publications_only=True, faculty_only=True)

    def test_idempotency_skips_unchanged_and_regenerates_on_content_or_model_change(self):
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            self._run()
            self.assertEqual(mock_gen.call_count, 2)  # 1 pub batch + 1 faculty batch

        # Second run: nothing changed -> FastAPI must not be called
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            out = self._run()
            mock_gen.assert_not_called()
        self.assertIn("Skipped:              2", out)

        # Change publication text -> only pub_1 regenerated
        self.pub_1.abstract = "Updated abstract with Transformer architecture."
        self.pub_1.save(update_fields=["abstract", "updated_at"])

        # Change faculty text -> only fac_1 regenerated
        self.fac_1.research_interests = "Machine Learning, Generative AI"
        self.fac_1.save(update_fields=["research_interests", "updated_at"])

        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            self._run()
            self.assertEqual(mock_gen.call_count, 2)
            self.assertEqual(len(mock_gen.call_args_list[0].args[0]), 1)
            self.assertEqual(len(mock_gen.call_args_list[1].args[0]), 1)

        # Change configured model name -> all records regenerated
        new_model = "BAAI/bge-base-en-v1.5"
        with (
            override_settings(EMBEDDING_MODEL=new_model),
            patch(
                "publications.management.commands.backfill_embeddings.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
        ):
            self._run()
            self.assertEqual(mock_gen.call_count, 2)
        self.assertEqual(PublicationEmbedding.objects.filter(model_name=new_model).count(), 2)
        self.assertEqual(FacultyEmbedding.objects.filter(model_name=new_model).count(), 2)

        # No duplicate embedding rows created
        self.assertEqual(PublicationEmbedding.objects.count(), 2)
        self.assertEqual(FacultyEmbedding.objects.count(), 2)

    def test_force_flag_regenerates_unchanged_records(self):
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ):
            self._run()

        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            self._run(force=True)
            self.assertEqual(mock_gen.call_count, 2)
            self.assertEqual(len(mock_gen.call_args_list[0].args[0]), 2)
            self.assertEqual(len(mock_gen.call_args_list[1].args[0]), 2)

    def test_batch_size_validation_and_multi_batch_processing(self):
        with self.assertRaises(CommandError):
            self._run(batch_size=0)
        with self.assertRaises(CommandError):
            self._run(batch_size=MAX_EMBEDDING_BATCH_SIZE + 1)

        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            self._run(batch_size=1)
        # 2 publications + 2 faculty, batch_size=1 -> 4 separate HTTP calls
        self.assertEqual(mock_gen.call_count, 4)
        for call in mock_gen.call_args_list:
            self.assertEqual(len(call.args[0]), 1)

    def test_transient_error_is_retried_and_succeeds(self):
        calls = {"count": 0}

        def flaky(texts, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise EmbeddingClientError("temporary timeout", code="timeout")
            return _fake_generate(texts, **kwargs)

        with (
            patch(
                "publications.management.commands.backfill_embeddings.generate_embeddings",
                side_effect=flaky,
            ),
            patch("publications.management.commands.backfill_embeddings.time.sleep") as mock_sleep,
        ):
            out = self._run(publications_only=True)

        self.assertEqual(calls["count"], 2)
        self.assertEqual(mock_sleep.call_count, 1)
        self.assertEqual(PublicationEmbedding.objects.count(), 2)
        self.assertIn("Retry attempts:       1", out)

    def test_permanent_error_is_not_retried_and_isolates_failing_record(self):
        bad_title = self.pub_1.title

        def selective_fail(texts, **kwargs):
            if any(bad_title in t for t in texts):
                raise EmbeddingClientError("invalid input", code="invalid_input")
            return _fake_generate(texts, **kwargs)

        out = StringIO()
        with (
            patch(
                "publications.management.commands.backfill_embeddings.generate_embeddings",
                side_effect=selective_fail,
            ) as mock_gen,
            patch("publications.management.commands.backfill_embeddings.time.sleep") as mock_sleep,
        ):
            with self.assertRaises(CommandError):
                call_command("backfill_embeddings", publications_only=True, stdout=out)

        # Permanent error must not sleep/retry
        mock_sleep.assert_not_called()
        # 1 batch call + 2 individual fallback calls = 3 total
        self.assertEqual(mock_gen.call_count, 3)
        # pub_2 succeeded; pub_1 failed and reported
        self.assertFalse(PublicationEmbedding.objects.filter(publication=self.pub_1).exists())
        self.assertTrue(PublicationEmbedding.objects.filter(publication=self.pub_2).exists())
        rendered = out.getvalue()
        self.assertIn(str(self.pub_1.id), rendered)
        self.assertIn("invalid input", rendered)

        # Subsequent rerun retries only the failed record and succeeds
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            self._run(publications_only=True)
            self.assertEqual(mock_gen.call_count, 1)
            self.assertEqual(len(mock_gen.call_args.args[0]), 1)
        self.assertEqual(PublicationEmbedding.objects.count(), 2)

    def test_preserves_existing_embedding_when_regeneration_fails(self):
        original_vec = _make_vector(0.42)
        original_hash = "0" * 64
        emb = PublicationEmbedding.objects.create(
            publication=self.pub_1,
            embedding=original_vec,
            model_name=MODEL_NAME,
            content_hash=original_hash,
        )

        out = StringIO()
        with (
            patch(
                "publications.management.commands.backfill_embeddings.generate_embeddings",
                side_effect=EmbeddingClientError("service down", code="http_error", status_code=503),
            ),
            patch("publications.management.commands.backfill_embeddings.time.sleep"),
        ):
            with self.assertRaises(CommandError):
                call_command("backfill_embeddings", publications_only=True, stdout=out)

        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, original_hash)
        self.assertAlmostEqual(emb.embedding[0], 0.42, places=5)

    def test_dry_run_makes_no_http_calls_or_db_writes(self):
        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            out = self._run(dry_run=True)
            mock_gen.assert_not_called()

        self.assertEqual(PublicationEmbedding.objects.count(), 0)
        self.assertEqual(FacultyEmbedding.objects.count(), 0)
        self.assertIn("DRY RUN ONLY", out)
        self.assertIn("Would generate:", out)

    def test_canonical_records_and_visibility_statuses_remain_unchanged(self):
        pub_snapshot = (self.pub_1.title, self.pub_1.abstract, self.pub_1.normalized_doi)
        fac_snapshot = (self.fac_1.full_name, self.fac_1.research_interests, self.fac_1.is_active)
        link_1_snapshot = (self.link_1.approval_status, self.link_1.is_removed)
        link_2_snapshot = (self.link_2.approval_status, self.link_2.is_removed)

        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=_fake_generate,
        ):
            self._run()

        self.pub_1.refresh_from_db()
        self.fac_1.refresh_from_db()
        self.link_1.refresh_from_db()
        self.link_2.refresh_from_db()

        self.assertEqual((self.pub_1.title, self.pub_1.abstract, self.pub_1.normalized_doi), pub_snapshot)
        self.assertEqual((self.fac_1.full_name, self.fac_1.research_interests, self.fac_1.is_active), fac_snapshot)
        self.assertEqual((self.link_1.approval_status, self.link_1.is_removed), link_1_snapshot)
        self.assertEqual((self.link_2.approval_status, self.link_2.is_removed), link_2_snapshot)

    def test_concurrent_source_change_skips_stale_embedding_write(self):
        mutated = {"done": False}

        def mutate_during_inference(texts, **kwargs):
            # Simulate another writer updating pub_1 while FastAPI is generating pub_1's embedding
            if not mutated["done"] and any(self.pub_1.title in t for t in texts):
                mutated["done"] = True
                Publication.objects.filter(pk=self.pub_1.pk).update(
                    abstract="Concurrently edited abstract."
                )
            return _fake_generate(texts, **kwargs)

        with patch(
            "publications.management.commands.backfill_embeddings.generate_embeddings",
            side_effect=mutate_during_inference,
        ):
            out = self._run(publications_only=True, batch_size=1)

        # Verify pub_1 was detected as changed in flight and NOT saved with stale hash
        self.pub_1.refresh_from_db()
        expected_fresh_hash = compute_content_hash(build_publication_embedding_text(self.pub_1))
        self.assertFalse(
            PublicationEmbedding.objects.filter(publication=self.pub_1)
            .exclude(content_hash=expected_fresh_hash)
            .exists()
        )
        self.assertFalse(PublicationEmbedding.objects.filter(publication=self.pub_1).exists())
        self.assertTrue(PublicationEmbedding.objects.filter(publication=self.pub_2).exists())
        self.assertIn("CHANGED", out)
        self.assertIn(str(self.pub_1.id), out)
