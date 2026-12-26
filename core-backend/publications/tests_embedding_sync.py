"""Tests for Step 3: Automatic, transaction-aware embedding synchronization."""

from __future__ import annotations

from unittest.mock import patch

from django.db import transaction
from django.test import TestCase, TransactionTestCase, override_settings
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .embedding_client import EXPECTED_EMBEDDING_DIMENSIONS, EmbeddingClientError
from .embedding_sync import sync_faculty_embedding, sync_publication_embedding
from .embedding_text import (
    build_faculty_embedding_text,
    build_publication_embedding_text,
    compute_content_hash,
)
from .models import (
    ApprovalStatus,
    DuplicateDecision,
    DuplicateWorkflowStatus,
    FacultyEmbedding,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
    PublicationEmbedding,
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def _vec(seed: float = 0.01) -> list[float]:
    return [seed] * EXPECTED_EMBEDDING_DIMENSIONS


def _fake_generate(texts: list[str], **kwargs) -> dict:
    return {
        "model": kwargs.get("expected_model") or MODEL_NAME,
        "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
        "embeddings": [_vec(0.05 + 0.01 * i) for i in range(len(texts))],
    }


@override_settings(EMBEDDING_MODEL=MODEL_NAME, EMBEDDING_DIMENSIONS=EXPECTED_EMBEDDING_DIMENSIONS)
class AutomaticEmbeddingSyncTests(TestCase):
    """Verify post_save + on_commit sync, field filtering, failure isolation, and stale guards."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="alice@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
        )

    def test_publication_create_update_unrelated_and_delete(self):
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub = Publication.objects.create(
                title="Graph Neural Networks for Molecules",
                abstract="Initial abstract.",
                keywords=["GNN"],
                venue_name="ICML",
                publication_year=2025,
                metadata_source=MetadataSource.MANUAL,
            )

        self.assertEqual(mock_gen.call_count, 1)
        emb = PublicationEmbedding.objects.get(publication=pub)
        self.assertEqual(len(emb.embedding), 384)
        self.assertEqual(emb.model_name, MODEL_NAME)
        initial_hash = emb.content_hash

        # Unrelated update_fields -> no HTTP call
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub.last_updated_by = self.user
            pub.save(update_fields=["last_updated_by", "updated_at"])
        mock_gen.assert_not_called()

        # Full save changing only non-embedding field (publisher) -> hash matches, no HTTP call
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub.publisher = "Springer"
            pub.save()
        mock_gen.assert_not_called()

        # Relevant content change -> regenerates embedding
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub.abstract = "Updated abstract with message passing."
            pub.save(update_fields=["abstract", "updated_at"])
        self.assertEqual(mock_gen.call_count, 1)
        emb.refresh_from_db()
        self.assertNotEqual(emb.content_hash, initial_hash)
        self.assertEqual(
            emb.content_hash,
            compute_content_hash(build_publication_embedding_text(pub)),
        )

        # Deletion cascades to embedding with zero HTTP calls
        emb_id = emb.id
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub.delete()
        mock_gen.assert_not_called()
        self.assertFalse(PublicationEmbedding.objects.filter(pk=emb_id).exists())

    def test_publication_failure_does_not_fail_save_and_preserves_existing(self):
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("NLP down", code="connection_error"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub = Publication.objects.create(
                title="Resilient Paper",
                publication_year=2025,
                metadata_source=MetadataSource.MANUAL,
            )
        self.assertTrue(Publication.objects.filter(pk=pub.pk).exists())
        self.assertFalse(PublicationEmbedding.objects.filter(publication=pub).exists())

        # Create valid existing embedding
        orig_hash = compute_content_hash(build_publication_embedding_text(pub))
        emb = PublicationEmbedding.objects.create(
            publication=pub,
            embedding=_vec(0.77),
            model_name=MODEL_NAME,
            content_hash=orig_hash,
        )

        # Subsequent update fails embedding generation -> canonical update succeeds & old embedding preserved
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("timeout", code="timeout"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            pub.abstract = "New abstract while NLP is down."
            pub.save(update_fields=["abstract", "updated_at"])

        pub.refresh_from_db()
        self.assertEqual(pub.abstract, "New abstract while NLP is down.")
        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, orig_hash)
        self.assertAlmostEqual(emb.embedding[0], 0.77, places=5)

    def test_stale_callback_and_concurrent_change_cannot_overwrite_newer_embedding(self):
        pub = Publication.objects.create(
            title="Stale Guard Paper",
            abstract="Version 1",
            publication_year=2025,
        )
        v1_hash = compute_content_hash(build_publication_embedding_text(pub))

        # Update to v2 and save its embedding
        pub.abstract = "Version 2"
        pub.save(update_fields=["abstract", "updated_at"])
        v2_hash = compute_content_hash(build_publication_embedding_text(pub))
        PublicationEmbedding.objects.create(
            publication=pub,
            embedding=_vec(0.99),
            model_name=MODEL_NAME,
            content_hash=v2_hash,
        )

        # Delayed v1 callback arrives -> must be ignored as stale
        with patch(
            "publications.embedding_sync.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            status = sync_publication_embedding(pub.id, expected_hash=v1_hash)
        self.assertEqual(status, "stale")
        mock_gen.assert_not_called()
        emb = PublicationEmbedding.objects.get(publication=pub)
        self.assertEqual(emb.content_hash, v2_hash)
        self.assertAlmostEqual(emb.embedding[0], 0.99, places=5)

        # Concurrent edit during inference -> must skip stale write
        emb.delete()

        def mutate_in_flight(texts, **kwargs):
            Publication.objects.filter(pk=pub.pk).update(abstract="Version 3")
            return _fake_generate(texts, **kwargs)

        with patch(
            "publications.embedding_sync.generate_embeddings",
            side_effect=mutate_in_flight,
        ):
            status = sync_publication_embedding(pub.id, expected_hash=v2_hash)
        self.assertEqual(status, "stale")
        self.assertFalse(PublicationEmbedding.objects.filter(publication=pub).exists())

    def test_rolled_back_transaction_never_triggers_embedding_sync(self):
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            try:
                with transaction.atomic():
                    Publication.objects.create(
                        title="Rolled Back Paper",
                        publication_year=2025,
                    )
                    raise RuntimeError("abort")
            except RuntimeError:
                pass
        mock_gen.assert_not_called()
        self.assertEqual(PublicationEmbedding.objects.count(), 0)

    def test_faculty_create_update_unrelated_failure_and_delete(self):
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            fac = FacultyProfile.objects.create(
                user=self.user,
                department=self.dept,
                full_name="Dr. Alice Patel",
                designation="Assistant Professor",
                qualifications="PhD",
                research_interests="Machine Learning",
            )
        self.assertEqual(mock_gen.call_count, 1)
        emb = FacultyEmbedding.objects.get(faculty=fac)
        self.assertEqual(len(emb.embedding), 384)
        initial_hash = emb.content_hash

        # Unrelated update_fields (is_active) -> no HTTP call
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            fac.is_active = False
            fac.save(update_fields=["is_active", "updated_at"])
        mock_gen.assert_not_called()

        # Full save changing only scholar_id -> hash matches, no HTTP call
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            fac.scholar_id = "SCHOLAR999"
            fac.save()
        mock_gen.assert_not_called()

        # Relevant content change -> regenerates embedding
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            fac.research_interests = "Machine Learning, Natural Language Processing"
            fac.save(update_fields=["research_interests", "updated_at"])
        self.assertEqual(mock_gen.call_count, 1)
        emb.refresh_from_db()
        self.assertNotEqual(emb.content_hash, initial_hash)
        self.assertEqual(
            emb.content_hash,
            compute_content_hash(build_faculty_embedding_text(fac)),
        )

        # Failed sync does not fail update and preserves existing embedding
        valid_hash = emb.content_hash
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("down", code="connection_error"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            fac.designation = "Associate Professor"
            fac.save(update_fields=["designation", "updated_at"])
        fac.refresh_from_db()
        self.assertEqual(fac.designation, "Associate Professor")
        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, valid_hash)

        # Deletion cascades cleanly with zero HTTP calls
        emb_id = emb.id
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=_fake_generate,
            ) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            fac.delete()
        mock_gen.assert_not_called()
        self.assertFalse(FacultyEmbedding.objects.filter(pk=emb_id).exists())

        # Direct call against deleted faculty returns 'deleted'
        self.assertEqual(sync_faculty_embedding(fac.id), "deleted")


@override_settings(EMBEDDING_MODEL=MODEL_NAME, EMBEDDING_DIMENSIONS=EXPECTED_EMBEDDING_DIMENSIONS)
class DuplicateMergeEmbeddingSyncTests(TransactionTestCase):
    """Verify both Super Admin merge workflows handle embeddings cleanly without orphans."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.super_admin = User.objects.create_user(
            email="super@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.SUPER_ADMIN,
            is_staff=True,
        )
        self.fac_user = User.objects.create_user(
            email="faculty@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.fac_user,
            department=self.dept,
            full_name="Dr. Alice Patel",
            designation="Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.super_admin)

    def _seed_pair(self, *, target_abstract: str, source_abstract: str):
        with patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate):
            source = Publication.objects.create(
                title="Shared Duplicate Paper",
                abstract=source_abstract,
                publication_year=2025,
                metadata_source=MetadataSource.GOOGLE_SCHOLAR,
            )
            target = Publication.objects.create(
                title="Shared Duplicate Paper",
                abstract=target_abstract,
                publication_year=2025,
                metadata_source=MetadataSource.OPENALEX,
            )
            PublicationAuthor.objects.create(
                publication=source,
                faculty=self.faculty,
                author_name="Alice Patel",
                author_position=1,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )
            PublicationAuthor.objects.create(
                publication=target,
                faculty=None,
                author_name="External Author",
                author_position=1,
                approval_status=None,
                is_removed=False,
            )
        return source, target

    def _create_pending_decision(self, pub_a: Publication, pub_b: Publication):
        low, high = sorted([pub_a, pub_b], key=lambda p: p.id)
        return PublicationDuplicateDecision.objects.create(
            publication_a=low,
            publication_b=high,
            publication_a_uuid=low.id,
            publication_b_uuid=high.id,
            decision=DuplicateDecision.NEEDS_REVIEW,
            workflow_status=DuplicateWorkflowStatus.PENDING,
            department_ids=[str(self.dept.id)],
            evidence_snapshot={"classification": "STRONG_BIBLIOGRAPHIC_MATCH"},
            decision_history=[],
        )

    def test_duplicate_review_queue_merge_regenerates_only_when_text_changes(self):
        # Case 1: target missing abstract -> source fills it -> target embedding regenerated
        source, target = self._seed_pair(target_abstract="", source_abstract="Merged abstract text.")
        decision = self._create_pending_decision(source, target)
        old_target_hash = PublicationEmbedding.objects.get(publication=target).content_hash

        with patch(
            "publications.embedding_sync.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            res = self.client.post(
                f"/api/v1/publications/duplicate-decisions/{decision.id}/confirm-duplicate/",
                {"canonical_publication_id": str(target.id), "confirm_merge": True},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(mock_gen.call_count, 1)
        self.assertFalse(Publication.objects.filter(pk=source.id).exists())
        self.assertFalse(PublicationEmbedding.objects.filter(publication_id=source.id).exists())
        target.refresh_from_db()
        target_emb = PublicationEmbedding.objects.get(publication=target)
        self.assertNotEqual(target_emb.content_hash, old_target_hash)
        self.assertEqual(
            target_emb.content_hash,
            compute_content_hash(build_publication_embedding_text(target)),
        )
        # Faculty author association preserved on target
        self.assertTrue(
            PublicationAuthor.objects.filter(
                publication=target, faculty=self.faculty, approval_status=ApprovalStatus.APPROVED
            ).exists()
        )
        decision.refresh_from_db()
        self.assertEqual(decision.decision, DuplicateDecision.CONFIRMED_DUPLICATE)

        # Case 2: target already has abstract -> text unchanged -> NO unnecessary regeneration
        source2, target2 = self._seed_pair(
            target_abstract="Existing target abstract.", source_abstract="Ignored source abstract."
        )
        decision2 = self._create_pending_decision(source2, target2)
        with patch(
            "publications.embedding_sync.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            res2 = self.client.post(
                f"/api/v1/publications/duplicate-decisions/{decision2.id}/confirm-duplicate/",
                {"canonical_publication_id": str(target2.id), "confirm_merge": True},
                format="json",
            )
        self.assertEqual(res2.status_code, 200)
        mock_gen.assert_not_called()
        self.assertFalse(PublicationEmbedding.objects.filter(publication_id=source2.id).exists())
        self.assertTrue(PublicationEmbedding.objects.filter(publication=target2).exists())

    def test_super_admin_direct_merge_regenerates_only_when_text_changes(self):
        # Case 1: target missing abstract -> source fills it -> target embedding regenerated
        source, target = self._seed_pair(target_abstract="", source_abstract="Direct merge abstract.")
        old_target_hash = PublicationEmbedding.objects.get(publication=target).content_hash

        with patch(
            "publications.embedding_sync.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            res = self.client.post(
                "/api/v1/publications/merge/",
                {
                    "source_publication_id": str(source.id),
                    "target_publication_id": str(target.id),
                    "confirm": True,
                },
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(mock_gen.call_count, 1)
        self.assertFalse(Publication.objects.filter(pk=source.id).exists())
        self.assertFalse(PublicationEmbedding.objects.filter(publication_id=source.id).exists())
        target.refresh_from_db()
        target_emb = PublicationEmbedding.objects.get(publication=target)
        self.assertNotEqual(target_emb.content_hash, old_target_hash)
        self.assertEqual(
            target_emb.content_hash,
            compute_content_hash(build_publication_embedding_text(target)),
        )

        # Case 2: target unchanged -> NO unnecessary regeneration
        source2, target2 = self._seed_pair(
            target_abstract="Keep this abstract.", source_abstract="Other abstract."
        )
        with patch(
            "publications.embedding_sync.generate_embeddings",
            side_effect=_fake_generate,
        ) as mock_gen:
            res2 = self.client.post(
                "/api/v1/publications/merge/",
                {
                    "source_publication_id": str(source2.id),
                    "target_publication_id": str(target2.id),
                    "confirm": True,
                },
                format="json",
            )
        self.assertEqual(res2.status_code, 200)
        mock_gen.assert_not_called()
        self.assertFalse(PublicationEmbedding.objects.filter(publication_id=source2.id).exists())
        self.assertTrue(PublicationEmbedding.objects.filter(publication=target2).exists())
