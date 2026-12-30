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


@override_settings(EMBEDDING_MODEL=MODEL_NAME, EMBEDDING_DIMENSIONS=EXPECTED_EMBEDDING_DIMENSIONS)
class FacultyAndAdminMetadataEmbeddingSyncTests(TestCase):
    """Verify reinstated faculty metadata editing permissions and shared embedding sync."""

    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="meta.super@ddu.ac.in", password="StrongPassword123!", role=UserRole.SUPER_ADMIN
        )
        self.ce_admin = User.objects.create_user(
            email="meta.ceadmin@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.it_admin = User.objects.create_user(
            email="meta.itadmin@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_it,
        )

        self.u_approved = User.objects.create_user(
            email="meta.app@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_pending = User.objects.create_user(
            email="meta.pend@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_rejected_removed = User.objects.create_user(
            email="meta.rej@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_unassociated = User.objects.create_user(
            email="meta.unassoc@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_suppressed = User.objects.create_user(
            email="meta.supp@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_inactive_profile = User.objects.create_user(
            email="meta.inact@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )
        self.u_no_profile = User.objects.create_user(
            email="meta.noprof@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY
        )

        self.fac_approved = FacultyProfile.objects.create(
            user=self.u_approved, department=self.dept_ce, full_name="Approved CE", designation="Professor"
        )
        self.fac_pending = FacultyProfile.objects.create(
            user=self.u_pending, department=self.dept_ce, full_name="Pending CE", designation="Assistant Professor"
        )
        self.fac_rejected_removed = FacultyProfile.objects.create(
            user=self.u_rejected_removed, department=self.dept_ce, full_name="Rejected CE", designation="Assistant Professor"
        )
        self.fac_unassociated = FacultyProfile.objects.create(
            user=self.u_unassociated, department=self.dept_ce, full_name="Unassoc CE", designation="Professor"
        )
        self.fac_suppressed = FacultyProfile.objects.create(
            user=self.u_suppressed, department=self.dept_ce, full_name="Suppressed CE", designation="Professor"
        )
        self.fac_inactive = FacultyProfile.objects.create(
            user=self.u_inactive_profile,
            department=self.dept_ce,
            full_name="Inactive CE",
            designation="Professor",
            is_active=False,
        )

        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate),
            self.captureOnCommitCallbacks(execute=True),
        ):
            self.pub = Publication.objects.create(
                title="Canonical Metadata Sync Study",
                abstract="Original abstract text.",
                keywords=["Transformers"],
                venue_name="ACL",
                publisher="ACL Press",
                publication_year=2025,
                metadata_source=MetadataSource.OPENALEX,
                source_url="https://openalex.org/W123456",
            )
            PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=self.fac_approved,
                author_name="Approved CE",
                author_position=1,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )
            PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=self.fac_pending,
                author_name="Pending CE",
                author_position=2,
                approval_status=ApprovalStatus.PENDING,
                is_removed=False,
            )
            PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=self.fac_rejected_removed,
                author_name="Rejected CE",
                author_position=3,
                approval_status=ApprovalStatus.REJECTED,
                is_removed=True,
            )
            PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=self.fac_inactive,
                author_name="Inactive CE",
                author_position=4,
                approval_status=ApprovalStatus.APPROVED,
                is_removed=False,
            )
            PublicationAuthor.objects.create(
                publication=self.pub,
                faculty=None,
                author_name="Suppressed CE",
                author_position=5,
                approval_status=None,
                unclaimed_faculty_ids=[
                    {"faculty_id": str(self.fac_suppressed.id), "action": "REJECTED"}
                ],
            )

        self.client = APIClient()

    def test_faculty_permission_matrix_and_protected_fields(self):
        url = f"/api/v1/publications/{self.pub.id}/"
        admin_url = f"/api/v1/publications/admin/{self.pub.id}/"

        # Unauthenticated -> 401
        self.assertEqual(self.client.patch(url, {"title": "Anon"}, format="json").status_code, 401)

        # Unassociated, suppressed (released), inactive-profile, and no-profile faculty -> 403
        for blocked_user in (
            self.u_unassociated,
            self.u_suppressed,
            self.u_inactive_profile,
            self.u_no_profile,
        ):
            self.client.force_authenticate(user=blocked_user)
            with (
                patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
                self.captureOnCommitCallbacks(execute=True),
            ):
                res = self.client.patch(url, {"title": "Blocked Edit"}, format="json")
            self.assertEqual(res.status_code, 403, f"Expected 403 for {blocked_user.email}")
            mock_gen.assert_not_called()

        # Associated faculty across APPROVED, PENDING, REJECTED+is_removed can edit shared metadata
        for idx, ok_user in enumerate((self.u_approved, self.u_pending, self.u_rejected_removed), start=1):
            self.client.force_authenticate(user=ok_user)
            res = self.client.patch(url, {"publisher": f"Publisher {idx}"}, format="json")
            self.assertEqual(res.status_code, 200, f"Expected 200 for {ok_user.email}")
            self.pub.refresh_from_db()
            self.assertEqual(self.pub.publisher, f"Publisher {idx}")
            self.assertEqual(self.pub.last_updated_by_id, ok_user.id)

            # Admin endpoint remains strictly blocked for faculty -> 403
            self.assertEqual(self.client.patch(admin_url, {"publisher": "Nope"}, format="json").status_code, 403)

        # Protected fields rejected with 400 and zero DB/embedding side effects
        self.client.force_authenticate(user=self.u_approved)
        for bad_payload in (
            {"metadata_source": "MANUAL"},
            {"normalized_title": "spoofed"},
            {"normalized_doi": "10.9999/spoofed"},
            {"last_updated_by": str(self.super_admin.id)},
            {"unclaimed_faculty_ids": []},
            {"approval_status": "APPROVED"},
            {"is_removed": False},
            {"authors": []},
            {"faculty_id": str(self.fac_approved.id)},
            {"department_id": str(self.dept_it.id)},
        ):
            with (
                patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
                self.captureOnCommitCallbacks(execute=True),
            ):
                res = self.client.patch(url, bad_payload, format="json")
            self.assertEqual(res.status_code, 400, f"Expected 400 for payload {bad_payload}")
            mock_gen.assert_not_called()

        # Other-department admin blocked (403); own-department admin and super admin allowed (200)
        self.client.force_authenticate(user=self.it_admin)
        self.assertEqual(self.client.patch(url, {"publisher": "IT Nope"}, format="json").status_code, 403)
        self.assertEqual(self.client.patch(admin_url, {"publisher": "IT Nope"}, format="json").status_code, 403)

        self.client.force_authenticate(user=self.ce_admin)
        self.assertEqual(self.client.patch(url, {"publisher": "CE Admin OK"}, format="json").status_code, 200)
        self.assertEqual(self.client.patch(admin_url, {"publisher": "CE Admin Detail OK"}, format="json").status_code, 200)

        self.client.force_authenticate(user=self.super_admin)
        self.assertEqual(self.client.patch(url, {"publisher": "SA OK"}, format="json").status_code, 200)
        self.assertEqual(self.client.patch(admin_url, {"publisher": "SA Detail OK"}, format="json").status_code, 200)

    def test_faculty_and_admin_updates_share_embedding_sync_and_skip_unchanged(self):
        url = f"/api/v1/publications/{self.pub.id}/"
        admin_url = f"/api/v1/publications/admin/{self.pub.id}/"
        emb = PublicationEmbedding.objects.get(publication=self.pub)
        prev_hash = emb.content_hash

        # 1. Faculty updates each embedding-relevant field -> regenerates & updates hash/model
        self.client.force_authenticate(user=self.u_approved)
        for payload in (
            {"title": "Canonical Metadata Sync Study v2"},
            {"abstract": "Expanded abstract with evaluation results."},
            {"keywords": ["Transformers", "Embeddings"]},
            {"venue_name": "EMNLP"},
        ):
            with (
                patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
                self.captureOnCommitCallbacks(execute=True),
            ):
                res = self.client.patch(url, payload, format="json")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(mock_gen.call_count, 1, f"Expected sync call for faculty edit {payload}")
            self.pub.refresh_from_db()
            emb.refresh_from_db()
            expected_hash = compute_content_hash(build_publication_embedding_text(self.pub))
            self.assertEqual(emb.content_hash, expected_hash)
            self.assertNotEqual(emb.content_hash, prev_hash)
            self.assertEqual(emb.model_name, MODEL_NAME)
            self.assertEqual(len(emb.embedding), 384)
            prev_hash = emb.content_hash

        # 2. Faculty updates non-embedding fields & semantically identical keywords -> zero HTTP calls
        for noop_payload in (
            {"publisher": "Springer"},
            {"publication_year": 2026},
            {"doi": "10.1145/meta.sync.2026"},
            {"paper_url": "https://example.org/paper"},
            {"source_url": "https://openalex.org/W999999"},
            {"keywords": ["Transformers", "  Embeddings  ", "transformers"]},
            {"title": "Canonical Metadata Sync Study v2"},
        ):
            with (
                patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
                self.captureOnCommitCallbacks(execute=True),
            ):
                res = self.client.patch(url, noop_payload, format="json")
            self.assertEqual(res.status_code, 200)
            mock_gen.assert_not_called()

        # 3. Admin PATCH via BOTH endpoints triggers the exact same sync path on relevant changes
        self.client.force_authenticate(user=self.ce_admin)
        for endpoint, payload in (
            (admin_url, {"abstract": "Admin detail updated abstract."}),
            (url, {"venue_name": "NeurIPS"}),
        ):
            with (
                patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
                self.captureOnCommitCallbacks(execute=True),
            ):
                res = self.client.patch(endpoint, payload, format="json")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(mock_gen.call_count, 1)
            self.pub.refresh_from_db()
            emb.refresh_from_db()
            self.assertEqual(
                emb.content_hash,
                compute_content_hash(build_publication_embedding_text(self.pub)),
            )
            self.assertEqual(emb.model_name, MODEL_NAME)

        # Admin non-embedding edit skips HTTP call
        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.patch(admin_url, {"publisher": "MIT Press"}, format="json")
        self.assertEqual(res.status_code, 200)
        mock_gen.assert_not_called()

        # 4. Model mismatch in stored embedding triggers regeneration
        PublicationEmbedding.objects.filter(pk=emb.pk).update(model_name="old-model-v0")
        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.patch(url, {"publisher": "Elsevier"}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(mock_gen.call_count, 1)
        emb.refresh_from_db()
        self.assertEqual(emb.model_name, MODEL_NAME)

    def test_embedding_failure_keeps_metadata_and_does_not_mark_stale_hash_current(self):
        url = f"/api/v1/publications/{self.pub.id}/"
        admin_url = f"/api/v1/publications/admin/{self.pub.id}/"
        emb = PublicationEmbedding.objects.get(publication=self.pub)
        stale_hash = emb.content_hash

        # Faculty edit while NLP is down: metadata saves, API succeeds, old hash preserved (≠ new hash)
        self.client.force_authenticate(user=self.u_approved)
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("NLP unavailable", code="connection_error"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.patch(url, {"abstract": "Faculty edit during outage."}, format="json")
        self.assertEqual(res.status_code, 200)
        self.pub.refresh_from_db()
        self.assertEqual(self.pub.abstract, "Faculty edit during outage.")
        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, stale_hash)
        self.assertNotEqual(
            emb.content_hash,
            compute_content_hash(build_publication_embedding_text(self.pub)),
        )

        # Admin edit while NLP times out: same safe behavior
        self.client.force_authenticate(user=self.ce_admin)
        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("timeout", code="timeout"),
            ),
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.patch(admin_url, {"venue_name": "ICLR"}, format="json")
        self.assertEqual(res.status_code, 200)
        self.pub.refresh_from_db()
        self.assertEqual(self.pub.venue_name, "ICLR")
        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, stale_hash)
        new_expected_hash = compute_content_hash(build_publication_embedding_text(self.pub))
        self.assertNotEqual(emb.content_hash, new_expected_hash)

        # Recovery: sync_publication_embedding detects stale hash and refreshes it cleanly
        with patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen:
            status = sync_publication_embedding(self.pub.id)
        self.assertEqual(status, "updated")
        self.assertEqual(mock_gen.call_count, 1)
        emb.refresh_from_db()
        self.assertEqual(emb.content_hash, new_expected_hash)
        self.assertEqual(emb.model_name, MODEL_NAME)

    def test_locked_faculty_recheck_blocks_concurrent_unlink(self):
        from rest_framework.exceptions import PermissionDenied

        from .services import _lock_publication_for_faculty

        # Simulate faculty association already removed before lock acquisition
        PublicationAuthor.objects.filter(publication=self.pub, faculty=self.fac_approved).delete()
        with transaction.atomic():
            with self.assertRaises(PermissionDenied):
                _lock_publication_for_faculty(self.pub.id, self.u_approved)

    def test_missing_embedding_is_healed_on_metadata_patch(self):
        PublicationEmbedding.objects.filter(publication=self.pub).delete()
        self.client.force_authenticate(user=self.u_approved)
        with (
            patch("publications.embedding_sync.generate_embeddings", side_effect=_fake_generate) as mock_gen,
            self.captureOnCommitCallbacks(execute=True),
        ):
            res = self.client.patch(
                f"/api/v1/publications/{self.pub.id}/",
                {"publisher": "Heal Trigger Press"},
                format="json",
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(mock_gen.call_count, 1)
        emb = PublicationEmbedding.objects.get(publication=self.pub)
        self.assertEqual(
            emb.content_hash,
            compute_content_hash(build_publication_embedding_text(self.pub)),
        )
        self.assertEqual(emb.model_name, MODEL_NAME)
