"""Phase 4A.4.2 tests: PublicationDuplicateDecision model, DB constraints, and invariants."""

from __future__ import annotations

import uuid

from django.db import IntegrityError, transaction
from django.test import TestCase

from accounts.models import User, UserRole
from publications.models import (
    DuplicateDecision,
    DuplicateWorkflowStatus,
    MetadataSource,
    Publication,
    PublicationDuplicateDecision,
)


class PublicationDuplicateDecisionModelTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            email="ddm.admin@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        p1 = Publication.objects.create(
            title="Pair Publication One",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        p2 = Publication.objects.create(
            title="Pair Publication Two",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        p3 = Publication.objects.create(
            title="Pair Publication Three",
            publication_year=2025,
            metadata_source=MetadataSource.MANUAL,
        )
        self.pub_a, self.pub_b, self.pub_c = sorted([p1, p2, p3], key=lambda p: str(p.id))

    def _create_base(self, **overrides):
        defaults = {
            "publication_a": self.pub_a,
            "publication_b": self.pub_b,
            "publication_a_uuid": self.pub_a.id,
            "publication_b_uuid": self.pub_b.id,
            "decision": DuplicateDecision.NEEDS_REVIEW,
            "workflow_status": DuplicateWorkflowStatus.PENDING,
            "reported_by": self.user,
            "decision_history": [
                {"seq": 1, "action": "REPORTED", "to_decision": "NEEDS_REVIEW"}
            ],
        }
        defaults.update(overrides)
        return PublicationDuplicateDecision.objects.create(**defaults)

    def test_valid_creation_and_deletion_survival_with_set_null(self):
        rec = self._create_base(
            decision=DuplicateDecision.CONFIRMED_DUPLICATE,
            workflow_status=DuplicateWorkflowStatus.RESOLVED,
            canonical_publication=self.pub_b,
            canonical_publication_uuid=self.pub_b.id,
            department_ids=[str(uuid.uuid4())],
            evidence_snapshot={"summary": "Exact DOI match"},
        )
        pub_a_id = self.pub_a.id
        pub_b_id = self.pub_b.id
        self.pub_a.delete()

        rec.refresh_from_db()
        self.assertIsNone(rec.publication_a)
        self.assertEqual(rec.publication_a_uuid, pub_a_id)
        self.assertEqual(rec.publication_b_uuid, pub_b_id)
        self.assertEqual(rec.canonical_publication_uuid, pub_b_id)
        self.assertEqual(rec.evidence_snapshot, {"summary": "Exact DOI match"})

    def test_unique_pair_and_ordered_pair_constraints(self):
        self._create_base()

        # Duplicate pair rejected
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                self._create_base()

        # Reversed ordering rejected
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.create(
                    publication_a=self.pub_b,
                    publication_b=self.pub_a,
                    publication_a_uuid=self.pub_b.id,
                    publication_b_uuid=self.pub_a.id,
                    decision=DuplicateDecision.NEEDS_REVIEW,
                    workflow_status=DuplicateWorkflowStatus.PENDING,
                )

        # Self-pair rejected
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.create(
                    publication_a=self.pub_a,
                    publication_b=self.pub_a,
                    publication_a_uuid=self.pub_a.id,
                    publication_b_uuid=self.pub_a.id,
                    decision=DuplicateDecision.NEEDS_REVIEW,
                    workflow_status=DuplicateWorkflowStatus.PENDING,
                )

    def test_decision_workflow_status_sync_constraint(self):
        # Mismatched decision/status pairs must fail at DB layer
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                self._create_base(
                    decision=DuplicateDecision.NEEDS_REVIEW,
                    workflow_status=DuplicateWorkflowStatus.RESOLVED,
                )

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                self._create_base(
                    decision=DuplicateDecision.DEFERRED,
                    workflow_status=DuplicateWorkflowStatus.PENDING,
                )

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                self._create_base(
                    decision=DuplicateDecision.CONFIRMED_DISTINCT,
                    workflow_status=DuplicateWorkflowStatus.PENDING,
                )

    def test_canonical_publication_uuid_constraint_and_auto_clear(self):
        # Raw DB constraint: CONFIRMED_DUPLICATE without canonical_publication_uuid -> IntegrityError
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.bulk_create(
                    [
                        PublicationDuplicateDecision(
                            publication_a=self.pub_a,
                            publication_b=self.pub_b,
                            publication_a_uuid=self.pub_a.id,
                            publication_b_uuid=self.pub_b.id,
                            canonical_publication=None,
                            canonical_publication_uuid=None,
                            decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                            workflow_status=DuplicateWorkflowStatus.RESOLVED,
                        )
                    ]
                )

        # Raw DB constraint: CONFIRMED_DUPLICATE with unrelated canonical_publication_uuid (pub_c) -> IntegrityError
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.bulk_create(
                    [
                        PublicationDuplicateDecision(
                            publication_a=self.pub_a,
                            publication_b=self.pub_b,
                            publication_a_uuid=self.pub_a.id,
                            publication_b_uuid=self.pub_b.id,
                            canonical_publication=self.pub_c,
                            canonical_publication_uuid=self.pub_c.id,
                            decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                            workflow_status=DuplicateWorkflowStatus.RESOLVED,
                        )
                    ]
                )

        # Non-CONFIRMED_DUPLICATE with canonical_publication_uuid in raw INSERT -> rejected by DB constraint
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.bulk_create(
                    [
                        PublicationDuplicateDecision(
                            publication_a=self.pub_a,
                            publication_b=self.pub_b,
                            publication_a_uuid=self.pub_a.id,
                            publication_b_uuid=self.pub_b.id,
                            canonical_publication=self.pub_a,
                            canonical_publication_uuid=self.pub_a.id,
                            decision=DuplicateDecision.CONFIRMED_DISTINCT,
                            workflow_status=DuplicateWorkflowStatus.RESOLVED,
                        )
                    ]
                )

        # save(update_fields=...) clears canonical fields in DB when leaving CONFIRMED_DUPLICATE
        rec = self._create_base(
            decision=DuplicateDecision.CONFIRMED_DUPLICATE,
            workflow_status=DuplicateWorkflowStatus.RESOLVED,
            canonical_publication=self.pub_a,
            canonical_publication_uuid=self.pub_a.id,
        )
        rec.decision = DuplicateDecision.REOPENED
        rec.workflow_status = DuplicateWorkflowStatus.PENDING
        rec.save(update_fields=["decision", "workflow_status"])
        rec.refresh_from_db()
        self.assertIsNone(rec.canonical_publication)
        self.assertIsNone(rec.canonical_publication_uuid)

    def test_canonical_fk_and_uuid_consistency_validation(self):
        # Creating CONFIRMED_DUPLICATE without canonical_publication FK -> rejected
        with self.assertRaises(ValueError):
            self._create_base(
                decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                workflow_status=DuplicateWorkflowStatus.RESOLVED,
                canonical_publication=None,
                canonical_publication_uuid=self.pub_a.id,
            )

        # Mismatched FK (pub_b) and canonical_publication_uuid (pub_a) -> rejected
        with self.assertRaises(ValueError):
            self._create_base(
                decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                workflow_status=DuplicateWorkflowStatus.RESOLVED,
                canonical_publication=self.pub_b,
                canonical_publication_uuid=self.pub_a.id,
            )

        # Unrelated canonical_publication (pub_c) matching neither pair UUID -> rejected
        with self.assertRaises(ValueError):
            self._create_base(
                decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                workflow_status=DuplicateWorkflowStatus.RESOLVED,
                canonical_publication=self.pub_c,
                canonical_publication_uuid=self.pub_c.id,
            )

        # On update, clearing FK while referenced canonical publication still exists -> rejected
        rec = self._create_base(
            decision=DuplicateDecision.CONFIRMED_DUPLICATE,
            workflow_status=DuplicateWorkflowStatus.RESOLVED,
            canonical_publication=self.pub_b,
            canonical_publication_uuid=self.pub_b.id,
        )
        rec.canonical_publication = None
        with self.assertRaises(ValueError):
            rec.save()

        # After canonical publication is deleted, NULL FK with preserved UUID is allowed
        pub_b_id = self.pub_b.id
        self.pub_b.delete()
        rec.refresh_from_db()
        self.assertIsNone(rec.canonical_publication)
        self.assertEqual(rec.canonical_publication_uuid, pub_b_id)
        rec.notes = "Updated note after canonical deletion"
        rec.save()
        rec.refresh_from_db()
        self.assertIsNone(rec.canonical_publication)
        self.assertEqual(rec.canonical_publication_uuid, pub_b_id)

    def test_append_only_prefix_history_and_immutable_uuids(self):
        rec = self._create_base()

        # Appending preserves prefix and succeeds
        rec.decision_history = [
            *rec.decision_history,
            {"seq": 2, "action": "DEFERRED", "to_decision": "DEFERRED"},
        ]
        rec.decision = DuplicateDecision.DEFERRED
        rec.workflow_status = DuplicateWorkflowStatus.DEFERRED
        rec.save()

        # Shortening history rejected
        rec.decision_history = rec.decision_history[:1]
        with self.assertRaises(ValueError):
            rec.save()

        # Mutating an existing entry in-place while keeping length rejected
        rec.refresh_from_db()
        mutated = [dict(e) for e in rec.decision_history]
        mutated[0]["action"] = "TAMPERED"
        rec.decision_history = mutated
        with self.assertRaises(ValueError):
            rec.save()

        # Reordering existing entries rejected
        rec.refresh_from_db()
        rec.decision_history = list(reversed(rec.decision_history))
        with self.assertRaises(ValueError):
            rec.save()

        # Changing immutable pair UUID rejected
        rec.refresh_from_db()
        rec.publication_a_uuid = self.pub_c.id
        with self.assertRaises(ValueError):
            rec.save()

    def test_publication_fk_and_uuid_snapshot_consistency(self):
        # Model-level validation rejects mismatched publication_a FK
        with self.assertRaises(ValueError):
            self._create_base(
                publication_a=self.pub_c,
                publication_a_uuid=self.pub_a.id,
            )

        # Model-level validation rejects mismatched publication_b FK
        with self.assertRaises(ValueError):
            self._create_base(
                publication_b=self.pub_c,
                publication_b_uuid=self.pub_b.id,
            )

        # Raw DB constraint (bulk_create) rejects mismatched publication_a FK
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.bulk_create(
                    [
                        PublicationDuplicateDecision(
                            publication_a=self.pub_c,
                            publication_b=self.pub_b,
                            publication_a_uuid=self.pub_a.id,
                            publication_b_uuid=self.pub_b.id,
                            decision=DuplicateDecision.NEEDS_REVIEW,
                            workflow_status=DuplicateWorkflowStatus.PENDING,
                        )
                    ]
                )

        # Raw DB constraint (bulk_create) rejects mismatched publication_b FK
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                PublicationDuplicateDecision.objects.bulk_create(
                    [
                        PublicationDuplicateDecision(
                            publication_a=self.pub_a,
                            publication_b=self.pub_c,
                            publication_a_uuid=self.pub_a.id,
                            publication_b_uuid=self.pub_b.id,
                            decision=DuplicateDecision.NEEDS_REVIEW,
                            workflow_status=DuplicateWorkflowStatus.PENDING,
                        )
                    ]
                )

        # Valid pair creation followed by deleting publication_b preserves UUID snapshot
        rec = self._create_base()
        pub_a_id = self.pub_a.id
        pub_b_id = self.pub_b.id
        self.pub_b.delete()
        rec.refresh_from_db()
        self.assertEqual(rec.publication_a_id, pub_a_id)
        self.assertEqual(rec.publication_a_uuid, pub_a_id)
        self.assertIsNone(rec.publication_b)
        self.assertEqual(rec.publication_b_uuid, pub_b_id)
