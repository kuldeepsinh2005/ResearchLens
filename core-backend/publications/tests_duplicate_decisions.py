"""Phase 4A.4.3 tests: duplicate decision service layer, merge integration, and concurrency."""

from __future__ import annotations

import threading
import uuid

from unittest.mock import patch

from django.db import close_old_connections, transaction
from django.test import TestCase, TransactionTestCase
from rest_framework.exceptions import NotFound, ValidationError

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.deduplication import merge_publications
from publications.duplicate_decisions import (
    MAX_CANONICAL_CHAIN_DEPTH,
    canonicalize_pair_uuids,
    confirm_distinct,
    confirm_duplicate_and_merge,
    defer_decision,
    reopen_decision,
    report_duplicate_pair,
    resolve_canonical_chain,
)
from publications.models import (
    ApprovalStatus,
    DuplicateDecision,
    DuplicateWorkflowStatus,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
)


def _make_pub(title: str, *, doi: str | None = None, year: int = 2025, venue: str = "COMS2") -> Publication:
    return Publication.objects.create(
        title=title,
        doi=doi,
        publication_year=year,
        venue_name=venue,
        metadata_source=MetadataSource.OPENALEX,
    )


class DuplicateDecisionServiceTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="dd.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.user_a = User.objects.create_user(
            email="dd.alice@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_a = FacultyProfile.objects.create(
            user=self.user_a, department=self.dept_ce, full_name="Alice Patel", designation="Professor"
        )
        self.user_b = User.objects.create_user(
            email="dd.bob@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_b = FacultyProfile.objects.create(
            user=self.user_b, department=self.dept_it, full_name="Bob Mehta", designation="Associate Professor"
        )

        self.pub_a = _make_pub("Keystroke Dynamics and Behavioral Biometrics via Deep Learning")
        self.pub_b = _make_pub("Keystroke Dynamics and Behavioral Biometrics via Deep Learnings")
        self.pub_c = _make_pub("Keystroke Dynamics and Behavioral Biometrics via Deep Learning!")
        self.pub_d = _make_pub("Completely Unrelated Paper on Smart Grids", venue="IEEE TSG")

        # Approved non-removed CE author on pub_a
        PublicationAuthor.objects.create(
            publication=self.pub_a,
            faculty=self.fac_a,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        # PENDING IT author on pub_b (must NOT contribute to department_ids!)
        PublicationAuthor.objects.create(
            publication=self.pub_b,
            faculty=self.fac_b,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_c,
            faculty=None,
            author_name="Alice Patel",
            author_position=1,
            approval_status=None,
        )

    def test_report_ordering_safe_snapshot_and_department_visibility(self):
        # Self-pair rejected
        with self.assertRaises(ValidationError):
            report_duplicate_pair(
                publication_a_id=self.pub_a.id,
                publication_b_id=self.pub_a.id,
                actor_user=self.user_a,
            )

        rec, created = report_duplicate_pair(
            publication_a_id=self.pub_b.id,
            publication_b_id=self.pub_a.id,
            actor_user=self.user_a,
            notes="Looks very similar",
        )
        self.assertTrue(created)
        low, high = canonicalize_pair_uuids(self.pub_a.id, self.pub_b.id)
        self.assertEqual(rec.publication_a_uuid, low)
        self.assertEqual(rec.publication_b_uuid, high)
        self.assertEqual(rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.PENDING)
        # Only APPROVED, non-removed CE author contributes; PENDING IT author excluded!
        self.assertEqual(rec.department_ids, [str(self.dept_ce.id)])

        # Safe snapshot must never expose faculty_profile_id, approval_status, or is_removed
        snap_str = str(rec.evidence_snapshot)
        self.assertNotIn("faculty_profile_id", snap_str)
        self.assertNotIn("approval_status", snap_str)
        self.assertNotIn("is_removed", snap_str)
        self.assertNotIn(str(self.fac_a.id), snap_str)
        self.assertNotIn(str(self.fac_b.id), snap_str)

        # Reporting in reversed order returns the same row without duplicating
        rec2, created2 = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_b,
            notes="Second report",
        )
        self.assertFalse(created2)
        self.assertEqual(rec2.id, rec.id)
        self.assertEqual(len(rec2.decision_history), 2)

    def test_transitions_reopen_requires_notes_and_reports_do_not_overwrite_resolved(self):
        rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_a,
        )

        # Defer
        rec = defer_decision(
            decision_id=rec.id,
            actor_user=self.super_admin,
            notes="Wait for proceedings PDF",
            expected_decision=DuplicateDecision.NEEDS_REVIEW,
        )
        self.assertEqual(rec.decision, DuplicateDecision.DEFERRED)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.DEFERRED)

        # Stale expected_decision rejected
        with self.assertRaises(ValidationError):
            confirm_distinct(
                decision_id=rec.id,
                actor_user=self.super_admin,
                expected_decision=DuplicateDecision.NEEDS_REVIEW,
            )

        # Report against DEFERRED appends REPORT_RECEIVED without changing status
        rec, created = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_b,
            notes="Re-reporting deferred",
        )
        self.assertFalse(created)
        self.assertEqual(rec.decision, DuplicateDecision.DEFERRED)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.DEFERRED)
        self.assertEqual(rec.decision_history[-1]["action"], "REPORT_RECEIVED")

        # Reopen from DEFERRED (notes optional) -> REOPENED / PENDING
        rec = reopen_decision(decision_id=rec.id, actor_user=self.super_admin)
        self.assertEqual(rec.decision, DuplicateDecision.REOPENED)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.PENDING)

        # Confirm distinct
        rec = confirm_distinct(
            decision_id=rec.id,
            actor_user=self.super_admin,
            notes="Distinct conference versions",
        )
        self.assertEqual(rec.decision, DuplicateDecision.CONFIRMED_DISTINCT)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.RESOLVED)

        # Report against RESOLVED appends REPORT_RECEIVED without reopening/overwriting
        prev_decided_at = rec.decided_at
        rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_b,
            notes="Still looks similar",
        )
        self.assertEqual(rec.decision, DuplicateDecision.CONFIRMED_DISTINCT)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.RESOLVED)
        self.assertEqual(rec.decided_at, prev_decided_at)
        self.assertEqual(rec.decision_history[-1]["action"], "REPORT_RECEIVED")

        # Reopen CONFIRMED_DISTINCT without notes -> rejected
        with self.assertRaises(ValidationError):
            reopen_decision(decision_id=rec.id, actor_user=self.super_admin, notes="   ")

        # Reopen CONFIRMED_DISTINCT with notes -> succeeds & keeps full prefix history
        prev_len = len(rec.decision_history)
        rec = reopen_decision(
            decision_id=rec.id,
            actor_user=self.super_admin,
            notes="New DOI evidence found",
        )
        self.assertEqual(rec.decision, DuplicateDecision.REOPENED)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.PENDING)
        self.assertEqual(len(rec.decision_history), prev_len + 1)
        self.assertTrue(any(e["action"] == "CONFIRMED_DISTINCT" for e in rec.decision_history))

    def test_confirmed_distinct_blocks_both_direct_merge_and_resolver_merge(self):
        rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_a,
        )
        confirm_distinct(decision_id=rec.id, actor_user=self.super_admin, notes="Distinct")

        with self.assertRaises(ValidationError):
            confirm_duplicate_and_merge(
                decision_id=rec.id,
                canonical_publication_id=self.pub_b.id,
                actor_user=self.super_admin,
            )

        with self.assertRaises(ValidationError):
            merge_publications(
                source_publication_id=self.pub_a.id,
                target_publication_id=self.pub_b.id,
                user=self.super_admin,
            )

        # Both publications remain intact
        self.assertTrue(Publication.objects.filter(pk=self.pub_a.id).exists())
        self.assertTrue(Publication.objects.filter(pk=self.pub_b.id).exists())

        # Reopen with reason -> merge now succeeds!
        reopen_decision(decision_id=rec.id, actor_user=self.super_admin, notes="Confirmed same paper")
        res = confirm_duplicate_and_merge(
            decision_id=rec.id,
            canonical_publication_id=self.pub_b.id,
            actor_user=self.super_admin,
            notes="Merging into B",
        )
        self.assertEqual(res["target_publication_id"], str(self.pub_b.id))
        self.assertFalse(Publication.objects.filter(pk=self.pub_a.id).exists())
        rec.refresh_from_db()
        self.assertEqual(rec.decision, DuplicateDecision.CONFIRMED_DUPLICATE)
        self.assertEqual(rec.canonical_publication_uuid, self.pub_b.id)
        self.assertEqual(rec.canonical_publication_id, self.pub_b.id)
        self.assertIsNone(rec.publication_a if rec.publication_a_uuid == self.pub_a.id else rec.publication_b)
        self.assertEqual(rec.department_ids, [str(self.dept_ce.id)])

    def test_merge_supersedes_unresolved_reevaluates_target_and_preserves_resolved(self):
        # Create A-C (unresolved) and B-D (already CONFIRMED_DISTINCT)
        ac_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_c.id,
            actor_user=self.user_a,
        )
        bd_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_b.id,
            publication_b_id=self.pub_d.id,
            actor_user=self.user_a,
        )
        confirm_distinct(decision_id=bd_rec.id, actor_user=self.super_admin, notes="Distinct")

        # Also create an existing A-D (unresolved) to verify D is skipped or stays distinct on B-D
        ad_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_d.id,
            actor_user=self.user_a,
        )

        # Merge A -> B (pub_a has APPROVED CE author, pub_b has PENDING IT author)
        pub_a_id = self.pub_a.id
        res = merge_publications(
            source_publication_id=pub_a_id,
            target_publication_id=self.pub_b.id,
            user=self.super_admin,
        )
        self.assertIn(str(ac_rec.id), res["superseded_decision_ids"])
        self.assertIn(str(ad_rec.id), res["superseded_decision_ids"])

        ac_rec.refresh_from_db()
        self.assertEqual(ac_rec.decision, DuplicateDecision.SUPERSEDED)
        self.assertEqual(ac_rec.workflow_status, DuplicateWorkflowStatus.RESOLVED)
        self.assertEqual(
            ac_rec.decision_history[-1]["superseded_by_canonical_uuid"],
            str(self.pub_b.id),
        )

        # B-D CONFIRMED_DISTINCT must remain untouched!
        bd_rec.refresh_from_db()
        self.assertEqual(bd_rec.decision, DuplicateDecision.CONFIRMED_DISTINCT)
        self.assertEqual(bd_rec.workflow_status, DuplicateWorkflowStatus.RESOLVED)

        # B-C was created as NEEDS_REVIEW / PENDING by merge re-evaluation
        low_bc, high_bc = canonicalize_pair_uuids(self.pub_b.id, self.pub_c.id)
        bc_rec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_bc, publication_b_uuid=high_bc
        )
        self.assertEqual(bc_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(bc_rec.workflow_status, DuplicateWorkflowStatus.PENDING)
        self.assertEqual(bc_rec.decision_history[0]["action"], "AUTO_REEVALUATED")

        # PublicationAuthor states preserved exactly
        self.assertEqual(
            PublicationAuthor.objects.get(publication=self.pub_b, faculty=self.fac_a).approval_status,
            ApprovalStatus.APPROVED,
        )
        self.assertEqual(
            PublicationAuthor.objects.get(publication=self.pub_b, faculty=self.fac_b).approval_status,
            ApprovalStatus.PENDING,
        )

    def test_merge_rollback_on_doi_conflict_leaves_decisions_untouched(self):
        self.pub_a.doi = "10.1000/conflict-a"
        self.pub_a.save()
        self.pub_b.doi = "10.1000/conflict-b"
        self.pub_b.save()

        ab_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_a,
        )
        ac_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_c.id,
            actor_user=self.user_a,
        )

        with self.assertRaises(ValidationError):
            merge_publications(
                source_publication_id=self.pub_a.id,
                target_publication_id=self.pub_b.id,
                user=self.super_admin,
            )

        ab_rec.refresh_from_db()
        ac_rec.refresh_from_db()
        self.assertEqual(ab_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(ac_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertTrue(Publication.objects.filter(pk=self.pub_a.id).exists())

    def test_orphaned_candidate_superseded_and_skipped_without_error(self):
        ac_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_c.id,
            actor_user=self.user_a,
        )
        # Independently delete C with no canonical survivor
        PublicationAuthor.objects.filter(publication=self.pub_c).delete()
        pub_c_id = self.pub_c.id
        self.pub_c.delete()

        status, survivor = resolve_canonical_chain(pub_c_id)
        self.assertEqual((status, survivor), ("NO_MAPPING", None))

        res = merge_publications(
            source_publication_id=self.pub_a.id,
            target_publication_id=self.pub_b.id,
            user=self.super_admin,
        )
        self.assertIn(str(ac_rec.id), res["superseded_decision_ids"])
        self.assertEqual(res["reevaluated_decision_ids"], [])
        ac_rec.refresh_from_db()
        self.assertEqual(ac_rec.decision, DuplicateDecision.SUPERSEDED)

    def test_canonical_cycle_aborts_merge_and_rolls_back(self):
        pub_e = _make_pub("Cycle Node E")
        # Create an unresolved A-C decision
        ac_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_c.id,
            actor_user=self.user_a,
        )
        # Delete C and E to simulate orphaned/corrupt cyclic CONFIRMED_DUPLICATE chain C -> E -> C
        PublicationAuthor.objects.filter(publication=self.pub_c).delete()
        c_id = self.pub_c.id
        e_id = pub_e.id
        self.pub_c.delete()
        pub_e.delete()

        low_ce, high_ce = canonicalize_pair_uuids(c_id, e_id)
        pub_f = _make_pub("Cycle Node F")
        f_id = pub_f.id
        pub_f.delete()
        low_ef, high_ef = canonicalize_pair_uuids(e_id, f_id)
        low_fc, high_fc = canonicalize_pair_uuids(f_id, c_id)

        PublicationDuplicateDecision.objects.bulk_create(
            [
                PublicationDuplicateDecision(
                    publication_a_uuid=low_ce,
                    publication_b_uuid=high_ce,
                    canonical_publication_uuid=e_id,
                    decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                    workflow_status=DuplicateWorkflowStatus.RESOLVED,
                ),
                PublicationDuplicateDecision(
                    publication_a_uuid=low_ef,
                    publication_b_uuid=high_ef,
                    canonical_publication_uuid=f_id,
                    decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                    workflow_status=DuplicateWorkflowStatus.RESOLVED,
                ),
                PublicationDuplicateDecision(
                    publication_a_uuid=low_fc,
                    publication_b_uuid=high_fc,
                    canonical_publication_uuid=c_id,
                    decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                    workflow_status=DuplicateWorkflowStatus.RESOLVED,
                ),
            ]
        )

        self.assertEqual(resolve_canonical_chain(c_id), ("CYCLE", None))

        with self.assertRaises(ValidationError) as ctx:
            merge_publications(
                source_publication_id=self.pub_a.id,
                target_publication_id=self.pub_b.id,
                user=self.super_admin,
            )
        self.assertIn("cycle", str(ctx.exception).lower())
        ac_rec.refresh_from_db()
        self.assertEqual(ac_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertTrue(Publication.objects.filter(pk=self.pub_a.id).exists())
        self.assertTrue(Publication.objects.filter(pk=self.pub_b.id).exists())

    def test_canonical_depth_limit_aborts_merge_and_rolls_back(self):
        ac_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_c.id,
            actor_user=self.user_a,
        )
        PublicationAuthor.objects.filter(publication=self.pub_c).delete()
        prev_id = self.pub_c.id
        self.pub_c.delete()

        rows = []
        for _ in range(MAX_CANONICAL_CHAIN_DEPTH + 2):
            next_id = uuid.uuid4()
            low, high = canonicalize_pair_uuids(prev_id, next_id)
            rows.append(
                PublicationDuplicateDecision(
                    publication_a_uuid=low,
                    publication_b_uuid=high,
                    canonical_publication_uuid=next_id,
                    decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                    workflow_status=DuplicateWorkflowStatus.RESOLVED,
                )
            )
            prev_id = next_id
        PublicationDuplicateDecision.objects.bulk_create(rows)

        self.assertEqual(resolve_canonical_chain(ac_rec.publication_b_uuid if ac_rec.publication_a_uuid == self.pub_a.id else ac_rec.publication_a_uuid), ("DEPTH_LIMIT", None))

        with self.assertRaises(ValidationError) as ctx:
            merge_publications(
                source_publication_id=self.pub_a.id,
                target_publication_id=self.pub_b.id,
                user=self.super_admin,
            )
        self.assertIn("depth", str(ctx.exception).lower())
        ac_rec.refresh_from_db()
        self.assertEqual(ac_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertTrue(Publication.objects.filter(pk=self.pub_a.id).exists())

    def test_ambiguous_author_reconciliation_rolls_back_all_decision_writes(self):
        # Set up target pub_b with two ambiguous unlinked external slots matching Alice Patel
        PublicationAuthor.objects.create(
            publication=self.pub_b,
            faculty=None,
            author_name="Alice Patel",
            author_position=2,
            approval_status=None,
        )
        PublicationAuthor.objects.create(
            publication=self.pub_b,
            faculty=None,
            author_name="Dr. Alice Patel",
            author_position=3,
            approval_status=None,
        )

        ab_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_b.id,
            actor_user=self.user_a,
        )
        ac_rec, _ = report_duplicate_pair(
            publication_a_id=self.pub_a.id,
            publication_b_id=self.pub_c.id,
            actor_user=self.user_a,
        )
        ab_hist_before = list(ab_rec.decision_history)
        ac_hist_before = list(ac_rec.decision_history)
        pub_count_before = Publication.objects.count()
        author_count_before = PublicationAuthor.objects.count()
        decision_count_before = PublicationDuplicateDecision.objects.count()

        with self.assertRaises(ValidationError) as ctx:
            merge_publications(
                source_publication_id=self.pub_a.id,
                target_publication_id=self.pub_b.id,
                user=self.super_admin,
            )
        self.assertIn("authors", ctx.exception.detail)

        ab_rec.refresh_from_db()
        ac_rec.refresh_from_db()
        self.assertEqual(ab_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(ab_rec.decision_history, ab_hist_before)
        self.assertEqual(ac_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(ac_rec.decision_history, ac_hist_before)
        self.assertEqual(Publication.objects.count(), pub_count_before)
        self.assertEqual(PublicationAuthor.objects.count(), author_count_before)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), decision_count_before)
        self.assertTrue(Publication.objects.filter(pk=self.pub_a.id).exists())
        self.assertTrue(
            PublicationAuthor.objects.filter(publication=self.pub_a, faculty=self.fac_a).exists()
        )


class DuplicateDecisionConcurrencyTests(TransactionTestCase):
    def setUp(self):
        self.super_admin = User.objects.create_user(
            email="ddc.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )

    def test_concurrent_report_creates_single_row(self):
        pub_a = _make_pub("Concurrent Report Paper A")
        pub_b = _make_pub("Concurrent Report Paper B")
        barrier = threading.Barrier(4)
        errors: list[Exception] = []
        decision_ids: list[str] = []

        def worker():
            close_old_connections()
            try:
                barrier.wait()
                obj, _ = report_duplicate_pair(
                    publication_a_id=pub_a.id,
                    publication_b_id=pub_b.id,
                    actor_user=self.super_admin,
                    notes="concurrent",
                )
                decision_ids.append(str(obj.id))
            except Exception as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)
            finally:
                close_old_connections()

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(set(decision_ids)), 1)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 1)

    def test_concurrent_merges_a_to_b_and_c_to_d_with_unresolved_ac(self):
        pub_a = _make_pub("Transitive Duplicate Paper via Deep Learning")
        pub_b = _make_pub("Transitive Duplicate Paper via Deep Learning")
        pub_c = _make_pub("Transitive Duplicate Paper via Deep Learnings")
        pub_d = _make_pub("Transitive Duplicate Paper via Deep Learnings")

        ac_rec, _ = report_duplicate_pair(
            publication_a_id=pub_a.id,
            publication_b_id=pub_c.id,
            actor_user=self.super_admin,
        )

        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def merge_worker(src_id, tgt_id):
            close_old_connections()
            try:
                barrier.wait()
                merge_publications(
                    source_publication_id=src_id,
                    target_publication_id=tgt_id,
                    user=self.super_admin,
                )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                close_old_connections()

        t1 = threading.Thread(target=merge_worker, args=(pub_a.id, pub_b.id))
        t2 = threading.Thread(target=merge_worker, args=(pub_c.id, pub_d.id))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(errors, [])
        self.assertFalse(Publication.objects.filter(pk=pub_a.id).exists())
        self.assertFalse(Publication.objects.filter(pk=pub_c.id).exists())
        self.assertTrue(Publication.objects.filter(pk=pub_b.id).exists())
        self.assertTrue(Publication.objects.filter(pk=pub_d.id).exists())

        ac_rec.refresh_from_db()
        self.assertEqual(ac_rec.decision, DuplicateDecision.SUPERSEDED)

        # Surviving transitive pair B-D must be evaluated as NEEDS_REVIEW
        low_bd, high_bd = canonicalize_pair_uuids(pub_b.id, pub_d.id)
        bd_rec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_bd, publication_b_uuid=high_bd
        )
        self.assertEqual(bd_rec.decision, DuplicateDecision.NEEDS_REVIEW)

    def test_concurrent_merges_with_same_source_yield_one_success_and_one_not_found(self):
        pub_a = _make_pub("Same Source A")
        pub_b = _make_pub("Same Source B")
        pub_c = _make_pub("Same Source C")
        barrier = threading.Barrier(2)
        outcomes: list[str] = []

        def merge_worker(tgt_id):
            close_old_connections()
            try:
                barrier.wait()
                merge_publications(
                    source_publication_id=pub_a.id,
                    target_publication_id=tgt_id,
                    user=self.super_admin,
                )
                outcomes.append("OK")
            except NotFound:
                outcomes.append("NOT_FOUND")
            except Exception as exc:  # pragma: no cover
                outcomes.append(f"ERR:{type(exc).__name__}:{exc}")
            finally:
                close_old_connections()

        t1 = threading.Thread(target=merge_worker, args=(pub_b.id,))
        t2 = threading.Thread(target=merge_worker, args=(pub_c.id,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(sorted(outcomes), ["NOT_FOUND", "OK"])
        self.assertFalse(Publication.objects.filter(pk=pub_a.id).exists())

    def test_concurrent_merges_sharing_target_b(self):
        pub_a = _make_pub("Shared Target Paper A")
        pub_b = _make_pub("Shared Target Paper B")
        pub_c = _make_pub("Shared Target Paper C")
        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def merge_worker(src_id):
            close_old_connections()
            try:
                barrier.wait()
                merge_publications(
                    source_publication_id=src_id,
                    target_publication_id=pub_b.id,
                    user=self.super_admin,
                )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                close_old_connections()

        t1 = threading.Thread(target=merge_worker, args=(pub_a.id,))
        t2 = threading.Thread(target=merge_worker, args=(pub_c.id,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(errors, [])
        self.assertFalse(Publication.objects.filter(pk=pub_a.id).exists())
        self.assertFalse(Publication.objects.filter(pk=pub_c.id).exists())
        self.assertTrue(Publication.objects.filter(pk=pub_b.id).exists())
        for src_id in (pub_a.id, pub_c.id):
            low, high = canonicalize_pair_uuids(src_id, pub_b.id)
            dec = PublicationDuplicateDecision.objects.get(
                publication_a_uuid=low, publication_b_uuid=high
            )
            self.assertEqual(dec.decision, DuplicateDecision.CONFIRMED_DUPLICATE)
            self.assertEqual(dec.canonical_publication_uuid, pub_b.id)

    def test_concurrent_confirm_distinct_vs_defer_on_same_pair(self):
        pub_a = _make_pub("Race Distinct vs Defer A")
        pub_b = _make_pub("Race Distinct vs Defer B")
        rec, _ = report_duplicate_pair(
            publication_a_id=pub_a.id,
            publication_b_id=pub_b.id,
            actor_user=self.super_admin,
        )
        barrier = threading.Barrier(2)
        outcomes: list[str] = []

        def run_distinct():
            close_old_connections()
            try:
                barrier.wait()
                confirm_distinct(
                    decision_id=rec.id,
                    actor_user=self.super_admin,
                    notes="Distinct",
                )
                outcomes.append("DISTINCT_OK")
            except ValidationError:
                outcomes.append("DISTINCT_REJECTED")
            finally:
                close_old_connections()

        def run_defer():
            close_old_connections()
            try:
                barrier.wait()
                defer_decision(
                    decision_id=rec.id,
                    actor_user=self.super_admin,
                    notes="Defer",
                )
                outcomes.append("DEFER_OK")
            except ValidationError:
                outcomes.append("DEFER_REJECTED")
            finally:
                close_old_connections()

        t1 = threading.Thread(target=run_distinct)
        t2 = threading.Thread(target=run_defer)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        rec.refresh_from_db()
        # Regardless of winner, CONFIRMED_DISTINCT is always a valid final state (from PENDING or DEFERRED),
        # never overwritten by DEFERRED, and history is strictly append-only.
        self.assertEqual(rec.decision, DuplicateDecision.CONFIRMED_DISTINCT)
        self.assertEqual(rec.workflow_status, DuplicateWorkflowStatus.RESOLVED)
        self.assertIn("DISTINCT_OK", outcomes)
        self.assertIn(
            sorted(outcomes),
            (["DEFER_OK", "DISTINCT_OK"], ["DEFER_REJECTED", "DISTINCT_OK"]),
        )
        seqs = [e["seq"] for e in rec.decision_history]
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))

    def test_concurrent_report_ac_vs_merge_a_to_b(self):
        pub_a = _make_pub("Report vs Merge Paper A")
        pub_b = _make_pub("Report vs Merge Paper B")
        pub_c = _make_pub("Report vs Merge Paper C")
        barrier = threading.Barrier(2)
        report_errors: list[Exception] = []
        merge_errors: list[Exception] = []

        def run_report():
            close_old_connections()
            try:
                barrier.wait()
                report_duplicate_pair(
                    publication_a_id=pub_a.id,
                    publication_b_id=pub_c.id,
                    actor_user=self.super_admin,
                )
            except NotFound:
                # Valid if merge deleted A before report acquired Publication lock
                pass
            except Exception as exc:  # pragma: no cover
                report_errors.append(exc)
            finally:
                close_old_connections()

        def run_merge():
            close_old_connections()
            try:
                barrier.wait()
                merge_publications(
                    source_publication_id=pub_a.id,
                    target_publication_id=pub_b.id,
                    user=self.super_admin,
                )
            except Exception as exc:  # pragma: no cover
                merge_errors.append(exc)
            finally:
                close_old_connections()

        t1 = threading.Thread(target=run_report)
        t2 = threading.Thread(target=run_merge)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(report_errors, [])
        self.assertEqual(merge_errors, [])
        self.assertFalse(Publication.objects.filter(pk=pub_a.id).exists())
        self.assertTrue(Publication.objects.filter(pk=pub_b.id).exists())
        low_ab, high_ab = canonicalize_pair_uuids(pub_a.id, pub_b.id)
        ab_dec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_ab, publication_b_uuid=high_ab
        )
        self.assertEqual(ab_dec.decision, DuplicateDecision.CONFIRMED_DUPLICATE)

    def test_already_merged_candidate_c_to_d_reevaluates_b_d_and_expands_locks(self):
        pub_a = _make_pub("Chain Candidate Paper via Deep Learning")
        pub_b = _make_pub("Chain Candidate Paper via Deep Learning")
        pub_c = _make_pub("Chain Candidate Paper via Deep Learnings")
        pub_d = _make_pub("Chain Candidate Paper via Deep Learnings")

        ac_rec, _ = report_duplicate_pair(
            publication_a_id=pub_a.id,
            publication_b_id=pub_c.id,
            actor_user=self.super_admin,
        )
        # First merge C -> D: supersedes A-C and creates A-D
        merge_publications(
            source_publication_id=pub_c.id,
            target_publication_id=pub_d.id,
            user=self.super_admin,
        )
        self.assertFalse(Publication.objects.filter(pk=pub_c.id).exists())
        ac_rec.refresh_from_db()
        self.assertEqual(ac_rec.decision, DuplicateDecision.SUPERSEDED)

        low_ad, high_ad = canonicalize_pair_uuids(pub_a.id, pub_d.id)
        ad_rec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_ad, publication_b_uuid=high_ad
        )
        self.assertEqual(ad_rec.decision, DuplicateDecision.NEEDS_REVIEW)

        # Merge A -> B: supersedes A-D and re-evaluates B-D
        res = merge_publications(
            source_publication_id=pub_a.id,
            target_publication_id=pub_b.id,
            user=self.super_admin,
        )
        self.assertIn(str(ad_rec.id), res["superseded_decision_ids"])
        self.assertEqual(len(res["reevaluated_decision_ids"]), 1)

        ad_rec.refresh_from_db()
        self.assertEqual(ad_rec.decision, DuplicateDecision.SUPERSEDED)
        low_bd, high_bd = canonicalize_pair_uuids(pub_b.id, pub_d.id)
        bd_rec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_bd, publication_b_uuid=high_bd
        )
        self.assertEqual(bd_rec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(bd_rec.workflow_status, DuplicateWorkflowStatus.PENDING)

    def test_expand_and_retry_path_executes_and_rejects_outer_atomic(self):
        from publications.duplicate_decisions import resolve_canonical_chain as real_resolve

        pub_a = _make_pub("Expand Retry Paper via Deep Learning")
        pub_b = _make_pub("Expand Retry Paper via Deep Learning")
        pub_c = _make_pub("Expand Retry Paper via Deep Learnings")
        pub_d = _make_pub("Expand Retry Paper via Deep Learnings")

        ac_rec, _ = report_duplicate_pair(
            publication_a_id=pub_a.id,
            publication_b_id=pub_c.id,
            actor_user=self.super_admin,
        )
        # Simulate C having been merged into D while A-C is still NEEDS_REVIEW
        # (so D is NOT in the initial unlocked pre-seed of A's unresolved partners).
        c_id = pub_c.id
        pub_c.delete()
        low_cd, high_cd = canonicalize_pair_uuids(c_id, pub_d.id)
        PublicationDuplicateDecision.objects.bulk_create(
            [
                PublicationDuplicateDecision(
                    publication_a=pub_d if low_cd == pub_d.id else None,
                    publication_b=pub_d if high_cd == pub_d.id else None,
                    publication_a_uuid=low_cd,
                    publication_b_uuid=high_cd,
                    canonical_publication=pub_d,
                    canonical_publication_uuid=pub_d.id,
                    decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                    workflow_status=DuplicateWorkflowStatus.RESOLVED,
                )
            ]
        )

        # 1. Calling inside an outer transaction.atomic() must refuse to retry (RuntimeError).
        with self.assertRaises(RuntimeError):
            with transaction.atomic():
                merge_publications(
                    source_publication_id=pub_a.id,
                    target_publication_id=pub_b.id,
                    user=self.super_admin,
                )
        self.assertTrue(Publication.objects.filter(pk=pub_a.id).exists())
        self.assertTrue(Publication.objects.filter(pk=pub_b.id).exists())
        self.assertTrue(Publication.objects.filter(pk=pub_d.id).exists())

        # 2. Calling outside any transaction.atomic() demonstrably runs expand-and-retry
        #    (resolve_canonical_chain called on attempt 1 -> missing D -> attempt 2 with D locked).
        call_count = {"n": 0}

        def counting_resolve(start_id):
            call_count["n"] += 1
            return real_resolve(start_id)

        with patch("publications.duplicate_decisions.resolve_canonical_chain", side_effect=counting_resolve):
            res = merge_publications(
                source_publication_id=pub_a.id,
                target_publication_id=pub_b.id,
                user=self.super_admin,
            )

        self.assertEqual(call_count["n"], 2)
        self.assertIn(str(ac_rec.id), res["superseded_decision_ids"])
        self.assertFalse(Publication.objects.filter(pk=pub_a.id).exists())
        low_bd, high_bd = canonicalize_pair_uuids(pub_b.id, pub_d.id)
        bd_rec = PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low_bd, publication_b_uuid=high_bd
        )
        self.assertEqual(bd_rec.decision, DuplicateDecision.NEEDS_REVIEW)
