"""Phase 4A.5.3 tests: bounded, deterministic, idempotent repository-wide duplicate discovery."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from django.db import close_old_connections
from django.test import TestCase, TransactionTestCase
from rest_framework.exceptions import ValidationError

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.duplicate_decisions import (
    confirm_distinct,
    confirm_duplicate_and_merge,
    defer_decision,
    report_duplicate_pair,
)
from publications.duplicate_scan import (
    MAX_DRY_RUN_PREVIEW_ITEMS,
    MAX_SCAN_BATCH_SIZE,
    scan_repository_duplicates,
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
from publications.serializers import AdminDuplicateDecisionDetailSerializer


def _make_pub(
    title: str,
    *,
    doi: str | None = None,
    year: int = 2025,
    venue: str = "COMS2",
    authors: list[str] | None = None,
) -> Publication:
    pub = Publication.objects.create(
        title=title,
        doi=doi,
        publication_year=year,
        venue_name=venue,
        metadata_source=MetadataSource.OPENALEX,
    )
    for idx, name in enumerate(authors or [], start=1):
        PublicationAuthor.objects.create(
            publication=pub,
            author_name=name,
            author_position=idx,
            faculty=None,
            approval_status=None,
        )
    return pub


class RepositoryDuplicateScanTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.super_admin = User.objects.create_user(
            email="scan.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.fac_user = User.objects.create_user(
            email="scan.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.fac_profile = FacultyProfile.objects.create(
            user=self.fac_user,
            department=self.dept_ce,
            full_name="Alice Patel",
            designation="Professor",
        )

    def _pair_decision(self, pub_x: Publication, pub_y: Publication) -> PublicationDuplicateDecision:
        low, high = (pub_x.id, pub_y.id) if str(pub_x.id) < str(pub_y.id) else (pub_y.id, pub_x.id)
        return PublicationDuplicateDecision.objects.get(
            publication_a_uuid=low, publication_b_uuid=high
        )

    def test_discovers_exact_doi_strong_and_fuzzy_excludes_new_and_self(self):
        # 1. Exact DOI match (bypass DB unique constraint via mock in evaluate_publication_pair)
        pub_doi_a = _make_pub("Quantum Cryptography Methods", doi="10.1000/q-doi", authors=["Alice Patel"])
        pub_doi_b = _make_pub("Quantum Cryptography Methods Revised", doi=None, authors=["Alice Patel"])

        # 2. Strong bibliographic match (same normalized title, year, venue, exact authors)
        pub_strong_a = _make_pub(
            "Deep Learning for Network Intrusion Detection",
            venue="IEEE Access",
            authors=["Alice Patel", "Bob Mehta"],
        )
        pub_strong_b = _make_pub(
            "deep learning for network intrusion detection!",
            venue="IEEE Access",
            authors=["Alice Patel", "Bob Mehta"],
        )

        # 3. Fuzzy duplicate candidate (reordered significant tokens)
        pub_fuzzy_a = _make_pub(
            "Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            venue="CCIS",
            authors=["Alice Patel"],
        )
        pub_fuzzy_b = _make_pub(
            "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
            venue="CCIS",
            authors=["Alice Patel"],
        )

        # 4. Completely unrelated publication (NEW)
        pub_unrelated = _make_pub(
            "Agricultural Soil Moisture Telemetry Using LoRaWAN Sensors",
            venue="Sensors Journal",
            authors=["Charlie Shah"],
        )

        from publications.duplicate_engine import evaluate_publication_pair as real_eval

        def _fake_eval(source_dict, cand_pub):
            ids = {source_dict.get("title"), cand_pub.title}
            if ids == {pub_doi_a.title, pub_doi_b.title}:
                return {
                    "tier": "EXACT_DOI_MATCH",
                    "safe_to_reuse": True,
                    "requires_review": False,
                    "evidence": {"doi_match": "EXACT", "matched_rules": ["DOI_EXACT"]},
                    "summary": "Exact DOI match (simulated).",
                }
            return real_eval(source_dict, cand_pub)

        with patch("publications.duplicate_scan.evaluate_publication_pair", side_effect=_fake_eval):
            result = scan_repository_duplicates(limit=50, initiated_by_user=self.super_admin)

        self.assertEqual(result["scanned_count"], 7)
        self.assertEqual(result["error_count"], 0)
        self.assertFalse(result["has_more"])
        self.assertIsNone(result["next_cursor"])

        # Each matching pair recorded once, self and unrelated excluded
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 3)
        self.assertFalse(
            PublicationDuplicateDecision.objects.filter(
                publication_a_uuid=pub_unrelated.id
            ).exists()
        )
        self.assertFalse(
            PublicationDuplicateDecision.objects.filter(
                publication_b_uuid=pub_unrelated.id
            ).exists()
        )

        strong_dec = self._pair_decision(pub_strong_a, pub_strong_b)
        fuzzy_dec = self._pair_decision(pub_fuzzy_a, pub_fuzzy_b)
        doi_dec = self._pair_decision(pub_doi_a, pub_doi_b)
        self.assertEqual(strong_dec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(fuzzy_dec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertEqual(doi_dec.decision, DuplicateDecision.NEEDS_REVIEW)

        # Automated discovery provenance check
        self.assertIsNone(strong_dec.reported_by)
        self.assertEqual(strong_dec.evidence_snapshot["discovery"]["origin"], "REPOSITORY_SCAN")
        self.assertEqual(
            strong_dec.evidence_snapshot["discovery"]["scan_run_id"], result["scan_run_id"]
        )
        self.assertEqual(
            strong_dec.evidence_snapshot["discovery"]["scan_started_at"], result["scan_started_at"]
        )
        self.assertEqual(strong_dec.decision_history[0]["action"], "SCAN_DISCOVERED")
        self.assertEqual(strong_dec.decision_history[0]["actor_role"], "SYSTEM")
        self.assertEqual(
            strong_dec.decision_history[0]["initiated_by_id"], str(self.super_admin.id)
        )

        # Serializer omits internal initiated_by_id and actor_id
        detail = AdminDuplicateDecisionDetailSerializer(
            strong_dec, context={"request": type("Req", (), {"user": self.super_admin})()}
        ).data
        self.assertNotIn("actor_id", str(detail))
        self.assertNotIn("initiated_by_id", str(detail))

    def test_cursor_validation_batching_stable_boundary_and_updated_after(self):
        pubs = [
            _make_pub(f"Keystroke Biometrics Paper {i}", authors=["Alice Patel"])
            for i in range(5)
        ]
        # Invalid inputs rejected
        with self.assertRaises(ValidationError):
            scan_repository_duplicates(after_id="not-a-uuid")
        with self.assertRaises(ValidationError):
            scan_repository_duplicates(limit=0)
        with self.assertRaises(ValidationError):
            scan_repository_duplicates(limit=MAX_SCAN_BATCH_SIZE + 1)
        with self.assertRaises(ValidationError):
            scan_repository_duplicates(updated_after="not-a-date")
        with self.assertRaises(ValidationError):
            scan_repository_duplicates(scan_started_at="not-a-date")
        with self.assertRaises(ValidationError):
            scan_repository_duplicates(dry_run="yes")  # type: ignore[arg-type]

        # Bounded keyset pagination across deterministic UUID order
        run_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc).isoformat()
        batch1 = scan_repository_duplicates(
            limit=2, scan_run_id=run_id, scan_started_at=started_at
        )
        self.assertEqual(batch1["scanned_count"], 2)
        self.assertTrue(batch1["has_more"])
        self.assertIsNotNone(batch1["next_cursor"])
        self.assertEqual(batch1["scan_run_id"], run_id)
        self.assertEqual(batch1["scan_started_at"], started_at)

        # Publication created AFTER scan_started_at must be excluded from batch2
        newer_pub = _make_pub("Keystroke Biometrics Paper Newer", authors=["Alice Patel"])
        Publication.objects.filter(pk=newer_pub.id).update(
            created_at=datetime.now(timezone.utc) + timedelta(minutes=5)
        )

        batch2 = scan_repository_duplicates(
            after_id=batch1["next_cursor"],
            limit=2,
            scan_run_id=run_id,
            scan_started_at=started_at,
            continuation_token=batch1["continuation_token"],
        )
        self.assertEqual(batch2["scanned_count"], 2)
        self.assertTrue(batch2["has_more"])
        self.assertGreater(batch2["last_processed_id"], batch1["last_processed_id"])

        batch3 = scan_repository_duplicates(
            after_id=batch2["next_cursor"],
            limit=2,
            scan_run_id=run_id,
            scan_started_at=started_at,
            continuation_token=batch2["continuation_token"],
        )
        self.assertEqual(batch3["scanned_count"], 1)
        self.assertFalse(batch3["has_more"])
        self.assertIsNone(batch3["next_cursor"])

        # updated_after filter limits source publications examined
        cutoff = datetime.now(timezone.utc) + timedelta(hours=1)
        inc_empty = scan_repository_duplicates(updated_after=cutoff)
        self.assertEqual(inc_empty["scanned_count"], 0)
        self.assertEqual(inc_empty["pairs_evaluated"], 0)

        Publication.objects.filter(pk=pubs[0].id).update(updated_at=cutoff + timedelta(minutes=1))
        inc_one = scan_repository_duplicates(updated_after=cutoff, dry_run=True)
        self.assertEqual(inc_one["scanned_count"], 1)

    def test_idempotency_preserves_deferred_distinct_duplicate_superseded_and_manual_provenance(self):
        # Manual report pair (must preserve reported_by and MANUAL_REPORT origin)
        pub_manual_a = _make_pub("Manual Keystroke Biometrics Study", authors=["Alice Patel"])
        pub_manual_b = _make_pub("Manual Keystroke Biometrics Study", authors=["Alice Patel"])
        manual_dec, _ = report_duplicate_pair(
            publication_a_id=pub_manual_a.id,
            publication_b_id=pub_manual_b.id,
            actor_user=self.fac_user,
            notes="Faculty manually reported",
        )
        manual_hist_len = len(manual_dec.decision_history)

        # DEFERRED pair
        pub_def_a = _make_pub("Deferred Anomaly Detection Model", authors=["Alice Patel"])
        pub_def_b = _make_pub("Deferred Anomaly Detection Model", authors=["Alice Patel"])
        def_dec, _ = report_duplicate_pair(
            publication_a_id=pub_def_a.id,
            publication_b_id=pub_def_b.id,
            actor_user=self.super_admin,
        )
        defer_decision(
            decision_id=def_dec.id,
            actor_user=self.super_admin,
            notes="Wait for proceedings",
            expected_decision=DuplicateDecision.NEEDS_REVIEW,
        )
        def_dec.refresh_from_db()
        def_hist = list(def_dec.decision_history)

        # CONFIRMED_DISTINCT pair
        pub_dist_a = _make_pub("Distinct Graph Neural Network", authors=["Alice Patel"])
        pub_dist_b = _make_pub("Distinct Graph Neural Network", authors=["Alice Patel"])
        dist_dec, _ = report_duplicate_pair(
            publication_a_id=pub_dist_a.id,
            publication_b_id=pub_dist_b.id,
            actor_user=self.super_admin,
        )
        confirm_distinct(
            decision_id=dist_dec.id,
            actor_user=self.super_admin,
            notes="Different editions",
            expected_decision=DuplicateDecision.NEEDS_REVIEW,
        )
        dist_dec.refresh_from_db()
        dist_hist = list(dist_dec.decision_history)

        # CONFIRMED_DUPLICATE & SUPERSEDED pairs
        pub_m1 = _make_pub("Merged Malware Detection Framework", authors=["Alice Patel"])
        pub_m2 = _make_pub("Merged Malware Detection Framework", authors=["Alice Patel"])
        pub_m3 = _make_pub("Merged Malware Detection Framework", authors=["Alice Patel"])
        m12_dec, _ = report_duplicate_pair(
            publication_a_id=pub_m1.id,
            publication_b_id=pub_m2.id,
            actor_user=self.super_admin,
        )
        report_duplicate_pair(
            publication_a_id=pub_m2.id,
            publication_b_id=pub_m3.id,
            actor_user=self.super_admin,
        )
        confirm_duplicate_and_merge(
            decision_id=m12_dec.id,
            canonical_publication_id=pub_m1.id,
            actor_user=self.super_admin,
            notes="Merged m2 into m1",
        )
        m12_dec.refresh_from_db()
        sup_dec = self._pair_decision(pub_m2, pub_m3)
        self.assertEqual(m12_dec.decision, DuplicateDecision.CONFIRMED_DUPLICATE)
        self.assertEqual(sup_dec.decision, DuplicateDecision.SUPERSEDED)
        m12_hist = list(m12_dec.decision_history)
        sup_hist = list(sup_dec.decision_history)

        total_before = PublicationDuplicateDecision.objects.count()

        # Run scanner twice
        scan_repository_duplicates(limit=50, initiated_by_user=self.super_admin)
        scan_repository_duplicates(limit=50, initiated_by_user=self.super_admin)

        manual_dec.refresh_from_db()
        def_dec.refresh_from_db()
        dist_dec.refresh_from_db()
        m12_dec.refresh_from_db()
        sup_dec.refresh_from_db()

        # Manual provenance preserved; no duplicate rows for same pair
        self.assertEqual(manual_dec.reported_by_id, self.fac_user.id)
        self.assertEqual(manual_dec.evidence_snapshot["discovery"]["origin"], "MANUAL_REPORT")
        self.assertEqual(len(manual_dec.decision_history), manual_hist_len)

        # Deferred / Distinct / Duplicate / Superseded untouched
        self.assertEqual(def_dec.decision, DuplicateDecision.DEFERRED)
        self.assertEqual(def_dec.workflow_status, DuplicateWorkflowStatus.DEFERRED)
        self.assertEqual(def_dec.decision_history, def_hist)

        self.assertEqual(dist_dec.decision, DuplicateDecision.CONFIRMED_DISTINCT)
        self.assertEqual(dist_dec.workflow_status, DuplicateWorkflowStatus.RESOLVED)
        self.assertEqual(dist_dec.decision_history, dist_hist)

        self.assertEqual(m12_dec.decision, DuplicateDecision.CONFIRMED_DUPLICATE)
        self.assertEqual(m12_dec.decision_history, m12_hist)

        self.assertEqual(sup_dec.decision, DuplicateDecision.SUPERSEDED)
        self.assertEqual(sup_dec.decision_history, sup_hist)

        # Zero duplicate decision rows for existing pairs
        self.assertEqual(
            PublicationDuplicateDecision.objects.filter(
                publication_a_uuid=manual_dec.publication_a_uuid,
                publication_b_uuid=manual_dec.publication_b_uuid,
            ).count(),
            1,
        )
        self.assertGreaterEqual(PublicationDuplicateDecision.objects.count(), total_before)

    def test_dry_run_performs_zero_writes_and_bounds_preview(self):
        # Create 12 matching publications -> 66 unordered pairs (> MAX_DRY_RUN_PREVIEW_ITEMS=50)
        for i in range(12):
            _make_pub("DryRun Federated Learning Security", authors=["Alice Patel"])

        # Seed one existing decision to verify WOULD_REFRESH vs WOULD_CREATE counts
        all_pubs = list(Publication.objects.order_by("id"))
        existing_dec, _ = report_duplicate_pair(
            publication_a_id=all_pubs[0].id,
            publication_b_id=all_pubs[1].id,
            actor_user=self.fac_user,
        )
        hist_before = list(existing_dec.decision_history)
        snap_before = dict(existing_dec.evidence_snapshot)
        updated_before = existing_dec.updated_at

        res = scan_repository_duplicates(limit=50, dry_run=True, initiated_by_user=self.super_admin)

        self.assertTrue(res["dry_run"])
        self.assertEqual(res["created_count"], 0)
        self.assertEqual(res["refreshed_count"], 0)
        self.assertEqual(res["would_create_count"], 65)
        self.assertEqual(res["would_refresh_count"], 1)
        self.assertEqual(res["pairs_evaluated"], 66)
        self.assertEqual(len(res["preview"]), MAX_DRY_RUN_PREVIEW_ITEMS)
        self.assertTrue(res["preview_truncated"])

        # Verify preview does not leak titles or author lists
        self.assertNotIn("DryRun Federated", str(res["preview"]))
        self.assertNotIn("Alice Patel", str(res["preview"]))

        # Database strictly unchanged
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 1)
        existing_dec.refresh_from_db()
        self.assertEqual(existing_dec.decision_history, hist_before)
        self.assertEqual(existing_dec.evidence_snapshot, snap_before)
        self.assertEqual(existing_dec.updated_at, updated_before)

    def test_scan_boundary_filters_candidates_at_db_level_before_limit(self):
        from publications.duplicate_engine import retrieve_duplicate_candidates

        base_time = datetime.now(timezone.utc)
        old_source = _make_pub("Boundary Quantum Biometrics Framework", authors=["Alice Patel"])
        old_target = _make_pub("Boundary Quantum Biometrics Framework", authors=["Alice Patel"])
        newer_1 = _make_pub("Boundary Quantum Biometrics Framework", authors=["Alice Patel"])
        newer_2 = _make_pub("Boundary Quantum Biometrics Framework", authors=["Alice Patel"])

        Publication.objects.filter(pk__in=[old_source.id, old_target.id]).update(
            created_at=base_time - timedelta(minutes=10)
        )
        Publication.objects.filter(pk__in=[newer_1.id, newer_2.id]).update(
            created_at=base_time + timedelta(minutes=10)
        )

        # Direct DB-level test: with max_candidates=1, filtering created_at_lte=base_time
        # must happen BEFORE LIMIT so newer rows cannot crowd out old_target.
        cand_dict = {
            "title": old_source.title,
            "doi": old_source.doi,
            "publication_year": old_source.publication_year,
            "venue_name": old_source.venue_name,
            "authors": [{"author_name": "Alice Patel"}],
        }
        hits = retrieve_duplicate_candidates(
            cand_dict,
            exclude_publication_id=old_source.id,
            max_candidates=1,
            created_at_lte=base_time,
        )
        self.assertEqual([h.id for h in hits], [old_target.id])

        # Full scan bounded at base_time must never create a decision involving newer_1/newer_2
        res = scan_repository_duplicates(limit=50, scan_started_at=base_time.isoformat())
        self.assertEqual(res["scanned_count"], 2)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 1)
        dec = self._pair_decision(old_source, old_target)
        self.assertEqual(dec.decision, DuplicateDecision.NEEDS_REVIEW)

    def test_cross_batch_lower_uuid_ownership_prevents_duplicate_processing(self):
        pub_a = _make_pub("CrossBatch Keystroke Dynamics Study", authors=["Alice Patel"])
        pub_b = _make_pub("CrossBatch Keystroke Dynamics Study", authors=["Alice Patel"])
        low_pub, high_pub = (pub_a, pub_b) if str(pub_a.id) < str(pub_b.id) else (pub_b, pub_a)

        run_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc).isoformat()

        batch1 = scan_repository_duplicates(
            limit=1, scan_run_id=run_id, scan_started_at=started_at
        )
        self.assertEqual(batch1["last_processed_id"], str(low_pub.id))
        self.assertEqual(batch1["pairs_evaluated"], 1)
        self.assertEqual(batch1["created_count"], 1)
        self.assertTrue(batch1["has_more"])

        dec = self._pair_decision(low_pub, high_pub)
        updated_after_b1 = dec.updated_at

        batch2 = scan_repository_duplicates(
            after_id=batch1["next_cursor"],
            limit=1,
            scan_run_id=run_id,
            scan_started_at=started_at,
            continuation_token=batch1["continuation_token"],
        )
        self.assertEqual(batch2["last_processed_id"], str(high_pub.id))
        self.assertEqual(batch2["pairs_evaluated"], 0)
        self.assertEqual(batch2["created_count"], 0)
        self.assertEqual(batch2["refreshed_count"], 0)
        self.assertFalse(batch2["has_more"])

        # Pending decision was NOT unnecessarily refreshed in batch 2
        dec.refresh_from_db()
        self.assertEqual(dec.updated_at, updated_after_b1)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 1)

    def test_continuation_requires_scan_run_id_and_scan_started_at(self):
        pub = _make_pub("Continuation Validation Paper", authors=["Alice Patel"])
        valid_run = str(uuid.uuid4())
        valid_ts = datetime.now(timezone.utc).isoformat()

        with self.assertRaises(ValidationError) as ctx_both:
            scan_repository_duplicates(after_id=pub.id)
        self.assertIn("scan_run_id", ctx_both.exception.detail)
        self.assertIn("scan_started_at", ctx_both.exception.detail)

        with self.assertRaises(ValidationError) as ctx_ts:
            scan_repository_duplicates(after_id=pub.id, scan_run_id=valid_run)
        self.assertIn("scan_started_at", ctx_ts.exception.detail)

        with self.assertRaises(ValidationError) as ctx_run:
            scan_repository_duplicates(after_id=pub.id, scan_started_at=valid_ts)
        self.assertIn("scan_run_id", ctx_run.exception.detail)

    def test_error_handling_hides_raw_exception_and_continues_other_pairs(self):
        from rest_framework.exceptions import NotFound

        pub_1 = _make_pub("ErrorIsolation Biometric Paper", authors=["Alice Patel"])
        pub_2 = _make_pub("ErrorIsolation Biometric Paper", authors=["Alice Patel"])
        pub_3 = _make_pub("ErrorIsolation Biometric Paper", authors=["Alice Patel"])

        from publications.duplicate_decisions import report_duplicate_pair as real_report

        call_count = {"n": 0}

        def _flaky_report(**kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise NotFound("internal db row missing")
            if call_count["n"] == 2:
                raise RuntimeError("SECRET_SQL_CREDENTIAL_OR_STACK_DETAIL")
            return real_report(**kwargs)

        with patch("publications.duplicate_scan.report_duplicate_pair", side_effect=_flaky_report):
            res = scan_repository_duplicates(limit=50)

        self.assertEqual(res["pairs_evaluated"], 3)
        self.assertEqual(res["error_count"], 2)
        self.assertFalse(res["errors_truncated"])
        self.assertEqual(res["created_count"], 1)
        codes = {e["code"] for e in res["errors"]}
        self.assertEqual(codes, {"PUBLICATION_NOT_FOUND", "INTERNAL_ERROR"})
        self.assertNotIn("SECRET_SQL_CREDENTIAL_OR_STACK_DETAIL", str(res["errors"]))
        self.assertNotIn("internal db row missing", str(res["errors"]))
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 1)

    def test_incremental_scan_ownership_lower_only_higher_only_and_both_updated(self):
        base_time = datetime.now(timezone.utc)
        cutoff = base_time - timedelta(minutes=5)
        old_time = base_time - timedelta(hours=2)
        new_time = base_time - timedelta(minutes=1)

        pub_1 = _make_pub("Incremental Ownership Biometrics Paper", authors=["Alice Patel"])
        pub_2 = _make_pub("Incremental Ownership Biometrics Paper", authors=["Alice Patel"])
        low_pub, high_pub = (pub_1, pub_2) if str(pub_1.id) < str(pub_2.id) else (pub_2, pub_1)

        # Case 1: Only lower UUID updated within incremental window -> lower UUID owns pair
        Publication.objects.filter(pk=low_pub.id).update(created_at=old_time, updated_at=new_time)
        Publication.objects.filter(pk=high_pub.id).update(created_at=old_time, updated_at=old_time)
        res_low = scan_repository_duplicates(
            limit=50, updated_after=cutoff, scan_started_at=base_time
        )
        self.assertEqual(res_low["scanned_count"], 1)
        self.assertEqual(res_low["pairs_evaluated"], 1)
        self.assertEqual(res_low["created_count"], 1)

        # Case 2: Only higher UUID updated within incremental window -> higher UUID owns pair
        PublicationDuplicateDecision.objects.all().delete()
        Publication.objects.filter(pk=low_pub.id).update(updated_at=old_time)
        Publication.objects.filter(pk=high_pub.id).update(updated_at=new_time)
        res_high = scan_repository_duplicates(
            limit=50, updated_after=cutoff, scan_started_at=base_time
        )
        self.assertEqual(res_high["scanned_count"], 1)
        self.assertEqual(res_high["pairs_evaluated"], 1)
        self.assertEqual(res_high["created_count"], 1)

        # Case 3: Both updated within incremental window -> lower UUID owns pair across batches
        PublicationDuplicateDecision.objects.all().delete()
        Publication.objects.filter(pk__in=[low_pub.id, high_pub.id]).update(updated_at=new_time)
        b1 = scan_repository_duplicates(
            limit=1, updated_after=cutoff, scan_started_at=base_time
        )
        self.assertEqual(b1["last_processed_id"], str(low_pub.id))
        self.assertEqual(b1["pairs_evaluated"], 1)
        self.assertEqual(b1["created_count"], 1)

        b2 = scan_repository_duplicates(
            after_id=b1["next_cursor"],
            limit=1,
            updated_after=cutoff,
            scan_run_id=b1["scan_run_id"],
            scan_started_at=b1["scan_started_at"],
            continuation_token=b1["continuation_token"],
        )
        self.assertEqual(b2["last_processed_id"], str(high_pub.id))
        self.assertEqual(b2["pairs_evaluated"], 0)
        self.assertEqual(b2["created_count"], 0)
        self.assertEqual(b2["refreshed_count"], 0)

    def test_continuation_rejects_omitted_changed_or_introduced_updated_after(self):
        _make_pub("TokenCheck Paper A", authors=["Alice Patel"])
        _make_pub("TokenCheck Paper B", authors=["Alice Patel"])
        base_time = datetime.now(timezone.utc)
        cutoff = (base_time - timedelta(hours=1)).isoformat()
        changed_cutoff = (base_time - timedelta(minutes=30)).isoformat()

        # Start incremental scan
        inc_b1 = scan_repository_duplicates(
            limit=1, updated_after=cutoff, scan_started_at=base_time.isoformat()
        )
        self.assertTrue(inc_b1["has_more"])

        # 4. Omitting updated_after on continuation of incremental scan -> rejected
        with self.assertRaises(ValidationError) as ctx_omit:
            scan_repository_duplicates(
                after_id=inc_b1["next_cursor"],
                limit=1,
                scan_run_id=inc_b1["scan_run_id"],
                scan_started_at=inc_b1["scan_started_at"],
                continuation_token=inc_b1["continuation_token"],
            )
        self.assertIn("updated_after", ctx_omit.exception.detail)

        # 5. Changing updated_after on continuation of incremental scan -> rejected
        with self.assertRaises(ValidationError) as ctx_change:
            scan_repository_duplicates(
                after_id=inc_b1["next_cursor"],
                limit=1,
                updated_after=changed_cutoff,
                scan_run_id=inc_b1["scan_run_id"],
                scan_started_at=inc_b1["scan_started_at"],
                continuation_token=inc_b1["continuation_token"],
            )
        self.assertIn("updated_after", ctx_change.exception.detail)

        # 6. Introducing updated_after on continuation of full scan -> rejected
        full_b1 = scan_repository_duplicates(limit=1, scan_started_at=base_time.isoformat())
        with self.assertRaises(ValidationError) as ctx_intro:
            scan_repository_duplicates(
                after_id=full_b1["next_cursor"],
                limit=1,
                updated_after=cutoff,
                scan_run_id=full_b1["scan_run_id"],
                scan_started_at=full_b1["scan_started_at"],
                continuation_token=full_b1["continuation_token"],
            )
        self.assertIn("updated_after", ctx_intro.exception.detail)

        # Missing or tampered continuation_token -> rejected
        with self.assertRaises(ValidationError) as ctx_missing:
            scan_repository_duplicates(
                after_id=full_b1["next_cursor"],
                limit=1,
                scan_run_id=full_b1["scan_run_id"],
                scan_started_at=full_b1["scan_started_at"],
            )
        self.assertIn("continuation_token", ctx_missing.exception.detail)

        with self.assertRaises(ValidationError) as ctx_tampered:
            scan_repository_duplicates(
                after_id=full_b1["next_cursor"],
                limit=1,
                scan_run_id=full_b1["scan_run_id"],
                scan_started_at=full_b1["scan_started_at"],
                continuation_token="tampered.invalid.token",
            )
        self.assertIn("continuation_token", ctx_tampered.exception.detail)

    def test_continuation_enforces_matching_dry_run_flag(self):
        _make_pub("DryRunFlag Paper A", authors=["Alice Patel"])
        _make_pub("DryRunFlag Paper B", authors=["Alice Patel"])
        base_time = datetime.now(timezone.utc).isoformat()

        # First batch dry_run=True
        dry_b1 = scan_repository_duplicates(limit=1, dry_run=True, scan_started_at=base_time)
        self.assertTrue(dry_b1["has_more"])

        # Continuation switching dry_run=True -> dry_run=False -> rejected
        with self.assertRaises(ValidationError) as ctx_tf:
            scan_repository_duplicates(
                after_id=dry_b1["next_cursor"],
                limit=1,
                dry_run=False,
                scan_run_id=dry_b1["scan_run_id"],
                scan_started_at=dry_b1["scan_started_at"],
                continuation_token=dry_b1["continuation_token"],
            )
        self.assertIn("dry_run", ctx_tf.exception.detail)

        # Matching dry_run=True -> dry_run=True -> accepted
        dry_b2 = scan_repository_duplicates(
            after_id=dry_b1["next_cursor"],
            limit=1,
            dry_run=True,
            scan_run_id=dry_b1["scan_run_id"],
            scan_started_at=dry_b1["scan_started_at"],
            continuation_token=dry_b1["continuation_token"],
        )
        self.assertFalse(dry_b2["has_more"])
        self.assertTrue(dry_b2["dry_run"])

        # First batch dry_run=False
        live_b1 = scan_repository_duplicates(limit=1, dry_run=False, scan_started_at=base_time)
        self.assertTrue(live_b1["has_more"])

        # Continuation switching dry_run=False -> dry_run=True -> rejected
        with self.assertRaises(ValidationError) as ctx_ft:
            scan_repository_duplicates(
                after_id=live_b1["next_cursor"],
                limit=1,
                dry_run=True,
                scan_run_id=live_b1["scan_run_id"],
                scan_started_at=live_b1["scan_started_at"],
                continuation_token=live_b1["continuation_token"],
            )
        self.assertIn("dry_run", ctx_ft.exception.detail)


class RepositoryDuplicateScanConcurrencyTests(TransactionTestCase):
    def test_concurrent_scans_do_not_create_duplicate_decision_rows(self):
        pub_a = _make_pub("Concurrent Scan Privacy Preserving ML", authors=["Alice Patel"])
        pub_b = _make_pub("Concurrent Scan Privacy Preserving ML", authors=["Alice Patel"])

        barrier = threading.Barrier(2)
        results: list[dict] = []
        errors: list[Exception] = []
        lock = threading.Lock()

        def _worker():
            close_old_connections()
            try:
                barrier.wait(timeout=5)
                res = scan_repository_duplicates(limit=50)
                with lock:
                    results.append(res)
            except Exception as exc:
                with lock:
                    errors.append(exc)
            finally:
                close_old_connections()

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        low, high = (pub_a.id, pub_b.id) if str(pub_a.id) < str(pub_b.id) else (pub_b.id, pub_a.id)
        self.assertEqual(
            PublicationDuplicateDecision.objects.filter(
                publication_a_uuid=low, publication_b_uuid=high
            ).count(),
            1,
        )
        self.assertEqual(sum(r["created_count"] for r in results), 1)
