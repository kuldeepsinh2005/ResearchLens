"""Phase 4A.5.4 tests: SUPER_ADMIN duplicate scan API, continuation validation, and safe serialization."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.duplicate_scan import MAX_DRY_RUN_PREVIEW_ITEMS
from publications.models import (
    ApprovalStatus,
    DuplicateDecision,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
)

SCAN_URL = "/api/v1/publications/duplicate-decisions/scan/"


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


class DuplicateDecisionScanAPITests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="scanapi.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.ce_admin = User.objects.create_user(
            email="scanapi.ceadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.ce_user = User.objects.create_user(
            email="scanapi.cefac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.ce_fac = FacultyProfile.objects.create(
            user=self.ce_user,
            department=self.dept_ce,
            full_name="Alice Patel",
            designation="Professor",
        )
        self.it_user = User.objects.create_user(
            email="scanapi.itfac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.it_fac = FacultyProfile.objects.create(
            user=self.it_user,
            department=self.dept_it,
            full_name="Bob Mehta",
            designation="Professor",
        )

        self.client = APIClient()

    def test_scan_endpoint_enforces_super_admin_only(self):
        # Unauthenticated -> 401
        self.assertEqual(self.client.post(SCAN_URL, {}, format="json").status_code, 401)

        # FACULTY -> 403
        self.client.force_authenticate(user=self.ce_user)
        self.assertEqual(self.client.post(SCAN_URL, {}, format="json").status_code, 403)

        # DEPT_ADMIN -> 403 (institution-wide scan cannot bypass department isolation)
        self.client.force_authenticate(user=self.ce_admin)
        self.assertEqual(self.client.post(SCAN_URL, {}, format="json").status_code, 403)

        # SUPER_ADMIN -> 200
        self.client.force_authenticate(user=self.super_admin)
        res = self.client.post(SCAN_URL, {}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.data["has_more"])
        self.assertIsNone(res.data["next_cursor"])
        self.assertEqual(res.data["preview"], [])

    def test_live_scan_creates_decision_with_safe_summary_and_provenance(self):
        pub_a = _make_pub("SecretTitle Keystroke Dynamics Biometrics", authors=["Alice Patel"])
        pub_b = _make_pub("SecretTitle Keystroke Dynamics Biometrics", authors=["Alice Patel"])
        PublicationAuthor.objects.filter(publication__in=[pub_a, pub_b]).update(
            faculty=self.ce_fac, approval_status=ApprovalStatus.APPROVED, is_removed=False
        )

        self.client.force_authenticate(user=self.super_admin)
        res = self.client.post(SCAN_URL, {"limit": 50}, format="json")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["scanned_count"], 2)
        self.assertEqual(res.data["pairs_evaluated"], 1)
        self.assertEqual(res.data["created_count"], 1)
        self.assertEqual(res.data["refreshed_count"], 0)
        self.assertEqual(res.data["preview"], [])
        self.assertFalse(res.data["preview_truncated"])
        self.assertFalse(res.data["has_more"])
        self.assertIsNone(res.data["next_cursor"])

        # Summary must never expose titles, author names, faculty IDs, or department IDs
        payload_str = str(res.data)
        self.assertNotIn("SecretTitle", payload_str)
        self.assertNotIn("Alice Patel", payload_str)
        self.assertNotIn(str(self.ce_fac.id), payload_str)
        self.assertNotIn(str(self.dept_ce.id), payload_str)

        dec = PublicationDuplicateDecision.objects.get()
        self.assertEqual(dec.decision, DuplicateDecision.NEEDS_REVIEW)
        self.assertIsNone(dec.reported_by)
        self.assertEqual(dec.evidence_snapshot["discovery"]["origin"], "REPOSITORY_SCAN")
        self.assertEqual(dec.decision_history[0]["action"], "SCAN_DISCOVERED")
        self.assertEqual(dec.decision_history[0]["initiated_by_id"], str(self.super_admin.id))

        # Integration with GET /duplicate-decisions/ omits actor_id and initiated_by_id
        list_res = self.client.get("/api/v1/publications/duplicate-decisions/")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(len(list_res.data["results"]), 1)
        detail_res = self.client.get(f"/api/v1/publications/duplicate-decisions/{dec.id}/")
        self.assertEqual(detail_res.status_code, 200)
        self.assertNotIn("actor_id", str(detail_res.data))
        self.assertNotIn("initiated_by_id", str(detail_res.data))

    def test_dry_run_empty_preview_and_truncated_preview_serialization(self):
        self.client.force_authenticate(user=self.super_admin)

        # Empty preview
        empty_res = self.client.post(SCAN_URL, {"dry_run": True}, format="json")
        self.assertEqual(empty_res.status_code, 200)
        self.assertTrue(empty_res.data["dry_run"])
        self.assertEqual(empty_res.data["preview"], [])
        self.assertFalse(empty_res.data["preview_truncated"])
        self.assertEqual(empty_res.data["would_create_count"], 0)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 0)

        # 12 matching publications -> 66 pairs (> 50 preview cap)
        for _ in range(12):
            _make_pub("DryRunAPI Federated Biometrics", authors=["Bob Mehta"])

        trunc_res = self.client.post(SCAN_URL, {"dry_run": True, "limit": 50}, format="json")
        self.assertEqual(trunc_res.status_code, 200)
        self.assertTrue(trunc_res.data["dry_run"])
        self.assertEqual(trunc_res.data["created_count"], 0)
        self.assertEqual(trunc_res.data["would_create_count"], 66)
        self.assertEqual(len(trunc_res.data["preview"]), MAX_DRY_RUN_PREVIEW_ITEMS)
        self.assertTrue(trunc_res.data["preview_truncated"])
        self.assertNotIn("DryRunAPI", str(trunc_res.data["preview"]))
        self.assertNotIn("Bob Mehta", str(trunc_res.data["preview"]))
        self.assertEqual(
            set(trunc_res.data["preview"][0].keys()),
            {
                "publication_a_uuid",
                "publication_b_uuid",
                "classification",
                "existing_decision",
                "existing_workflow_status",
                "planned_action",
            },
        )
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 0)

    def test_multi_request_continuation_and_final_batch(self):
        pub_a = _make_pub("MultiBatch Keystroke Auth Model", authors=["Alice Patel"])
        pub_b = _make_pub("MultiBatch Keystroke Auth Model", authors=["Alice Patel"])
        self.client.force_authenticate(user=self.super_admin)

        b1 = self.client.post(SCAN_URL, {"limit": 1, "dry_run": False}, format="json")
        self.assertEqual(b1.status_code, 200)
        self.assertEqual(b1.data["scanned_count"], 1)
        self.assertTrue(b1.data["has_more"])
        self.assertIsNotNone(b1.data["next_cursor"])
        self.assertEqual(b1.data["pairs_evaluated"], 1)
        self.assertEqual(b1.data["created_count"], 1)

        b2 = self.client.post(
            SCAN_URL,
            {
                "after_id": b1.data["next_cursor"],
                "limit": 1,
                "scan_run_id": b1.data["scan_run_id"],
                "scan_started_at": b1.data["scan_started_at"],
                "continuation_token": b1.data["continuation_token"],
                "dry_run": b1.data["dry_run"],
            },
            format="json",
        )
        self.assertEqual(b2.status_code, 200)
        self.assertEqual(b2.data["scanned_count"], 1)
        self.assertFalse(b2.data["has_more"])
        self.assertIsNone(b2.data["next_cursor"])
        self.assertEqual(b2.data["pairs_evaluated"], 0)
        self.assertEqual(b2.data["created_count"], 0)
        self.assertEqual(b2.data["refreshed_count"], 0)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 1)

    def test_new_scan_rejects_unexpected_continuation_metadata(self):
        self.client.force_authenticate(user=self.super_admin)
        now_iso = datetime.now(timezone.utc).isoformat()

        for field_name, value in (
            ("scan_run_id", str(uuid.uuid4())),
            ("scan_started_at", now_iso),
            ("continuation_token", "unexpected.token"),
        ):
            res = self.client.post(SCAN_URL, {field_name: value}, format="json")
            self.assertEqual(res.status_code, 400, f"Expected 400 for unexpected {field_name}")
            self.assertIn(field_name, res.data)

    def test_continuation_validation_and_tampered_metadata(self):
        _make_pub("ContVal Paper A", authors=["Alice Patel"])
        _make_pub("ContVal Paper B", authors=["Alice Patel"])
        self.client.force_authenticate(user=self.super_admin)

        cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        changed_cutoff = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()

        b1 = self.client.post(
            SCAN_URL, {"limit": 1, "dry_run": True, "updated_after": cutoff}, format="json"
        )
        self.assertEqual(b1.status_code, 200)
        self.assertTrue(b1.data["has_more"])

        base_cont = {
            "after_id": b1.data["next_cursor"],
            "limit": 1,
            "scan_run_id": b1.data["scan_run_id"],
            "scan_started_at": b1.data["scan_started_at"],
            "continuation_token": b1.data["continuation_token"],
            "updated_after": cutoff,
            "dry_run": True,
        }

        # Missing each required continuation field -> 400
        for req_field in ("scan_run_id", "scan_started_at", "continuation_token", "dry_run"):
            bad = {k: v for k, v in base_cont.items() if k != req_field}
            res = self.client.post(SCAN_URL, bad, format="json")
            self.assertEqual(res.status_code, 400, f"Expected 400 when missing {req_field}")
            self.assertIn(req_field, res.data)

        # Tampered token -> 400
        res_tamp = self.client.post(
            SCAN_URL, {**base_cont, "continuation_token": "bad.sig.tok"}, format="json"
        )
        self.assertEqual(res_tamp.status_code, 400)
        self.assertIn("continuation_token", res_tamp.data)

        # Mismatched scan_run_id -> 400
        res_run = self.client.post(
            SCAN_URL, {**base_cont, "scan_run_id": str(uuid.uuid4())}, format="json"
        )
        self.assertEqual(res_run.status_code, 400)

        # Mismatched scan_started_at -> 400
        mismatched_started_at = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        res_started = self.client.post(
            SCAN_URL, {**base_cont, "scan_started_at": mismatched_started_at}, format="json"
        )
        self.assertEqual(res_started.status_code, 400)
        self.assertIn("scan_started_at", res_started.data)

        # Omitted or changed updated_after -> 400
        no_ua = {k: v for k, v in base_cont.items() if k != "updated_after"}
        self.assertEqual(self.client.post(SCAN_URL, no_ua, format="json").status_code, 400)
        self.assertEqual(
            self.client.post(SCAN_URL, {**base_cont, "updated_after": changed_cutoff}, format="json").status_code,
            400,
        )

        # Switched dry_run True -> False -> 400
        res_dry = self.client.post(SCAN_URL, {**base_cont, "dry_run": False}, format="json")
        self.assertEqual(res_dry.status_code, 400)
        self.assertIn("dry_run", res_dry.data)

        # Switched dry_run False -> True -> 400
        live_b1 = self.client.post(SCAN_URL, {"limit": 1, "dry_run": False}, format="json")
        self.assertEqual(live_b1.status_code, 200)
        res_ft = self.client.post(
            SCAN_URL,
            {
                "after_id": live_b1.data["next_cursor"],
                "limit": 1,
                "scan_run_id": live_b1.data["scan_run_id"],
                "scan_started_at": live_b1.data["scan_started_at"],
                "continuation_token": live_b1.data["continuation_token"],
                "dry_run": True,
            },
            format="json",
        )
        self.assertEqual(res_ft.status_code, 400)
        self.assertIn("dry_run", res_ft.data)

    def test_invalid_request_parameters_and_sanitized_errors(self):
        self.client.force_authenticate(user=self.super_admin)

        for bad_payload in (
            {"limit": 0},
            {"limit": 201},
            {"limit": "abc"},
            {"limit": "10"},
            {"limit": 1.9},
            {"limit": 10.0},
            {"limit": True},
            {"limit": None},
            {"unknown_field": "unexpected"},
            {"after_id": "not-a-uuid"},
            {"updated_after": "not-a-timestamp"},
            {"dry_run": "yes"},
            {"dry_run": 1},
        ):
            res = self.client.post(SCAN_URL, bad_payload, format="json")
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad_payload}")

        # Sanitized error entry when unexpected exception occurs inside report_duplicate_pair
        _make_pub("ErrApi Biometrics Study", authors=["Alice Patel"])
        _make_pub("ErrApi Biometrics Study", authors=["Alice Patel"])

        with patch(
            "publications.duplicate_scan.report_duplicate_pair",
            side_effect=RuntimeError("RAW_DATABASE_SECRET_LEAK"),
        ):
            res = self.client.post(SCAN_URL, {"limit": 50}, format="json")

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data["error_count"], 1)
        self.assertFalse(res.data["errors_truncated"])
        self.assertEqual(len(res.data["errors"]), 1)
        self.assertEqual(res.data["errors"][0]["code"], "INTERNAL_ERROR")
        self.assertNotIn("RAW_DATABASE_SECRET_LEAK", str(res.data))
        self.assertEqual(
            set(res.data["errors"][0].keys()),
            {"publication_a_uuid", "publication_b_uuid", "code", "error"},
        )
