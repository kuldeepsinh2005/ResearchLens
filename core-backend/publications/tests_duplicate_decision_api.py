"""Phase 4A.4.4 tests: duplicate decision APIs, serializers, RBAC, and department isolation."""

from __future__ import annotations

import uuid
from unittest.mock import patch

from django.db import connection
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.duplicate_decisions import report_duplicate_pair
from publications.models import (
    ApprovalStatus,
    DuplicateDecision,
    DuplicateWorkflowStatus,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
)


def _pub(title: str, *, doi: str | None = None, year: int = 2025, venue: str = "COMS2") -> Publication:
    return Publication.objects.create(
        title=title,
        doi=doi,
        publication_year=year,
        venue_name=venue,
        metadata_source=MetadataSource.OPENALEX,
    )


class DuplicateDecisionAPITests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="api.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.ce_admin = User.objects.create_user(
            email="api.ceadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.it_admin = User.objects.create_user(
            email="api.itadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_it,
        )

        self.ce_user = User.objects.create_user(
            email="api.cefac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.ce_fac = FacultyProfile.objects.create(
            user=self.ce_user,
            department=self.dept_ce,
            full_name="Alice Patel",
            designation="Professor",
        )
        self.it_user = User.objects.create_user(
            email="api.itfac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.it_fac = FacultyProfile.objects.create(
            user=self.it_user,
            department=self.dept_it,
            full_name="Bob Mehta",
            designation="Associate Professor",
        )

        # CE public approved publication
        self.pub_ce_a = _pub("Keystroke Dynamics and Behavioral Biometrics via Deep Learning")
        PublicationAuthor.objects.create(
            publication=self.pub_ce_a,
            faculty=self.ce_fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # CE public approved candidate
        self.pub_ce_b = _pub("Keystroke Dynamics and Behavioral Biometrics via Deep Learnings")
        PublicationAuthor.objects.create(
            publication=self.pub_ce_b,
            faculty=self.ce_fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # IT public approved publication
        self.pub_it = _pub("Smart Grid Anomaly Detection via Transformers", venue="IEEE TSG")
        PublicationAuthor.objects.create(
            publication=self.pub_it,
            faculty=self.it_fac,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # IT private (PENDING) publication — must NOT be reportable or visible to CE faculty/admin
        self.pub_it_private = _pub("Private IT Draft Paper", venue="Draft")
        PublicationAuthor.objects.create(
            publication=self.pub_it_private,
            faculty=self.it_fac,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )

        # CE private (PENDING, removed) publication — visible to owning CE faculty in /my/ and report
        self.pub_ce_private = _pub("Private CE Removed Paper", venue="Draft")
        PublicationAuthor.objects.create(
            publication=self.pub_ce_private,
            faculty=self.ce_fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=True,
        )

        self.client = APIClient()

    def test_unauthenticated_requests_return_401(self):
        fake_id = uuid.uuid4()
        self.assertEqual(self.client.get("/api/v1/publications/duplicate-decisions/").status_code, 401)
        self.assertEqual(self.client.get("/api/v1/publications/duplicate-decisions/my/").status_code, 401)
        self.assertEqual(self.client.get(f"/api/v1/publications/duplicate-decisions/{fake_id}/").status_code, 401)
        self.assertEqual(self.client.post("/api/v1/publications/duplicate-decisions/report/", {}, format="json").status_code, 401)
        self.assertEqual(self.client.post(f"/api/v1/publications/duplicate-decisions/{fake_id}/confirm-distinct/", {}, format="json").status_code, 401)
        self.assertEqual(self.client.post(f"/api/v1/publications/duplicate-decisions/{fake_id}/defer/", {}, format="json").status_code, 401)
        self.assertEqual(self.client.post(f"/api/v1/publications/duplicate-decisions/{fake_id}/reopen/", {}, format="json").status_code, 401)
        self.assertEqual(self.client.post(f"/api/v1/publications/duplicate-decisions/{fake_id}/confirm-duplicate/", {}, format="json").status_code, 401)

    def test_faculty_report_eligibility_my_list_and_forbidden_admin_actions(self):
        # 1. Faculty is forbidden from POST /duplicate-decisions/report/
        self.client.force_authenticate(user=self.ce_user)
        res_fac_report = self.client.post(
            "/api/v1/publications/duplicate-decisions/report/",
            {
                "publication_a_id": str(self.pub_ce_a.id),
                "publication_b_id": str(self.pub_ce_b.id),
                "notes": "Should be rejected",
            },
            format="json",
        )
        self.assertEqual(res_fac_report.status_code, 403)
        self.assertEqual(PublicationDuplicateDecision.objects.count(), 0)

        # 2. Authorized DEPT_ADMIN reporting remains functional with existing guards
        self.client.force_authenticate(user=self.ce_admin)
        res_self = self.client.post(
            "/api/v1/publications/duplicate-decisions/report/",
            {"publication_a_id": str(self.pub_ce_a.id), "publication_b_id": str(self.pub_ce_a.id)},
            format="json",
        )
        self.assertEqual(res_self.status_code, 400)

        # DEPT_ADMIN cannot report another department's private publication -> 404
        res_priv = self.client.post(
            "/api/v1/publications/duplicate-decisions/report/",
            {
                "publication_a_id": str(self.pub_ce_a.id),
                "publication_b_id": str(self.pub_it_private.id),
            },
            format="json",
        )
        self.assertEqual(res_priv.status_code, 404)

        res_ok = self.client.post(
            "/api/v1/publications/duplicate-decisions/report/",
            {
                "publication_a_id": str(self.pub_ce_a.id),
                "publication_b_id": str(self.pub_ce_b.id),
                "notes": "Admin-reported duplicate",
                "department_ids": [str(self.dept_it.id)],  # ignored!
                "decision": "CONFIRMED_DISTINCT",  # ignored!
            },
            format="json",
        )
        self.assertEqual(res_ok.status_code, 201)
        self.assertEqual(res_ok.data["decision"], DuplicateDecision.NEEDS_REVIEW)
        self.assertNotIn("department_ids", res_ok.data)
        self.assertNotIn("actor_id", str(res_ok.data))
        dec_id = res_ok.data["id"]

        # Admin-entered notes remain visible to admin, never leaked to faculty
        defer_res = self.client.post(
            f"/api/v1/publications/duplicate-decisions/{dec_id}/defer/",
            {"expected_decision": "NEEDS_REVIEW", "notes": "INTERNAL_ADMIN_CONFIDENTIAL_NOTE"},
            format="json",
        )
        self.assertEqual(defer_res.status_code, 200)
        self.assertEqual(defer_res.data["notes"], "INTERNAL_ADMIN_CONFIDENTIAL_NOTE")

        # Cross-repository decision involving CE faculty's historical private/removed pub (reported by SUPER_ADMIN)
        self.client.force_authenticate(user=self.super_admin)
        res_super_report = self.client.post(
            "/api/v1/publications/duplicate-decisions/report/",
            {
                "publication_a_id": str(self.pub_ce_private.id),
                "publication_b_id": str(self.pub_it.id),
            },
            format="json",
        )
        self.assertEqual(res_super_report.status_code, 201)

        # Admin-reported IT-only decision must NOT appear in CE faculty's /my/
        it_pub2 = _pub("Another IT Public Paper", venue="IEEE TSG")
        it_dec, _ = report_duplicate_pair(
            publication_a_id=self.pub_it.id,
            publication_b_id=it_pub2.id,
            actor_user=self.it_admin,
        )

        # 3 & 4. Faculty GET /my/ returns eligible detections only (removed pub excluded) with full privacy
        self.client.force_authenticate(user=self.ce_user)
        res_my = self.client.get("/api/v1/publications/duplicate-decisions/my/")
        self.assertEqual(res_my.status_code, 200)
        for row in res_my.data["results"]:
            self.assertNotIn("notes", row)
            self.assertNotIn("decision_history", row)
            self.assertNotIn("department_ids", row)
        self.assertNotIn("INTERNAL_ADMIN_CONFIDENTIAL_NOTE", str(res_my.data))
        self.assertNotIn("faculty_profile_id", str(res_my.data))
        my_ids = {r["id"] for r in res_my.data["results"]}
        self.assertIn(dec_id, my_ids)
        # pub_ce_private has is_removed=True -> must NOT grant visibility in /my/
        self.assertNotIn(res_super_report.data["id"], my_ids)
        self.assertNotIn(str(it_dec.id), my_ids)

        # Faculty is forbidden from all admin endpoints
        self.assertEqual(self.client.get("/api/v1/publications/duplicate-decisions/").status_code, 403)
        self.assertEqual(self.client.get(f"/api/v1/publications/duplicate-decisions/{dec_id}/").status_code, 403)
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec_id}/confirm-distinct/",
                {"expected_decision": "NEEDS_REVIEW"},
                format="json",
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec_id}/defer/",
                {"expected_decision": "NEEDS_REVIEW"},
                format="json",
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec_id}/reopen/",
                {"expected_decision": "NEEDS_REVIEW", "notes": "x"},
                format="json",
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec_id}/confirm-duplicate/",
                {"canonical_publication_id": str(self.pub_ce_a.id)},
                format="json",
            ).status_code,
            403,
        )

    def test_faculty_my_queryset_eligibility_rules(self):
        # Test A: Eligible own publication (APPROVED + PENDING, non-removed) -> included
        pending_own_pub = _pub("CE Pending Non-Removed Paper", venue="COMS2")
        PublicationAuthor.objects.create(
            publication=pending_own_pub,
            faculty=self.ce_fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )
        dec_eligible_own, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_a.id,
            publication_b_id=pending_own_pub.id,
            actor_user=self.super_admin,
        )

        # Test B: Cross-repository detection (one eligible CE pub + one IT pub) -> included
        dec_cross_repo, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_a.id,
            publication_b_id=self.pub_it.id,
            actor_user=self.super_admin,
        )

        # Test C: Legacy reported_by=user with neither publication associated -> excluded
        other_pub_1 = _pub("Unrelated Other Paper 1", venue="Other Venue")
        other_pub_2 = _pub("Unrelated Other Paper 2", venue="Other Venue")
        dec_legacy_reported, _ = report_duplicate_pair(
            publication_a_id=other_pub_1.id,
            publication_b_id=other_pub_2.id,
            actor_user=self.ce_user,
        )

        # Test D: Removed association only -> excluded
        dec_removed_only, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_private.id,  # is_removed=True
            publication_b_id=other_pub_1.id,
            actor_user=self.super_admin,
        )

        # Test E: Rejected association only -> excluded
        rejected_own_pub = _pub("CE Rejected Paper", venue="COMS2")
        PublicationAuthor.objects.create(
            publication=rejected_own_pub,
            faculty=self.ce_fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.REJECTED,
            is_removed=False,
        )
        dec_rejected_only, _ = report_duplicate_pair(
            publication_a_id=rejected_own_pub.id,
            publication_b_id=other_pub_2.id,
            actor_user=self.super_admin,
        )

        self.client.force_authenticate(user=self.ce_user)
        res = self.client.get("/api/v1/publications/duplicate-decisions/my/")
        self.assertEqual(res.status_code, 200)
        returned_ids = {row["id"] for row in res.data["results"]}

        self.assertIn(str(dec_eligible_own.id), returned_ids)
        self.assertIn(str(dec_cross_repo.id), returned_ids)
        self.assertNotIn(str(dec_legacy_reported.id), returned_ids)
        self.assertNotIn(str(dec_removed_only.id), returned_ids)
        self.assertNotIn(str(dec_rejected_only.id), returned_ids)

    def test_dept_admin_scoping_transitions_cross_dept_and_no_actor_id(self):
        # CE-only decision
        ce_dec, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_a.id,
            publication_b_id=self.pub_ce_b.id,
            actor_user=self.ce_user,
        )
        # Cross-dept CE + IT decision
        cross_dec, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_a.id,
            publication_b_id=self.pub_it.id,
            actor_user=self.ce_user,
        )
        # IT-only private decision
        it_pub2 = _pub("Second IT Paper", venue="IEEE TSG")
        PublicationAuthor.objects.create(
            publication=it_pub2,
            faculty=self.it_fac,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )
        it_dec, _ = report_duplicate_pair(
            publication_a_id=self.pub_it.id,
            publication_b_id=it_pub2.id,
            actor_user=self.it_user,
        )

        # CE Admin list excludes IT-only decision before pagination
        self.client.force_authenticate(user=self.ce_admin)
        res_list = self.client.get("/api/v1/publications/duplicate-decisions/")
        self.assertEqual(res_list.status_code, 200)
        self.assertEqual(res_list.data["count"], 2)
        list_ids = {r["id"] for r in res_list.data["results"]}
        self.assertEqual(list_ids, {str(ce_dec.id), str(cross_dec.id)})
        for row in res_list.data["results"]:
            self.assertNotIn("department_ids", row)
            self.assertNotIn("faculty_profile_id", str(row))

        # CE Admin cannot access IT-only detail or mutate it (404)
        self.assertEqual(self.client.get(f"/api/v1/publications/duplicate-decisions/{it_dec.id}/").status_code, 404)
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{it_dec.id}/defer/",
                {"expected_decision": "NEEDS_REVIEW"},
                format="json",
            ).status_code,
            404,
        )

        # DEPT_ADMIN cannot merge (403)
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{ce_dec.id}/confirm-duplicate/",
                {"canonical_publication_id": str(self.pub_ce_a.id)},
                format="json",
            ).status_code,
            403,
        )

        # expected_decision is REQUIRED
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{ce_dec.id}/defer/",
                {"notes": "Missing expected_decision"},
                format="json",
            ).status_code,
            400,
        )

        # CE Admin defers -> reopens -> confirms distinct -> reopens with reason (on cross-dept decision)
        r_defer = self.client.post(
            f"/api/v1/publications/duplicate-decisions/{cross_dec.id}/defer/",
            {"expected_decision": "NEEDS_REVIEW", "notes": "Deferring"},
            format="json",
        )
        self.assertEqual(r_defer.status_code, 200)
        self.assertEqual(r_defer.data["decision"], DuplicateDecision.DEFERRED)
        for entry in r_defer.data["decision_history"]:
            self.assertNotIn("actor_id", entry)
            self.assertIn("actor_role", entry)

        # Stale expected_decision rejected
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{cross_dec.id}/confirm-distinct/",
                {"expected_decision": "NEEDS_REVIEW"},
                format="json",
            ).status_code,
            400,
        )

        # IT Admin can also manage the SAME cross-dept decision
        self.client.force_authenticate(user=self.it_admin)
        r_distinct = self.client.post(
            f"/api/v1/publications/duplicate-decisions/{cross_dec.id}/confirm-distinct/",
            {"expected_decision": "DEFERRED", "notes": "Distinct across CE and IT"},
            format="json",
        )
        self.assertEqual(r_distinct.status_code, 200)
        self.assertEqual(r_distinct.data["decision"], DuplicateDecision.CONFIRMED_DISTINCT)

        # Reopening CONFIRMED_DISTINCT without notes -> 400
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{cross_dec.id}/reopen/",
                {"expected_decision": "CONFIRMED_DISTINCT", "notes": "  "},
                format="json",
            ).status_code,
            400,
        )

        # Reopening with notes -> 200, history append-only & actor_id omitted
        r_reopen = self.client.post(
            f"/api/v1/publications/duplicate-decisions/{cross_dec.id}/reopen/",
            {"expected_decision": "CONFIRMED_DISTINCT", "notes": "New evidence"},
            format="json",
        )
        self.assertEqual(r_reopen.status_code, 200)
        self.assertEqual(r_reopen.data["decision"], DuplicateDecision.REOPENED)
        self.assertEqual(len(r_reopen.data["decision_history"]), 4)
        for entry in r_reopen.data["decision_history"]:
            self.assertNotIn("actor_id", entry)

        # Historical visibility preserved even after CE author is removed from pub_ce_a
        PublicationAuthor.objects.filter(publication=self.pub_ce_a, faculty=self.ce_fac).update(
            is_removed=True
        )
        self.client.force_authenticate(user=self.ce_admin)
        self.assertEqual(
            self.client.get(f"/api/v1/publications/duplicate-decisions/{ce_dec.id}/").status_code,
            200,
        )

    def test_super_admin_confirm_duplicate_and_legacy_merge_respects_confirmed_distinct(self):
        dec, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_a.id,
            publication_b_id=self.pub_ce_b.id,
            actor_user=self.ce_user,
        )
        self.client.force_authenticate(user=self.super_admin)

        # Confirm distinct first
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec.id}/confirm-distinct/",
                {"expected_decision": "NEEDS_REVIEW", "notes": "Distinct"},
                format="json",
            ).status_code,
            200,
        )

        # Legacy /merge/ endpoint CANNOT bypass CONFIRMED_DISTINCT
        r_legacy_blocked = self.client.post(
            "/api/v1/publications/merge/",
            {
                "source_publication_id": str(self.pub_ce_a.id),
                "target_publication_id": str(self.pub_ce_b.id),
            },
            format="json",
        )
        self.assertEqual(r_legacy_blocked.status_code, 400)

        # Reopen with reason
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec.id}/reopen/",
                {"expected_decision": "CONFIRMED_DISTINCT", "notes": "Actually duplicates"},
                format="json",
            ).status_code,
            200,
        )

        # Canonical publication outside the pair -> 400
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec.id}/confirm-duplicate/",
                {"canonical_publication_id": str(self.pub_it.id)},
                format="json",
            ).status_code,
            400,
        )

        # Confirm duplicate delegates to confirm_duplicate_and_merge() WITHOUT an extra atomic wrapper
        from publications.duplicate_decisions import confirm_duplicate_and_merge as real_merge

        savepoints_before = list(connection.savepoint_ids)
        observed_savepoints = {"ids": None}

        def spy_merge(**kwargs):
            observed_savepoints["ids"] = list(connection.savepoint_ids)
            return real_merge(**kwargs)

        with patch("publications.views.confirm_duplicate_and_merge", side_effect=spy_merge):
            r_merge = self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec.id}/confirm-duplicate/",
                {
                    "canonical_publication_id": str(self.pub_ce_b.id),
                    "notes": "Merged into B",
                },
                format="json",
            )
        self.assertEqual(r_merge.status_code, 200)
        self.assertEqual(r_merge.data["decision"]["decision"], DuplicateDecision.CONFIRMED_DUPLICATE)
        self.assertEqual(r_merge.data["decision"]["canonical_publication_uuid"], str(self.pub_ce_b.id))
        self.assertFalse(r_merge.data["decision"]["publication_a_exists"] and r_merge.data["decision"]["publication_b_exists"])
        self.assertNotIn("department_ids", r_merge.data["decision"])
        self.assertFalse(Publication.objects.filter(pk=self.pub_ce_a.id).exists())
        # Verify the view did NOT wrap confirm_duplicate_and_merge in an extra transaction.atomic()
        self.assertEqual(observed_savepoints["ids"], savepoints_before)

        # Reopening CONFIRMED_DUPLICATE -> 400
        self.assertEqual(
            self.client.post(
                f"/api/v1/publications/duplicate-decisions/{dec.id}/reopen/",
                {"expected_decision": "CONFIRMED_DUPLICATE", "notes": "Cannot reopen merged"},
                format="json",
            ).status_code,
            400,
        )
