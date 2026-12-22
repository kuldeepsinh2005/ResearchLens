"""Phase 4A.5.2 tests: centralized comparison evidence and publication-level read-time privacy."""

from __future__ import annotations

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.duplicate_decisions import (
    build_safe_evidence_snapshot,
    confirm_duplicate_and_merge,
    refresh_pending_decision_evidence,
    report_duplicate_pair,
)
from publications.duplicate_engine import build_comparison_evidence
from publications.models import (
    ApprovalStatus,
    DuplicateDecision,
    DuplicateWorkflowStatus,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
)
from publications.serializers import (
    AdminDuplicateDecisionDetailSerializer,
    FacultyDuplicateDecisionSerializer,
    project_duplicate_evidence_for_user,
)


def _field_map(comparison: dict) -> dict[str, dict]:
    return {item["field"]: item for item in comparison["fields"]}


def _make_pub(
    title: str,
    *,
    doi: str | None = None,
    year: int | None = 2025,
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


class ComparisonEvidenceBuilderTests(TestCase):
    def test_exact_doi_comparison(self):
        rec_a = {
            "title": "Deep Learning for Intrusion Detection",
            "doi": "https://doi.org/10.1000/ABC.123",
            "publication_year": 2025,
            "venue_name": "IEEE Access",
            "authors": [{"author_name": "Alice Patel"}],
        }
        rec_b = {
            "title": "Deep Learning for Intrusion Detection",
            "doi": "10.1000/abc.123",
            "publication_year": 2025,
            "venue_name": "IEEE Access",
            "authors": [{"author_name": "Alice Patel"}],
        }
        comp = build_comparison_evidence(rec_a, rec_b)
        fields = _field_map(comp)
        self.assertEqual(comp["classification"], "EXACT_DOI_MATCH")
        self.assertEqual(fields["doi"]["status"], "MATCH")
        self.assertEqual(fields["doi"]["match_kind"], "NORMALIZED_EXACT")
        self.assertEqual(fields["title"]["status"], "MATCH")
        self.assertEqual(fields["title"]["match_kind"], "EXACT")
        self.assertEqual(fields["publication_year"]["status"], "MATCH")
        self.assertEqual(fields["publication_year"]["match_kind"], "EXACT")
        self.assertEqual(fields["venue"]["status"], "MATCH")
        self.assertEqual(fields["venue"]["match_kind"], "NORMALIZED_EXACT")
        self.assertEqual(fields["authors"]["status"], "MATCH")
        self.assertEqual(fields["authors"]["match_kind"], "NORMALIZED_EXACT")

    def test_title_similarity_and_token_comparison(self):
        rec_a = {
            "title": "Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            "doi": "10.1007/978-3-032-16038-6_17",
            "publication_year": 2026,
            "venue_name": "Communications in Computer and Information Science",
            "authors": [{"author_name": "Alice Patel"}],
        }
        rec_b = {
            "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
            "doi": None,
            "publication_year": 2026,
            "venue_name": "Communications in Computer and Information Science",
            "authors": [{"author_name": "Alice Patel"}],
        }
        comp = build_comparison_evidence(rec_a, rec_b)
        fields = _field_map(comp)
        self.assertEqual(fields["title"]["status"], "DIFFERENT")
        self.assertEqual(fields["title"]["match_kind"], "BIBLIOGRAPHIC_SIMILARITY")
        self.assertFalse(fields["title"]["meta"]["title_exact"])
        self.assertIn("keystroke", comp["significant_tokens"]["shared"])
        self.assertIn("trajectories", comp["significant_tokens"]["shared"])
        self.assertEqual(fields["doi"]["status"], "UNAVAILABLE")
        self.assertEqual(fields["doi"]["match_kind"], "MISSING_DATA")
        self.assertEqual(fields["publication_year"]["status"], "MATCH")
        self.assertEqual(fields["venue"]["status"], "MATCH")

    def test_missing_metadata_and_unparseable_year(self):
        rec_a = {"title": "Sparse Paper", "doi": None, "publication_year": "N/A", "venue_name": "", "authors": []}
        rec_b = {"title": "Sparse Paper", "doi": None, "publication_year": 2025, "venue_name": "IEEE", "authors": [{"author_name": "Bob"}]}
        comp = build_comparison_evidence(rec_a, rec_b)
        fields = _field_map(comp)
        self.assertEqual(fields["doi"]["status"], "UNAVAILABLE")
        self.assertEqual(fields["doi"]["match_kind"], "MISSING_DATA")
        self.assertEqual(fields["publication_year"]["status"], "NOT_COMPARABLE")
        self.assertEqual(fields["publication_year"]["match_kind"], "UNPARSEABLE")
        self.assertEqual(fields["venue"]["status"], "UNAVAILABLE")
        self.assertEqual(fields["authors"]["status"], "UNAVAILABLE")

    def test_different_doi_year_and_venue_discrepancies(self):
        rec_a = {
            "title": "Smart Grid Security",
            "doi": "10.1000/first",
            "publication_year": 2024,
            "venue_name": "IEEE Conference A",
            "authors": [{"author_name": "Alice Patel"}],
        }
        rec_b = {
            "title": "Smart Grid Security",
            "doi": "10.1000/second",
            "publication_year": 2026,
            "venue_name": "ACM Conference B",
            "authors": [{"author_name": "Alice Patel"}],
        }
        comp = build_comparison_evidence(rec_a, rec_b)
        fields = _field_map(comp)
        self.assertEqual(fields["doi"]["status"], "DIFFERENT")
        self.assertEqual(fields["doi"]["match_kind"], "CONFLICT")
        self.assertEqual(fields["publication_year"]["status"], "DIFFERENT")
        self.assertEqual(fields["publication_year"]["match_kind"], "DISCREPANCY")
        self.assertEqual(fields["publication_year"]["meta"]["year_diff"], 2)
        self.assertEqual(fields["venue"]["status"], "DIFFERENT")
        self.assertEqual(fields["venue"]["match_kind"], "DISCREPANCY")

    def test_author_exact_and_variant_matches(self):
        rec_a = {
            "title": "Neural Architecture Search",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "authors": [
                {"author_name": "Alice Patel"},
                {"author_name": "Dr. Bhavika M. Gambhava"},
                {"author_name": "External One"},
            ],
        }
        rec_b = {
            "title": "Neural Architecture Search",
            "publication_year": 2025,
            "venue_name": "COMS2",
            "authors": [
                {"author_name": "Alice Patel"},
                {"author_name": "Bhavika Gambhava"},
                {"author_name": "External Two"},
            ],
        }
        comp = build_comparison_evidence(rec_a, rec_b)
        author_field = _field_map(comp)["authors"]
        self.assertEqual(author_field["status"], "DIFFERENT")
        self.assertEqual(author_field["match_kind"], "BIBLIOGRAPHIC_SIMILARITY")
        self.assertEqual(author_field["meta"]["author_exact_matches"], 1)
        self.assertEqual(author_field["meta"]["author_variant_matches"], 1)
        self.assertEqual(author_field["meta"]["left_unmatched"], ["External One"])
        self.assertEqual(author_field["meta"]["right_unmatched"], ["External Two"])


class ComparisonAuthorizationAndIntegrationTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="cmp.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.ce_admin = User.objects.create_user(
            email="cmp.ceadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.it_admin = User.objects.create_user(
            email="cmp.itadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_it,
        )

        self.ce_user = User.objects.create_user(
            email="cmp.cefac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.ce_fac = FacultyProfile.objects.create(
            user=self.ce_user, department=self.dept_ce, full_name="Alice Patel", designation="Professor"
        )
        self.it_user = User.objects.create_user(
            email="cmp.itfac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.it_fac = FacultyProfile.objects.create(
            user=self.it_user, department=self.dept_it, full_name="Bob Mehta", designation="Professor"
        )

        # Private CE publication (PENDING)
        self.pub_ce_priv = _make_pub(
            "SecretCE Quantum Keystroke Protocol",
            doi="10.1000/ce-secret-01",
            venue="CE Internal Venue",
        )
        self.ce_author_priv = PublicationAuthor.objects.create(
            publication=self.pub_ce_priv,
            faculty=self.ce_fac,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )

        # Private IT publication (PENDING)
        self.pub_it_priv = _make_pub(
            "SecretIT Quantum Keystroke Protocol",
            doi="10.1000/it-secret-02",
            venue="IT Internal Venue",
        )
        self.it_author_priv = PublicationAuthor.objects.create(
            publication=self.pub_it_priv,
            faculty=self.it_fac,
            author_name="Bob Mehta",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
            is_removed=False,
        )

        # Decision between private CE pub and private IT pub
        self.private_pair_dec, _ = report_duplicate_pair(
            publication_a_id=self.pub_ce_priv.id,
            publication_b_id=self.pub_it_priv.id,
            actor_user=self.super_admin,
            notes="Cross-dept private review",
        )
        # Ensure CE admin can see the decision record itself via historical department_ids
        self.private_pair_dec.department_ids = [str(self.dept_ce.id), str(self.dept_it.id)]
        self.private_pair_dec.save(update_fields=["department_ids"])

        self.client = APIClient()

    def _side_for_pub(self, projected: dict, pub_id) -> dict:
        if projected["publication_a"]["id"] == str(pub_id):
            return projected["publication_a"]
        return projected["publication_b"]

    def _other_side_for_pub(self, projected: dict, pub_id) -> dict:
        if projected["publication_a"]["id"] == str(pub_id):
            return projected["publication_b"]
        return projected["publication_a"]

    def test_super_admin_has_full_access_to_both_and_no_internal_ids(self):
        self.client.force_authenticate(user=self.super_admin)
        res = self.client.get(f"/api/v1/publications/duplicate-decisions/{self.private_pair_dec.id}/")
        self.assertEqual(res.status_code, 200)
        snap = res.data["evidence_snapshot"]
        self.assertFalse(snap["comparison_redacted"])
        self.assertFalse(snap["publication_a"]["redacted"])
        self.assertFalse(snap["publication_b"]["redacted"])
        self.assertEqual(snap["comparison"]["version"], 1)
        self.assertNotIn("department_ids", res.data)
        self.assertNotIn("actor_id", str(res.data))
        self.assertNotIn("faculty_profile_id", str(res.data))
        self.assertNotIn(str(self.dept_ce.id), str(res.data))
        self.assertNotIn(str(self.dept_it.id), str(res.data))

    def test_access_only_pub_a_or_only_pub_b_redacts_cross_side_evidence(self):
        # Make CE pub approved (visible to CE admin and CE faculty); IT pub stays private
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.save(update_fields=["approval_status"])

        # CE faculty: authorized for CE pub only (NOT IT private pub)
        proj_ce = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.ce_user)
        self.assertTrue(proj_ce["comparison_redacted"])
        self.assertFalse(self._side_for_pub(proj_ce, self.pub_ce_priv.id)["redacted"])
        self.assertTrue(self._other_side_for_pub(proj_ce, self.pub_ce_priv.id)["redacted"])
        self.assertEqual(proj_ce["evidence"], {})
        self.assertEqual(proj_ce["comparison"]["matched_rules"], [])
        self.assertEqual(proj_ce["comparison"]["significant_tokens"]["shared"], [])
        self.assertEqual(proj_ce["comparison"]["significant_tokens"]["left_only"], [])
        self.assertEqual(proj_ce["comparison"]["significant_tokens"]["right_only"], [])
        for field in proj_ce["comparison"]["fields"]:
            self.assertEqual(field["status"], "UNAVAILABLE")
            self.assertEqual(field["match_kind"], "REDACTED")
            self.assertEqual(field["meta"], {})
        # Negative leak checks for IT private publication
        serialized = str(proj_ce)
        self.assertNotIn("SecretIT", serialized)
        self.assertNotIn("10.1000/it-secret-02", serialized)
        self.assertNotIn("IT Internal Venue", serialized)
        self.assertNotIn("Bob Mehta", serialized)
        self.assertNotIn(str(self.dept_it.id), serialized)

        # IT faculty: authorized for IT private pub (PENDING own), NOT CE pub if CE were private
        self.ce_author_priv.approval_status = ApprovalStatus.PENDING
        self.ce_author_priv.save(update_fields=["approval_status"])
        proj_it = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.it_user)
        self.assertTrue(proj_it["comparison_redacted"])
        self.assertFalse(self._side_for_pub(proj_it, self.pub_it_priv.id)["redacted"])
        self.assertTrue(self._other_side_for_pub(proj_it, self.pub_it_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_it))
        self.assertNotIn("10.1000/ce-secret-01", str(proj_it))
        self.assertNotIn("Alice Patel", str(proj_it))

    def test_access_neither_publication_redacts_both_sides(self):
        # Anonymous/public visitor -> neither private publication is visible
        proj_anon = project_duplicate_evidence_for_user(self.private_pair_dec, user=None)
        self.assertTrue(proj_anon["comparison_redacted"])
        self.assertTrue(proj_anon["publication_a"]["redacted"])
        self.assertTrue(proj_anon["publication_b"]["redacted"])
        self.assertNotIn("SecretCE", str(proj_anon))
        self.assertNotIn("SecretIT", str(proj_anon))
        self.assertNotIn("Alice Patel", str(proj_anon))
        self.assertNotIn("Bob Mehta", str(proj_anon))

        # CE admin with only historical department_ids (neither pub has live APPROVED author in CE)
        self.client.force_authenticate(user=self.ce_admin)
        res = self.client.get(f"/api/v1/publications/duplicate-decisions/{self.private_pair_dec.id}/")
        self.assertEqual(res.status_code, 200)
        snap = res.data["evidence_snapshot"]
        self.assertTrue(snap["comparison_redacted"])
        self.assertTrue(snap["publication_a"]["redacted"])
        self.assertTrue(snap["publication_b"]["redacted"])
        self.assertNotIn("SecretCE", str(res.data))
        self.assertNotIn("SecretIT", str(res.data))

    def test_rejected_and_removed_faculty_associations_do_not_grant_private_access(self):
        # REJECTED association -> must NOT view private pub
        self.ce_author_priv.approval_status = ApprovalStatus.REJECTED
        self.ce_author_priv.save(update_fields=["approval_status"])
        proj_rej = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.ce_user)
        self.assertTrue(self._side_for_pub(proj_rej, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_rej))

        # Removed (even if APPROVED) -> must NOT view private pub
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.is_removed = True
        self.ce_author_priv.save(update_fields=["approval_status", "is_removed"])
        proj_rem = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.ce_user)
        self.assertTrue(self._side_for_pub(proj_rem, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_rem))

    def test_dept_admin_sees_own_approved_side_but_not_other_dept_private_side(self):
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.save(update_fields=["approval_status"])
        self.client.force_authenticate(user=self.ce_admin)
        res = self.client.get(f"/api/v1/publications/duplicate-decisions/{self.private_pair_dec.id}/")
        self.assertEqual(res.status_code, 200)
        snap = res.data["evidence_snapshot"]
        self.assertTrue(snap["comparison_redacted"])
        self.assertFalse(self._side_for_pub(snap, self.pub_ce_priv.id)["redacted"])
        self.assertTrue(self._other_side_for_pub(snap, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretIT", str(res.data))
        self.assertNotIn("Bob Mehta", str(res.data))

    def test_legacy_snapshot_compatibility_without_comparison_key(self):
        pub_a = _make_pub("Legacy Public A", authors=["Alice Patel"])
        pub_b = _make_pub("Legacy Public B", authors=["Alice Patel"])
        PublicationAuthor.objects.filter(publication__in=[pub_a, pub_b]).update(
            faculty=self.ce_fac, approval_status=ApprovalStatus.APPROVED, is_removed=False
        )
        legacy_dec = PublicationDuplicateDecision.objects.create(
            publication_a=pub_a if str(pub_a.id) < str(pub_b.id) else pub_b,
            publication_b=pub_b if str(pub_a.id) < str(pub_b.id) else pub_a,
            publication_a_uuid=min(pub_a.id, pub_b.id, key=str),
            publication_b_uuid=max(pub_a.id, pub_b.id, key=str),
            decision=DuplicateDecision.NEEDS_REVIEW,
            workflow_status=DuplicateWorkflowStatus.PENDING,
            evidence_snapshot={
                "pair_tier": "FUZZY_DUPLICATE_CANDIDATE",
                "safe_to_reuse": False,
                "requires_review": True,
                "summary": "Legacy summary",
                "evidence": {"title_exact": False, "matched_rules": ["TITLE_SEQ_RATIO"]},
                "publication_a": {"id": str(pub_a.id), "title": "Legacy Public A", "authors": []},
                "publication_b": {"id": str(pub_b.id), "title": "Legacy Public B", "authors": []},
            },
        )
        data = FacultyDuplicateDecisionSerializer(
            legacy_dec, context={"request": type("Req", (), {"user": self.ce_user})()}
        ).data
        snap = data["evidence_snapshot"]
        self.assertFalse(snap["comparison_redacted"])
        self.assertIsNone(snap["comparison"])
        self.assertEqual(snap["summary"], "Legacy summary")

    def test_refresh_preserves_history_and_merge_regression(self):
        pub_a = _make_pub("Merge Keystroke Paper", doi="10.1000/merge-a", authors=["Alice Patel"])
        pub_b = _make_pub("Merge Keystroke Paper", doi=None, authors=["Alice Patel"])
        PublicationAuthor.objects.filter(publication__in=[pub_a, pub_b]).update(
            faculty=self.ce_fac, approval_status=ApprovalStatus.APPROVED, is_removed=False
        )
        dec, created = report_duplicate_pair(
            publication_a_id=pub_a.id,
            publication_b_id=pub_b.id,
            actor_user=self.ce_user,
            notes="Initial report",
        )
        self.assertTrue(created)
        self.assertIn("comparison", dec.evidence_snapshot)
        history_before = list(dec.decision_history)

        refreshed = refresh_pending_decision_evidence(dec, pub_a=dec.publication_a, pub_b=dec.publication_b)
        self.assertEqual(refreshed.decision_history, history_before)
        self.assertIn("comparison", refreshed.evidence_snapshot)

        # Merge still works cleanly and records CONFIRMED_DUPLICATE with preserved history prefix
        result = confirm_duplicate_and_merge(
            decision_id=dec.id,
            canonical_publication_id=pub_a.id,
            actor_user=self.super_admin,
            notes="Confirmed merge",
        )
        dec.refresh_from_db()
        self.assertEqual(dec.decision, DuplicateDecision.CONFIRMED_DUPLICATE)
        self.assertEqual(result["target_publication_id"], str(pub_a.id))
        self.assertEqual(dec.decision_history[: len(history_before)], history_before)
        detail = AdminDuplicateDecisionDetailSerializer(
            dec, context={"request": type("Req", (), {"user": self.super_admin})()}
        ).data
        self.assertNotIn("actor_id", str(detail))
        self.assertEqual(detail["evidence_snapshot"]["comparison"]["version"], 1)

    def test_inactive_faculty_profile_not_public_and_redacted_for_dept_admin(self):
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.save(update_fields=["approval_status"])
        self.ce_fac.is_active = False
        self.ce_fac.save(update_fields=["is_active"])

        # Public visitor cannot see inactive faculty's approved publication
        proj_anon = project_duplicate_evidence_for_user(self.private_pair_dec, user=None)
        self.assertTrue(proj_anon["comparison_redacted"])
        self.assertTrue(self._side_for_pub(proj_anon, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_anon))

        # Other department faculty cannot see inactive faculty's approved publication
        proj_it = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.it_user)
        self.assertTrue(self._side_for_pub(proj_it, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_it))

        # DEPT_ADMIN cannot access publication through an inactive faculty profile association
        proj_admin = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.ce_admin)
        self.assertTrue(proj_admin["comparison_redacted"])
        self.assertTrue(self._side_for_pub(proj_admin, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_admin))

    def test_inactive_faculty_user_not_public_and_redacted_for_dept_admin(self):
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.save(update_fields=["approval_status"])
        self.ce_user.is_active = False
        self.ce_user.save(update_fields=["is_active"])

        proj_anon = project_duplicate_evidence_for_user(self.private_pair_dec, user=None)
        self.assertTrue(proj_anon["comparison_redacted"])
        self.assertTrue(self._side_for_pub(proj_anon, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_anon))

        proj_admin = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.ce_admin)
        self.assertTrue(proj_admin["comparison_redacted"])
        self.assertTrue(self._side_for_pub(proj_admin, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_admin))

    def test_inactive_department_not_public_and_redacted_for_dept_admin(self):
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.save(update_fields=["approval_status"])
        self.dept_ce.is_active = False
        self.dept_ce.save(update_fields=["is_active"])

        proj_anon = project_duplicate_evidence_for_user(self.private_pair_dec, user=None)
        self.assertTrue(proj_anon["comparison_redacted"])
        self.assertTrue(self._side_for_pub(proj_anon, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_anon))

        proj_admin = project_duplicate_evidence_for_user(self.private_pair_dec, user=self.ce_admin)
        self.assertTrue(proj_admin["comparison_redacted"])
        self.assertTrue(self._side_for_pub(proj_admin, self.pub_ce_priv.id)["redacted"])
        self.assertNotIn("SecretCE", str(proj_admin))

    def test_active_approved_associations_still_grant_expected_access(self):
        self.ce_author_priv.approval_status = ApprovalStatus.APPROVED
        self.ce_author_priv.save(update_fields=["approval_status"])
        self.it_author_priv.approval_status = ApprovalStatus.APPROVED
        self.it_author_priv.save(update_fields=["approval_status"])

        for viewer in (None, self.ce_user, self.ce_admin, self.it_admin, self.super_admin):
            proj = project_duplicate_evidence_for_user(self.private_pair_dec, user=viewer)
            self.assertFalse(proj["comparison_redacted"])
            self.assertFalse(proj["publication_a"]["redacted"])
            self.assertFalse(proj["publication_b"]["redacted"])
            self.assertEqual(proj["comparison"]["version"], 1)

